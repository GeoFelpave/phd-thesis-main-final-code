"""==============================================================================
Title          :mainstem_check.py
Description    :Tests whether each IDEAM discharge gauge sits on the modelled
               Cauca main stem, at a sensible place, using SHETRAN's own
               routed channel network. Section 5.3.
Author         :Luis FP Velasquez
Outputs        :mainstem_check_stations.csv, mainstem_check_downstream_order.csv,
               mainstem_check_elevation_sensitivity.csv,
               mainstem_check_threshold_sensitivity.csv,
               mainstem_check_untested_stations.csv
Usage          :python mainstem_check.py --stations=<station list csv>
                --data_path=/path/to/cauca_runs --output_path=results
==============================================================================

Each test reports its raw measure as well as its verdict, so a different
threshold can be applied without re-running.

    step 0  locate      point-in-polygon against the 36-subzone layer. The
                        station file's own `szh` column comes from digits 3-4
                        of the station code and disagrees with the geometry
                        for 49 of 89 stations, so the geometry is used.
    step 1  reproject   not needed. The comparison runs in EPSG:4326, because
                        the 500 m model grid is available as
                        `SZH_XXXX_grid_WGS84.shp` in lon/lat, while the ASCII
                        grids are in an unstated projected CRS. Distances use
                        a local cos(lat) scaling, accurate enough at 500 m.
    step 2  snap        distance to the nearest channel element. More than
                        about 2 cells means the coordinates are off, or the
                        station is not on a modelled channel.
    step 3  main stem   routed mean flow at the snapped element as a fraction
                        of the subzone outlet's. A main stem carries most of
                        it; a tributary near a confluence carries little.
                        This catches a gauge snapping to the wrong branch.
    step 4  elevation   catalogue altitude vs the DEM at the snapped cell.
                        Because a 500 m cell in steep terrain spans a large
                        relief, the test is containment in the cell's
                        [dem_min, dem_mean] band, with a flat tolerance as a
                        fallback.
    step 5  downstream  ordered by catalogue altitude, model flow should rise
                        as elevation falls. Reported as a Spearman rank
                        correlation, and as untestable when n < 3.

Limitation: no independent drainage area exists for these stations, so the
step 5 area and flow tests are the same test in the model (flow fraction is
the model's own accumulation measure). The area column is a labelled proxy
(flow fraction x subzone area), not an observed catchment area.
"""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import cauca_io as cio
from gauge_inventory import locate_subzone

log = cio.setup_logging()

# Thresholds. Only the snap distance is specified anywhere; the other two are
# conventions chosen here and labelled as such. All three are CLI flags, and the raw
# measures are always emitted so any threshold can be reapplied downstream.
DEFAULT_MAX_SNAP_KM = 1.0        # = 2 grid cells at 500 m
DEFAULT_MIN_FLOW_FRACTION = 0.5  # CONVENTION, not a documented threshold
DEFAULT_MAX_ELEV_DIFF_M = 200.0  # CONVENTION, fallback to the relief-band test

MODEL_CELL_KM = 0.5

# A large nearest->strongest jump in flow fraction means the main-stem verdict
# rests entirely on the search radius rather than on the coordinates. Flagged
# per station rather than averaged away.
AMBIGUITY_FLOW_GAP = 0.2

# -----------------------------------------------------------------------------
# Coordinate precision
#
# The station list does not record coordinates at a uniform precision, and the
# spread swamps the snap test for some stations. Three regimes are present:
#   * 1-2 decimal places  -> the value was rounded in decimal degrees. At 1 dp
#     the position is uncertain by +/-0.05 deg ~ 5.6 km, i.e. 11 grid cells.
#   * an exact arcminute  -> a legacy DMS record rounded to the minute,
#     +/-0.5' ~ 0.93 km, i.e. ~2 grid cells.
#   * 4+ dp off an arcminute -> a GPS fix; uncertainty negligible at 500 m.
# A station cannot fail a 1 km snap test when its own coordinates are only
# known to 5.6 km, so the class is carried through and used, not just reported.
# -----------------------------------------------------------------------------
COORD_UNCERTAINTY_KM = {
    'decimal_1dp': 5.6,
    'decimal_2dp': 0.56,
    'arcminute': 0.93,
    'gps': 0.01,
}


def _decimal_places(value):
    s = str(value)
    return len(s.split('.')[1].rstrip('0')) if '.' in s else 0


def _on_exact_arcminute(value):
    return abs((abs(float(value)) * 60.0) % 1.0) < 1e-3


def coordinate_precision(lon_raw, lat_raw):
    """(class, uncertainty_km) for one station's recorded coordinates."""
    dp = min(_decimal_places(lon_raw), _decimal_places(lat_raw))
    if dp <= 1:
        cls = 'decimal_1dp'
    elif dp == 2:
        cls = 'decimal_2dp'
    elif _on_exact_arcminute(lon_raw) and _on_exact_arcminute(lat_raw):
        cls = 'arcminute'
    else:
        cls = 'gps'
    return cls, COORD_UNCERTAINTY_KM[cls]


# =============================================================================
# Station list
# =============================================================================
def load_stations(path, boundaries):
    """The curated main-stem station list, located against the subzone layer.

    Returns the file's columns plus `lon`, `lat`, `alt_m`, `szh` (from
    geometry), `szh_file`, `szh_agrees` and `code_prefix_matches_zone`.
    """
    df = pd.read_csv(path, dtype={'code8': str})
    log.info(f" stations listed: {len(df)}")

    # The file's own column is literally named `szh`; move it aside before the
    # geometric answer takes that name, so the two are never confused.
    df = df.rename(columns={'szh': 'szh_file'})

    df['name'] = (df['Nombre'].astype(str)
                  .str.replace(r'\s*\[\d+\]\s*$', '', regex=True).str.strip())
    df['lon'] = pd.to_numeric(df['LONGITUD'], errors='coerce')
    df['lat'] = pd.to_numeric(df['LATITUD'], errors='coerce')
    # Altitud carries thousands separators inside quotes ("3,052").
    df['alt_m'] = pd.to_numeric(
        df['Altitud'].astype(str).str.replace(',', '', regex=False),
        errors='coerce')

    bad = df[df[['lon', 'lat']].isna().any(axis=1)]
    for _, r in bad.iterrows():
        log.warning(f" {r['code8']} ({r['name']}) has unparseable coordinates")

    # Record period, from the file's own dates. Passing the placement test is
    # necessary but not sufficient: a perfectly-placed gauge installed in 2021
    # or suspended in 1984 has no data inside the analysis window. This is
    # checked here rather than deferred to the discharge archive, because the
    # dates are in the station list and the archive lives on an external volume.
    df['installed'] = pd.to_datetime(df['Fecha_instalacion'], format='%d/%m/%Y',
                                     errors='coerce')
    df['suspended'] = pd.to_datetime(df['Fecha_suspension'], format='%d/%m/%Y',
                                     errors='coerce')

    prec = df.apply(lambda r: pd.Series(
        coordinate_precision(r['LONGITUD'], r['LATITUD']),
        index=['coord_precision', 'coord_uncertainty_km']), axis=1)
    df = pd.concat([df, prec], axis=1)
    counts = df['coord_precision'].value_counts().to_dict()
    log.info(f" coordinate precision classes: {counts}")
    coarse = df[df['coord_uncertainty_km'] > DEFAULT_MAX_SNAP_KM]
    if len(coarse):
        log.warning(
            f" {len(coarse)} of {len(df)} stations have coordinates rounded "
            f"more coarsely than the 1 km snap tolerance, so their position "
            f"cannot resolve which channel branch they sit on.")

    located = df.apply(
        lambda r: pd.Series(locate_subzone(r['lon'], r['lat'], boundaries),
                            index=['szh', 'szh_name']), axis=1)
    df = pd.concat([df, located], axis=1)

    outside = int(df['szh'].isna().sum())
    log.info(f" inside a Zona 26 subzone polygon: {len(df) - outside} of {len(df)}")

    # The file's `szh` column is digits 3-4 of the station code, which is
    # IDEAM's operational area, not the hydrographic subzone. It disagrees with
    # the geometry for most of the list. Geometry wins; the claim is recorded.
    df['szh_file'] = pd.to_numeric(df['szh_file'], errors='coerce')
    df['szh_agrees'] = df['szh_file'] == df['szh']

    # Which of the file's two subzone fields to believe is settled by comparing
    # both with the geometry: the NAME column agrees far
    # more often than the CODE column, and the code column's agreement rate is
    # identical to its own internal code->name consistency. That is the
    # signature of a code column derived from the station number rather than
    # from a spatial join.
    def _norm(s):
        return (str(s).strip().lower().replace('í', 'i').replace('ñ', 'n')
                .replace('  ', ' '))
    df['szh_name_file'] = df['Subzona hidrografica']
    df['szh_name_agrees'] = (df['szh_name_file'].map(_norm)
                             == df['szh_name'].map(_norm))
    log.info(f" file's subzone CODE agrees with geometry: "
             f"{int(df['szh_agrees'].sum())}/{len(df)}; "
             f"its subzone NAME agrees: "
             f"{int(df['szh_name_agrees'].sum())}/{len(df)}")
    n_dis = int((~df['szh_agrees'] & df['szh'].notna()).sum())
    if n_dis:
        log.warning(
            f" {n_dis} of {len(df)} stations have a `szh` column that "
            f"disagrees with point-in-polygon. That column is digits 3-4 of "
            f"the station code (IDEAM's operational area), not the "
            f"hydrographic subzone. The geometry is used throughout.")
    df['code_prefix_matches_zone'] = df['code8'].astype(str).str.startswith('26')
    for _, r in df[~df['code_prefix_matches_zone']].iterrows():
        log.warning(f" {r['code8']} ({r['name']}) sits inside Zona 26 "
                    f"geometrically but its code prefix is not 26")
    return df


# =============================================================================
# The modelled channel network, built ONCE per subzone
# =============================================================================
def channel_elements(subzone_dir, analysis_start=None, analysis_end=None):
    """Every routed channel element of one subzone, with position, flow and DEM.

    Built once per subzone and reused across all its stations: `ovr_flow` is the
    largest river variable in the ~700 MB HDF5, so reading it per station would
    be wasteful by a factor of the station count.

    Returns (DataFrame[element, row, col, lon, lat, mean_flow_m3s,
    flow_fraction_of_outlet, dem_mean_m, dem_min_m], meta dict).
    """
    values, dates, _ = cio.shegraph_river_series(subzone_dir, 'ovr_flow')
    keep = np.ones(len(dates), dtype=bool)
    if analysis_start is not None:
        keep &= np.asarray(dates >= pd.Timestamp(analysis_start))
    if analysis_end is not None:
        keep &= np.asarray(dates < pd.Timestamp(analysis_end))
    mean_flow = np.nanmean(values[:, keep], axis=1)

    pos = cio.shegraph_river_representative_cells(subzone_dir)
    if pos.empty:
        return pd.DataFrame(), {}

    lon, lat = cio.grid_cell_lonlat(subzone_dir)
    grids = cio.read_subzone_grids(subzone_dir,
                                   grids=('mask', 'dem_mean', 'dem_min'))
    dem_mean = grids['dem_mean'][1]
    dem_min = grids['dem_min'][1]
    mask_header, mask_array = grids['mask']

    r, c = pos['row'].to_numpy(), pos['col'].to_numpy()
    el = pos['element'].to_numpy()
    pos = pos.assign(
        lon=lon[r, c], lat=lat[r, c],
        mean_flow_m3s=mean_flow[el - 1],
        dem_mean_m=dem_mean[r, c],
        dem_min_m=dem_min[r, c],
    )
    outlet = float(pos['mean_flow_m3s'].max())
    pos['flow_fraction_of_outlet'] = (pos['mean_flow_m3s'] / outlet
                                      if outlet else np.nan)

    area_km2 = cio.subzone_area_km2_from_mask(mask_header, mask_array)
    meta = {
        'n_elements': int(len(pos)),
        'outlet_mean_flow_m3s': round(outlet, 3),
        'subzone_area_km2': round(area_km2, 2),
        'n_days_in_window': int(keep.sum()),
    }
    log.info(f"   {Path(subzone_dir).name}: {meta['n_elements']} channel "
             f"elements, outlet {meta['outlet_mean_flow_m3s']} m3/s over "
             f"{meta['n_days_in_window']} days")
    return pos, meta


def _km_between(lon, lat, lon0, lat0):
    """Metric distance in the local tangent plane — exact enough at 500 m."""
    return np.hypot((np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)),
                    (np.asarray(lat) - lat0) * 110.57)


# =============================================================================
# Steps 2-4, per station
# =============================================================================
def snap_station(elements, lon, lat, search_radius_km):
    """Snap one station to the channel network, keeping BOTH candidates.

    `nearest_*` is the naive snap. `snapped_*` is the strongest element inside
    the search radius, which is what the main-stem test needs: near a confluence
    the nearest element can be a trivial parallel tributary, and comparing a
    main-stem record against a headwater trickle is exactly the failure this
    routine exists to catch.
    """
    if elements.empty:
        return None
    km = _km_between(elements['lon'], elements['lat'], lon, lat)
    e = elements.assign(km_from_gauge=km)

    nearest = e.loc[e['km_from_gauge'].idxmin()]
    within = e[e['km_from_gauge'] <= search_radius_km]
    if within.empty:
        return {
            'nearest_element': int(nearest['element']),
            'snap_km': round(float(nearest['km_from_gauge']), 3),
            'nearest_snap_km': round(float(nearest['km_from_gauge']), 3),
            'on_modelled_channel': False,
        }
    best = within.loc[within['mean_flow_m3s'].idxmax()]
    return {
        'element': int(best['element']),
        'row': int(best['row']), 'col': int(best['col']),
        'snap_km': round(float(best['km_from_gauge']), 3),
        'nearest_element': int(nearest['element']),
        'nearest_snap_km': round(float(nearest['km_from_gauge']), 3),
        'n_elements_in_radius': int(len(within)),
        'model_mean_flow_m3s': round(float(best['mean_flow_m3s']), 3),
        'flow_fraction_of_outlet': round(float(best['flow_fraction_of_outlet']), 4),
        'nearest_flow_fraction': round(float(nearest['flow_fraction_of_outlet']), 4),
        'dem_mean_m': round(float(best['dem_mean_m']), 1),
        'dem_min_m': round(float(best['dem_min_m']), 1),
        'on_modelled_channel': True,
    }


def elevation_verdict(alt_m, dem_mean_m, dem_min_m, max_diff_m):
    """Step 4. Containment in the cell's relief band first, tolerance second.

    A 500 m cell in this terrain spans hundreds of metres of real relief, so
    `dem_mean` alone is the wrong reference: a valley-floor gauge legitimately
    sits near `dem_min` while the cell mean sits on the hillside above it. The
    primary test is therefore whether the catalogue altitude falls inside
    [dem_min, dem_mean]; the flat tolerance is reported alongside as a
    fallback for gauges outside that band.
    """
    if any(pd.isna(v) for v in (alt_m, dem_mean_m, dem_min_m)):
        return {'elevation_ok': None,
                'elevation_note': cio.NOT_COMPUTABLE_TEXT}
    lo, hi = min(dem_min_m, dem_mean_m), max(dem_min_m, dem_mean_m)
    in_band = bool(lo <= alt_m <= hi)
    # Signed distance to the band, 0 inside it.
    if alt_m < lo:
        gap = alt_m - lo
    elif alt_m > hi:
        gap = alt_m - hi
    else:
        gap = 0.0
    return {
        'cell_relief_m': round(float(hi - lo), 1),
        'alt_minus_dem_mean_m': round(float(alt_m - dem_mean_m), 1),
        'alt_outside_band_m': round(float(gap), 1),
        'elevation_in_cell_band': in_band,
        'elevation_ok': bool(in_band or abs(gap) <= max_diff_m),
        'elevation_note': ('inside cell relief band' if in_band else
                           f'{abs(gap):.0f} m outside band'),
    }


# =============================================================================
# Step 5, per subzone
# =============================================================================
def record_overlap(installed, suspended, analysis_start, analysis_end):
    """Years of the analysis window the station's record period can cover.

    An upper bound from the declared instrument dates, not a completeness
    figure — gaps inside the period are invisible here and need the archive.
    """
    start = pd.Timestamp(analysis_start)
    end = pd.Timestamp(analysis_end)
    lo = max(start, installed) if pd.notna(installed) else start
    hi = min(end, suspended) if pd.notna(suspended) else end
    days = max((hi - lo).days, 0)
    return {
        'installed': None if pd.isna(installed) else installed.date(),
        'suspended': None if pd.isna(suspended) else suspended.date(),
        'record_overlap_years': round(days / 365.25, 1),
        'record_overlaps_window': bool(days > 0),
    }


def downstream_consistency(df, min_n=3):
    """Step 5. Ordered by catalogue altitude, does model flow rise downstream?

    The ordering variable (catalogue altitude) and the tested variable (routed
    flow fraction) come from independent sources, so this is a real check and
    not a tautology. Expect rho ~ -1: the lowest station carries the most flow.

    Declared untestable below `min_n` stations rather than reported as a
    correlation that a reader would over-read.
    """
    rows = []
    for szh, g in df.groupby('szh'):
        ok = g[g['on_modelled_channel'].eq(True)].dropna(
            subset=['alt_m', 'flow_fraction_of_outlet'])
        base = {'szh': int(szh), 'n_stations_on_channel': int(len(ok))}
        if len(ok) < min_n:
            rows.append({**base, 'testable': False,
                         'spearman_rho': np.nan, 'p_value': np.nan,
                         'order_consistent': None,
                         'note': f'{cio.NOT_COMPUTABLE_TEXT}: n={len(ok)} '
                                 f'< {min_n} stations on the modelled channel'})
            continue
        rho, p = spearmanr(ok['alt_m'], ok['flow_fraction_of_outlet'])
        # Also check the snapped DEM elevations fall in the same order — a bad
        # snap shows up as the model's own elevation disagreeing with altitude.
        rho_dem, _ = spearmanr(ok['alt_m'], ok['dem_mean_m'])
        rows.append({**base, 'testable': True,
                     'spearman_rho': round(float(rho), 3),
                     'p_value': round(float(p), 4),
                     'spearman_rho_alt_vs_snapped_dem': round(float(rho_dem), 3),
                     'order_consistent': bool(rho < 0),
                     'note': ('flow rises as altitude falls, as expected'
                              if rho < 0 else
                              'flow does NOT rise downstream — bad snaps or '
                              'mislabelled altitudes')})
    return pd.DataFrame(rows)


def flag_order_breakers(df):
    """Which individual station breaks the altitude/flow ordering.

    Within a subzone, a station whose flow fraction is lower than that of a
    station strictly above it cannot be on the same main stem.
    """
    df = df.copy()
    df['breaks_downstream_order'] = None
    for _, g in df.groupby('szh'):
        ok = g[g['on_modelled_channel'].eq(True)].dropna(
            subset=['alt_m', 'flow_fraction_of_outlet'])
        if len(ok) < 2:
            continue
        for i, row in ok.iterrows():
            higher = ok[ok['alt_m'] > row['alt_m']]
            df.loc[i, 'breaks_downstream_order'] = bool(
                (higher['flow_fraction_of_outlet'] >
                 row['flow_fraction_of_outlet']).any())
    return df


# =============================================================================
# CLI
# =============================================================================
@click.command()
@click.option('--stations',
              default='../data/external/zona26_cauca_mainstem_discharge_stations.csv',
              show_default=True,
              help='Curated main-stem discharge station list.')
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True,
              help='Directory holding the SZH_XXXX model directories.')
@click.option('--subzone_boundaries',
              default='../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp',
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True,
              help='Warm-up cutoff.')
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--max_snap_km', default=DEFAULT_MAX_SNAP_KM, show_default=True,
              help='Step 2 pass: snap distance, in km. The default is 2 model '
                   'cells at 500 m.')
@click.option('--search_radius_km', default=DEFAULT_MAX_SNAP_KM,
              show_default=True,
              help='Radius within which the STRONGEST channel element is '
                   'chosen rather than the nearest.')
@click.option('--min_flow_fraction', default=DEFAULT_MIN_FLOW_FRACTION,
              show_default=True,
              help='Step 3 pass: share of outlet flow. CONVENTION, not a '
                   'documented threshold — the raw fraction is always emitted.')
@click.option('--max_elev_diff_m', default=DEFAULT_MAX_ELEV_DIFF_M,
              show_default=True,
              help='Step 4 fallback tolerance for a station outside the cell '
                   'relief band. CONVENTION, not a documented threshold.')
@click.option('--min_n_downstream', default=3, show_default=True,
              help='Below this many on-channel stations, step 5 reports '
                   '"not computable" rather than a correlation.')
@click.option('--output_path', default='results')
def main(stations, data_path, subzone_boundaries, unique_field,
         analysis_start_date, end_date, max_snap_km, search_radius_km,
         min_flow_fraction, max_elev_diff_m, min_n_downstream, output_path):
    """Test each IDEAM gauge for main-stem placement in the SHETRAN network."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(stations).exists():
        raise SystemExit(f'station list not found at {stations}')

    boundaries = cio.load_subzone_boundaries(subzone_boundaries,
                                             with_geometry=True)
    df = load_stations(stations, boundaries)

    subzone_dirs = {cio.subzone_code(d): d
                    for d in cio.find_subzone_dirs(data_path, unique_field)}
    modelled = sorted(subzone_dirs)
    log.info(f" modelled subzones available: {modelled} "
             f"({len(modelled)} of 36)")

    in_modelled = df['szh'].isin(modelled)
    log.info(f" stations inside a modelled subzone: {int(in_modelled.sum())} "
             f"of {len(df)}")
    not_yet = df.loc[~in_modelled, 'szh'].dropna().astype(int).nunique()
    log.warning(
        f" {int((~in_modelled).sum())} stations lie in {not_yet} subzones that "
        f"have not been run. Their placement is {cio.NOT_COMPUTABLE_TEXT} — "
        f"there is no modelled channel network to test them against, and this "
        f"is a data gap, not a failure of the stations.")

    # -- steps 2-4, one HDF5 pass per subzone -------------------------------
    results, metas = [], {}
    for szh in modelled:
        g = df[df['szh'] == szh]
        if g.empty:
            log.info(f"   SZH_{szh}: no station in the list falls inside it")
            continue
        elements, meta = channel_elements(subzone_dirs[szh],
                                          analysis_start_date, end_date)
        metas[szh] = meta
        for _, st in g.iterrows():
            snap = snap_station(elements, st['lon'], st['lat'],
                                search_radius_km)
            rec = {'code8': st['code8'], 'name': st['name'], 'szh': int(szh),
                   'szh_name': st['szh_name'], 'szh_file': st['szh_file'],
                   'szh_agrees': st['szh_agrees'],
                   'szh_name_file': st['szh_name_file'],
                   'szh_name_agrees': st['szh_name_agrees'],
                   'alt_m': st['alt_m'],
                   'lon': st['lon'], 'lat': st['lat'],
                   'estado': st['Estado'], 'categoria': st['Categoria'],
                   'subzone_area_km2': meta.get('subzone_area_km2'),
                   'outlet_mean_flow_m3s': meta.get('outlet_mean_flow_m3s')}
            if snap is None:
                rec.update({'on_modelled_channel': False,
                            'note': 'subzone has no channel elements'})
                results.append(rec)
                continue
            rec['coord_precision'] = st['coord_precision']
            rec['coord_uncertainty_km'] = st['coord_uncertainty_km']
            rec.update(record_overlap(st['installed'], st['suspended'],
                                      analysis_start_date, end_date))
            rec.update(snap)

            # STEP 2 is the distance to the NEAREST channel element — "did the
            # coordinates land on a modelled channel at all". It must not be
            # measured on the chosen element, which is deliberately the
            # strongest within the radius and so is normally further away;
            # conflating the two makes step 2 fail for a reason that belongs
            # to step 3.
            rec['snap_km_nearest'] = snap['nearest_snap_km']
            rec['snap_cells_nearest'] = round(snap['nearest_snap_km']
                                              / MODEL_CELL_KM, 2)
            rec['snap_ok'] = bool(snap['nearest_snap_km'] <= max_snap_km)

            # A station whose coordinates are rounded more coarsely than the
            # snap tolerance cannot be placed on a branch at all. Recorded as
            # not-computable rather than passed or failed on a number its own
            # coordinates do not support.
            rec['coord_precision_sufficient'] = bool(
                st['coord_uncertainty_km'] <= max_snap_km)

            if not snap['on_modelled_channel']:
                rec['mainstem_ok'] = False
                rec['note'] = (f"no channel element within "
                               f"{search_radius_km} km")
                results.append(rec)
                continue

            rec.update(elevation_verdict(st['alt_m'], snap['dem_mean_m'],
                                         snap['dem_min_m'], max_elev_diff_m))
            rec['mainstem_ok'] = bool(
                snap['flow_fraction_of_outlet'] >= min_flow_fraction)
            rec['nearest_is_strongest'] = bool(
                snap['element'] == snap['nearest_element'])
            # How much the main-stem verdict depends on the search radius.
            rec['nearest_to_strongest_flow_gap'] = round(
                snap['flow_fraction_of_outlet']
                - snap['nearest_flow_fraction'], 4)
            rec['mainstem_ambiguous'] = bool(
                rec['nearest_to_strongest_flow_gap'] > AMBIGUITY_FLOW_GAP)
            # Labelled proxy only — see the module docstring.
            rec['model_drainage_proxy_km2'] = round(
                snap['flow_fraction_of_outlet'] * meta['subzone_area_km2'], 1)
            results.append(rec)

    if not results:
        raise SystemExit('no station falls inside any modelled subzone')

    res = pd.DataFrame(results)

    # -- step 5 -------------------------------------------------------------
    res = flag_order_breakers(res)
    order = downstream_consistency(res, min_n=min_n_downstream)

    # -- verdict ------------------------------------------------------------
    # A station "works" when it is on a modelled channel, snapped within
    # tolerance, carries a main-stem share of the flow, its altitude is
    # consistent with the DEM, and it does not break the downstream ordering.
    res['elevation_ok'] = res['elevation_ok'].astype('object')
    # The five geometric steps — the question asked.
    res['passes_placement'] = (
        res['on_modelled_channel'].eq(True)
        & res['snap_ok'].eq(True)
        & res['coord_precision_sufficient'].eq(True)
        & res['mainstem_ok'].eq(True)
        & res['elevation_ok'].eq(True)
        & ~res['breaks_downstream_order'].eq(True))
    # Placement is necessary but not sufficient: the record must also exist
    # inside the analysis window. Kept as a separate column so a placement
    # verdict is never confused with a data-availability one.
    res['usable_for_evidence_line_1'] = (
        res['passes_placement'] & res['record_overlaps_window'].eq(True))
    res['fail_reason'] = res.apply(_fail_reason, axis=1)

    # Sensitivity of the one convention that drives the shortlist.
    others = (res['on_modelled_channel'].eq(True)
              & res['snap_ok'].eq(True)
              & res['coord_precision_sufficient'].eq(True)
              & res['elevation_ok'].eq(True)
              & ~res['breaks_downstream_order'].eq(True))
    sens = pd.DataFrame([
        {'min_flow_fraction': t,
         'n_passing': int((others
                           & (res['flow_fraction_of_outlet'] >= t)).sum())}
        for t in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)])

    # The elevation convention is doing real work — it is what separates
    # CASA DE MAQUINAS (221 m) from PUENTE ARAGON (27 m) — so its sensitivity
    # is reported rather than left implicit.
    base_elev = (res['on_modelled_channel'].eq(True)
                 & res['snap_ok'].eq(True)
                 & res['coord_precision_sufficient'].eq(True)
                 & res['mainstem_ok'].eq(True)
                 & ~res['breaks_downstream_order'].eq(True))
    gap = res['alt_outside_band_m'].abs()
    elev_sens = pd.DataFrame([
        {'max_elev_diff_m': t,
         'n_passing': int((base_elev & (gap <= t)).sum())}
        for t in (0, 50, 100, 200, 300, 500, 1000)])

    # -- write --------------------------------------------------------------
    res = res.sort_values(['szh', 'alt_m'], ascending=[True, False])
    paths = {
        'mainstem_check_stations.csv': res,
        'mainstem_check_downstream_order.csv': order,
        'mainstem_check_threshold_sensitivity.csv': sens,
        'mainstem_check_elevation_sensitivity.csv': elev_sens,
        'mainstem_check_untested_stations.csv': df.loc[
            ~in_modelled, ['code8', 'name', 'szh', 'szh_name', 'szh_file',
                           'szh_agrees', 'szh_name_file', 'szh_name_agrees',
                           'alt_m', 'lon', 'lat', 'coord_precision',
                           'coord_uncertainty_km', 'Estado',
                           'Categoria']].assign(
            reason='subzone not modelled').sort_values('szh'),
    }
    for fname, frame in paths.items():
        frame.to_csv(out_dir / fname, index=False)
        log.info(f" wrote {fname} ({len(frame)} rows)")

    _report(res, order, sens, elev_sens, metas, max_snap_km,
            min_flow_fraction, max_elev_diff_m, len(df),
            int(in_modelled.sum()), modelled)


def _fail_reason(r):
    if not r['on_modelled_channel']:
        return 'not on a modelled channel'
    bits = []
    if not r.get('snap_ok'):
        bits.append(f"nearest channel {r.get('snap_km_nearest')} km away")
    if not r.get('coord_precision_sufficient'):
        bits.append(f"coordinates {r.get('coord_precision')} "
                    f"(+/-{r.get('coord_uncertainty_km')} km) — branch "
                    f"{cio.NOT_COMPUTABLE_TEXT}")
    if not r.get('mainstem_ok'):
        bits.append(f"carries only {r.get('flow_fraction_of_outlet'):.1%} "
                    f"of outlet flow")
    if r.get('elevation_ok') is not True:
        bits.append(f"elevation {r.get('elevation_note')}")
    if r.get('breaks_downstream_order') is True:
        bits.append('breaks downstream order')
    return '; '.join(bits) if bits else ''


def _report(res, order, sens, elev_sens, metas, max_snap_km,
            min_flow_fraction, max_elev_diff_m, n_all, n_in_modelled,
            modelled):
    def line(c=''):
        print(c)

    line()
    line('=' * 78)
    line('MAIN-STEM PLACEMENT CHECK')
    line('=' * 78)
    line(f'stations listed                 {n_all}')
    line(f'subzones modelled               {len(modelled)} of 36 {modelled}')
    line(f'stations inside a modelled SZH  {n_in_modelled}')
    line(f'thresholds  snap <= {max_snap_km} km | flow fraction >= '
         f'{min_flow_fraction} | elevation fallback {max_elev_diff_m} m')
    line()
    cols = ['code8', 'name', 'szh', 'alt_m', 'coord_precision',
            'snap_km_nearest', 'flow_fraction_of_outlet',
            'nearest_flow_fraction', 'mainstem_ambiguous', 'elevation_note',
            'breaks_downstream_order', 'passes_placement']
    line(res[cols].to_string(index=False))

    line()
    line('-- step 3: how far the main-stem call depends on the radius ' + '-' * 18)
    n_amb = int(res['mainstem_ambiguous'].eq(True).sum())
    n_same = int(res['mainstem_ambiguous'].eq(False).sum())
    line(f'at {n_same} of {len(res)} stations the nearest channel element '
         f'carries almost the same flow as the element chosen, so both lie on '
         f'the same branch and the snap is unambiguous.')
    line(f'at {n_amb} the nearest element carries >{AMBIGUITY_FLOW_GAP:.0%} '
         f'less of the outlet flow, so it is a DIFFERENT, much smaller branch. '
         f'A nearest-neighbour snap would have compared those main-stem '
         f'records against a tributary:')
    for _, r in res[res['mainstem_ambiguous'].eq(True)].iterrows():
        line(f"    {r['name']:<22} nearest {r['nearest_flow_fraction']:.2%} "
             f"of outlet at {r['snap_km_nearest']:.2f} km  ->  chosen "
             f"{r['flow_fraction_of_outlet']:.2%} at {r['snap_km']:.2f} km")

    line()
    line('-- step 4 threshold sensitivity (elevation fallback) ' + '-' * 25)
    line(elev_sens.to_string(index=False))

    line()
    line('-- step 5: downstream ordering (altitude vs routed flow) ' + '-' * 21)
    line(order.to_string(index=False))

    line()
    line('-- step 3 threshold sensitivity ' + '-' * 46)
    line(sens.to_string(index=False))

    good = res[res['passes_placement']]
    line()
    line('=' * 78)
    line(f'STATIONS THAT PASS ALL FIVE PLACEMENT STEPS: {len(good)} of '
         f'{n_in_modelled} tested ({n_all} listed)')
    line('=' * 78)
    if good.empty:
        line('none')
    else:
        line(good[['code8', 'name', 'szh', 'alt_m', 'snap_km_nearest',
                   'snap_km', 'flow_fraction_of_outlet',
                   'model_mean_flow_m3s', 'model_drainage_proxy_km2',
                   'estado', 'installed', 'suspended',
                   'record_overlap_years']].to_string(index=False))
        line()
        line('snap_km_nearest = distance to the nearest channel element '
             '(step 2).')
        line('snap_km         = distance to the element actually used, the '
             'strongest within the radius (step 3).')
        line('model_drainage_proxy_km2 is flow fraction x subzone area — a '
             'MODEL quantity, not an observed catchment area.')

        usable = res[res['usable_for_evidence_line_1']]
        dropped = good[~good['record_overlaps_window'].eq(True)]
        line()
        line('-' * 78)
        line(f'OF THOSE, WITH A RECORD PERIOD INSIDE THE ANALYSIS WINDOW: '
             f'{len(usable)}')
        line('-' * 78)
        if len(dropped):
            line('well placed but no data in the window:')
            for _, r in dropped.iterrows():
                line(f"    {r['name']:<22} installed {r['installed']}, "
                     f"suspended {r['suspended']} — "
                     f"{cio.NOT_COMPUTABLE_TEXT} for evidence line 1")
            line()
        line(usable[['code8', 'name', 'szh', 'alt_m',
                     'flow_fraction_of_outlet', 'installed', 'suspended',
                     'record_overlap_years']].to_string(index=False))

    # A station that misses on one test by a little is a different claim from
    # one that misses decisively, and the reader needs to see which.
    near = res[~res['passes_placement']
               & res['on_modelled_channel'].eq(True)].copy()
    near['n_fails'] = (
        (~near['snap_ok'].eq(True)).astype(int)
        + (~near['coord_precision_sufficient'].eq(True)).astype(int)
        + (~near['mainstem_ok'].eq(True)).astype(int)
        + (~near['elevation_ok'].eq(True)).astype(int)
        + near['breaks_downstream_order'].eq(True).astype(int))
    borderline = near[near['n_fails'] == 1]
    if len(borderline):
        line()
        line('-- fails on exactly ONE test — review rather than discard ' + '-' * 19)
        line(borderline[['code8', 'name', 'szh', 'alt_m', 'fail_reason']]
             .to_string(index=False))
    line()
    for _, r in res[~res['passes_placement']].iterrows():
        log.warning(f" REJECTED {r['code8']} {r['name']}: {r['fail_reason']}")
    line()


if __name__ == '__main__':
    main()
