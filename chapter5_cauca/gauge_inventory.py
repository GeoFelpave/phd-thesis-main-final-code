# -*- coding: utf-8 -*-
"""==============================================================================
Title          :gauge_inventory.py
Description    :Inventory of observed discharge gauges in the Cauca (Zona
               Hidrografica 26), joining IDEAM's national station catalogue
               to the HydroShare daily discharge archive. Section 5.3.
Author         :Luis FP Velasquez
Outputs        :cauca_gauge_inventory.csv, cauca_gauge_archive_uncatalogued.csv
Usage          :python gauge_inventory.py
                --catalogue=<catalogoNacional_estaciones.csv>
                --discharge_archive=<Discharge_Data/>
                --data_path=/path/to/cauca_runs --output_path=results

Inputs:
  catalogue : IDEAM national station catalogue (530 rows, 525 in Zona
              Hidrografica 26)
  archive   : Discharge_Data/<CODIGO>.csv, one daily series per station,
              'Datetime,Streamflow (m3/s)'

Stations are assigned to subzones by point-in-polygon against the
36-subzone IDEAM layer, not by the catalogue's SUBZONA_HI field (the two
disagree for 6 of 49). A gauge drains only the area above it, and the
catalogue gives no drainage area, so each gauge's elevation above its
subzone outlet (the DEM minimum) is reported as a proxy. A gauge is flagged
outlet_comparable only when it lies within --outlet_tolerance_m of the
outlet.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio

log = cio.setup_logging()

# IDEAM CATEGORIA values that denote a discharge (water-level/flow) station.
DISCHARGE_CATEGORIES = {'Limnimétrica', 'Limnigráfica'}

# Default locations on the external volumes. Passed as CLI arguments so a run
# never silently depends on a mount being present.
DEFAULT_CATALOGUE = '../data/external/catalogoNacional_estaciones.csv'
DEFAULT_ARCHIVE = '../data/external/Discharge_Data'


def _point_in_ring(x, y, ring):
    """Ray-casting point-in-polygon for one ring of (lon, lat) vertices."""
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and \
           (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


def locate_subzone(lon, lat, boundaries):
    """(szh, name) of the subzone containing a point, or (None, None)."""
    for row in boundaries.itertuples():
        if any(_point_in_ring(lon, lat, ring) for ring in row.parts):
            return row.szh, row.name
    return None, None


def load_catalogue(path, boundaries, zone_name='Cauca'):
    """IDEAM catalogue rows for discharge stations in the named zone,
    with each station located spatially against the subzone layer.
    """
    cat = pd.read_csv(path, dtype={'CODIGO': str})
    log.info(f" catalogue: {len(cat)} stations")

    zone = cat[cat['ZONA_HIDRO'].astype(str).str.strip().str.lower()
               == zone_name.lower()].copy()
    log.info(f"   in Zona Hidrografica '{zone_name}': {len(zone)}")

    q = zone[zone['CATEGORIA'].isin(DISCHARGE_CATEGORIES)].copy()
    log.info(f"   of discharge category {sorted(DISCHARGE_CATEGORIES)}: {len(q)}")

    q['lat'] = pd.to_numeric(q['LATITUD'], errors='coerce')
    q['lon'] = pd.to_numeric(q['LONGITUD'], errors='coerce')
    q[['szh', 'szh_name']] = q.apply(
        lambda r: pd.Series(locate_subzone(r['lon'], r['lat'], boundaries)),
        axis=1)

    outside = int(q['szh'].isna().sum())
    if outside:
        log.warning(f" {outside} station(s) fall outside every Zona 26 "
                    f"polygon despite a Cauca zone label — excluded")

    # The catalogue's own SUBZONA_HI is a text field and disagrees with the
    # geometry for a minority of stations. The geometry wins; the
    # disagreements are recorded rather than silently resolved.
    named = q['SUBZONA_HI'].astype(str).str.strip()
    q['subzona_catalogue'] = named
    q['subzona_agrees'] = named == q['szh_name'].fillna('')
    n_dis = int((~q['subzona_agrees'] & q['szh'].notna()).sum())
    if n_dis:
        log.warning(f" {n_dis} station(s) have a SUBZONA_HI text label that "
                    f"disagrees with point-in-polygon; the geometry is used")

    # Two Cauca-labelled stations carry a 25xxxxxx code (25 is the Magdalena
    # zone prefix). Recorded, not corrected.
    q['code_prefix_matches_zone'] = q['CODIGO'].str.startswith('26')
    odd = q[~q['code_prefix_matches_zone']]
    for _, r in odd.iterrows():
        log.warning(f" station {r['CODIGO']} ({r['NOMBRE'].split('[')[0].strip()}) "
                    f"is labelled Zona Hidrografica Cauca but its code does "
                    f"not start with 26")
    return q


def record_statistics(code, archive, analysis_start, analysis_end):
    """Record period, completeness and flow statistics for one station."""
    path = Path(archive) / f'{code}.csv'
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=['Datetime'])
    df.columns = ['date', 'Discharge']
    df['Discharge'] = pd.to_numeric(df['Discharge'], errors='coerce')

    window = df[(df['date'] >= pd.Timestamp(analysis_start)) &
                (df['date'] < pd.Timestamp(analysis_end))].dropna(
                    subset=['Discharge'])
    expected = (pd.Timestamp(analysis_end) -
                pd.Timestamp(analysis_start)).days
    if window.empty:
        return {'record_start': df['date'].min().date(),
                'record_end': df['date'].max().date(),
                'n_valid_days': 0, 'completeness_pct': 0.0}

    q = window['Discharge']
    return {
        'record_start': df['date'].min().date(),
        'record_end': df['date'].max().date(),
        'n_valid_days': int(len(window)),
        'completeness_pct': round(100.0 * len(window) / expected, 1),
        'obs_mean_m3s': round(float(q.mean()), 3),
        'obs_median_m3s': round(float(q.median()), 3),
        'obs_q95_m3s': round(float(q.quantile(0.05)), 3),
        'obs_q95_over_qmean': round(float(q.quantile(0.05) / q.mean()), 4),
        'obs_min_m3s': round(float(q.min()), 4),
        'obs_max_m3s': round(float(q.max()), 2),
    }


def subzone_outlet_elevations(data_path, unique_field='SZH'):
    """Outlet elevation per modelled subzone, taken as the DEM minimum over
    active cells — the lowest point water leaves by.
    """
    out = {}
    for d in cio.find_subzone_dirs(data_path, unique_field):
        grids = cio.read_subzone_grids(d, grids=('mask', 'dem_mean'))
        stats = cio.elevation_stats(grids)
        if stats:
            out[cio.subzone_code(d)] = stats['elev_min_m']
    return out


def build_inventory(catalogue, archive, boundaries, outlet_elevations,
                    analysis_start, analysis_end, outlet_tolerance_m,
                    min_completeness_pct):
    """Join catalogue metadata to record statistics for every station that
    has a file, and flag which are comparable to a modelled subzone outlet.
    """
    rows = []
    for _, st in catalogue.iterrows():
        stats = record_statistics(st['CODIGO'], archive, analysis_start,
                                  analysis_end)
        if stats is None:
            continue
        szh = st['szh']
        alt = pd.to_numeric(st['ALTITUD'], errors='coerce')
        outlet = outlet_elevations.get(szh)

        row = {
            'code': st['CODIGO'],
            'name': str(st['NOMBRE']).split('[')[0].strip(),
            'szh': szh,
            'szh_name': st['szh_name'],
            'zone': cio.zone_for_subzone(szh) if pd.notna(szh) else None,
            'category': st['CATEGORIA'],
            'estado': st['ESTADO'],
            'corriente': st['CORRIENTE'],
            'municipio': st['MUNICIPIO'],
            'lat': st['lat'], 'lon': st['lon'], 'altitude_m': alt,
            'subzona_catalogue': st['subzona_catalogue'],
            'subzona_agrees_with_geometry': st['subzona_agrees'],
            **stats,
        }
        row['subzone_modelled'] = outlet is not None
        row['subzone_outlet_elev_m'] = outlet
        row['m_above_subzone_outlet'] = (
            round(alt - outlet, 1)
            if outlet is not None and np.isfinite(alt) else np.nan)
        row['outlet_comparable'] = bool(
            outlet is not None and np.isfinite(alt)
            and abs(alt - outlet) <= outlet_tolerance_m)
        row['meets_completeness_threshold'] = (
            bool(row['completeness_pct'] >= min_completeness_pct)
            if min_completeness_pct is not None else None)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        log.warning(" no station in the catalogue has a discharge file")
        return df
    return df.sort_values('completeness_pct', ascending=False).reset_index(
        drop=True)


def unmatched_archive_files(catalogue, archive, zone_prefix='26'):
    """Archive files for the zone that are absent from the catalogue.

    Recorded rather than ignored: these are usable series whose metadata is
    missing, most likely decommissioned stations dropped from the current
    national catalogue.
    """
    on_disk = {p.stem for p in Path(archive).glob(f'{zone_prefix}*.csv')}
    known = set(catalogue['CODIGO'])
    missing = sorted(on_disk - known)
    if missing:
        log.warning(f" {len(missing)} archive file(s) for zone {zone_prefix} "
                    f"have no catalogue entry (no name, coordinates or "
                    f"subzone): {', '.join(missing)}")
    return missing


@click.command()
@click.option('--catalogue', default=DEFAULT_CATALOGUE, show_default=True,
              help='IDEAM national station catalogue CSV.')
@click.option('--discharge_archive', default=DEFAULT_ARCHIVE,
              show_default=True,
              help='Directory of per-station daily discharge CSVs.')
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--subzone_boundaries',
              default='../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp',
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--zone_name', default='Cauca', show_default=True,
              help="ZONA_HIDRO value to filter the catalogue on.")
@click.option('--analysis_start_date', default='1990-01-01', show_default=True)
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--outlet_tolerance_m', default=100.0, show_default=True,
              help='A gauge within this many metres of the subzone outlet '
                   'elevation is treated as outlet-comparable.')
@click.option('--min_completeness_pct', type=float, default=None,
              help='Record-completeness inclusion threshold. UNDEFINED in the '
                   'source documents; omitted -> no station is filtered.')
@click.option('--output_path', default='results')
def main(catalogue, discharge_archive, data_path, subzone_boundaries,
         unique_field, zone_name, analysis_start_date, end_date,
         outlet_tolerance_m, min_completeness_pct, output_path):
    """Build the Cauca observed-gauge inventory (Section 5.3)."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p, label in ((catalogue, 'catalogue'),
                     (discharge_archive, 'discharge archive')):
        if not Path(p).exists():
            raise SystemExit(
                f'{label} not found at {p} — it lives on an external volume; '
                f'mount it or pass the right path.')

    boundaries = cio.load_subzone_boundaries(subzone_boundaries,
                                             with_geometry=True)
    cat = load_catalogue(catalogue, boundaries, zone_name)
    outlets = subzone_outlet_elevations(data_path, unique_field)
    log.info(f" modelled subzones with an outlet elevation: {sorted(outlets)}")

    inv = build_inventory(cat, discharge_archive, boundaries, outlets,
                          analysis_start_date, end_date, outlet_tolerance_m,
                          min_completeness_pct)
    missing = unmatched_archive_files(cat, discharge_archive)

    target = out_dir / 'cauca_gauge_inventory.csv'
    inv.to_csv(target, index=False)
    log.info(f" wrote {target} ({len(inv)} stations)")
    if missing:
        pd.DataFrame({'code': missing}).to_csv(
            out_dir / 'cauca_gauge_archive_uncatalogued.csv', index=False)

    # Headline counts, and the correction they imply for chapter3.tex.
    log.info(f" {len(inv)} Cauca discharge stations have a usable record")
    for t in (90, 80, 70, 50):
        log.info(f"   completeness >= {t}%: {(inv['completeness_pct'] >= t).sum()}")
    log.warning(
        f" Chapter 3's study-area section describes the network as '5-8 "
        f"stations with 40-70% data completeness'. The catalogue and archive "
        f"give {len(inv)} stations with records, "
        f"{(inv['completeness_pct'] >= 80).sum()} of them above 80% "
        f"completeness over {analysis_start_date}-{end_date}.")

    n_sub = inv['szh'].nunique()
    log.info(f" stations fall in {n_sub} of 36 subzones")
    comparable = inv[inv['outlet_comparable']]
    log.info(f" outlet-comparable gauges in a MODELLED subzone: "
             f"{len(comparable)}")

    print('\n=== gauges in modelled subzones ===')
    mod = inv[inv['subzone_modelled']].sort_values(
        ['szh', 'm_above_subzone_outlet'])
    if mod.empty:
        print('  none')
    else:
        print(mod[['szh', 'code', 'name', 'completeness_pct', 'obs_mean_m3s',
                   'altitude_m', 'subzone_outlet_elev_m',
                   'm_above_subzone_outlet', 'outlet_comparable']
                  ].to_string(index=False))

    print('\n=== best-covered station per subzone ===')
    best = inv.sort_values('completeness_pct', ascending=False).groupby(
        'szh').head(1)
    print(best[['szh', 'szh_name', 'code', 'name', 'completeness_pct',
                'obs_mean_m3s']].sort_values('szh').to_string(index=False))


if __name__ == '__main__':
    main()
