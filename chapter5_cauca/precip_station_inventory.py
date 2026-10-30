"""==============================================================================
Title          :precip_station_inventory.py
Description    :Lists the IDEAM stations in Zona Hidrografica 26 whose
               category includes a rain gauge, with location, positional
               precision, subzone, record period and ERA5-Land elevation
               band. Section 5.3.
Author         :Luis FP Velasquez
Outputs        :cauca_all_stations_by_category.csv, cauca_precip_stations.csv,
               cauca_precip_stations_in_modelled_subzones.csv
Usage          :python precip_station_inventory.py
                --catalogue=<catalogo_de_estaciones.csv>
                --data_path=/path/to/cauca_runs --output_path=results
==============================================================================

The main-stem station list contains only discharge stations (Limnimetrica
or Limnigrafica), so the precipitation network comes from the full national
catalogue, which is cleaned first:

1. It is triplicated: 5,698 Cauca rows are 1,918 unique stations (1,863
   appear three times, 54 twice, 1 once).
2. The duplicate rows are not identical: about 2% of codes have a
   conflicting value in some field (coordinates for 10, Entidad for 43,
   Categoria for 2). Conflicts are resolved by majority vote per field and
   every conflicted station is flagged.
3. `Codigo` is inconsistently zero-padded (`0026090930` and `26090930` are
   the same station). The code given in brackets in `Nombre` is used;
   stripping leading zeros reproduces it for 5,692 of 5,698 rows.

The catalogue lists station categories, not the variables each station
recorded, and no precipitation time series were available for this work.
The counts are therefore counts of candidate stations, reported in tiers by
how certain it is that the category includes a rain gauge.
"""
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio
from gauge_inventory import locate_subzone
from mainstem_check import coordinate_precision, record_overlap

log = cio.setup_logging()

DEFAULT_CATALOGUE = '../data/external/catalogo_de_estaciones.csv'

# IDEAM station categories, grouped by how certain it is that the station
# records precipitation. The grouping follows IDEAM's category definitions;
# the catalogue itself lists no variables, so tier membership is an inference
# from the category name and is labelled as such throughout.
PRECIP_TIERS = {
    # Precipitation is the defining measurement.
    'Pluviométrica': 'primary',
    'Pluviográfica': 'primary',
    # A standard climate suite, of which a rain gauge is part.
    'Climatológica Ordinaria': 'climate_suite',
    'Climatológica Principal': 'climate_suite',
    'Agrometeorológica': 'climate_suite',
    'Sinóptica Principal': 'climate_suite',
    'Sinóptica Secundaria': 'climate_suite',
    # Instrumentation varies by station; cannot be assumed either way.
    'Meteorológica Especial': 'uncertain',
    'HidroMeteorologica': 'uncertain',
    # No precipitation measurement.
    'Limnimétrica': 'none',
    'Limnigráfica': 'none',
    'Radio Sonda': 'none',
    'Meteorologica Marina': 'none',
    'Ambiental': 'none',
}

TIER_ORDER = ['primary', 'climate_suite', 'uncertain', 'none']

# Fields resolved by majority vote across a station's duplicate rows.
VOTED_FIELDS = ['Nombre', 'Categoria', 'Estado', 'Altitud', 'LATITUD',
                'LONGITUD', 'Fecha_instalacion', 'Fecha_suspension',
                'Entidad', 'Municipio', 'Departamento', 'Corriente',
                'Subzona hidrografica', 'Tecnologia']


def _majority(series):
    """Most common non-null value, or the first if all are null."""
    s = series.dropna()
    if s.empty:
        return np.nan
    return s.mode().iloc[0]


def load_catalogue(path, zone_name='Cauca'):
    """Deduplicated station records for one Zona Hidrografica.

    Returns (DataFrame, conflict report). One row per station, every field
    resolved by majority vote, with `n_source_rows` and `conflicting_fields`
    recorded so the repair is auditable rather than invisible.
    """
    raw = pd.read_csv(path, dtype=str)
    log.info(f" catalogue rows: {len(raw)}")

    z = raw[raw['Zona Hidrografica'].astype(str).str.strip() == zone_name].copy()
    log.info(f"   in Zona Hidrografica '{zone_name}': {len(z)} rows")

    # `Codigo` is inconsistently zero-padded; the bracketed code in `Nombre` is
    # the authority. Checked, not assumed.
    z['code'] = z['Codigo'].astype(str).str.lstrip('0')
    bracketed = z['Nombre'].astype(str).str.extract(r'\[(\d+)\]')[0]
    agree = (z['code'] == bracketed).sum()
    missing = int(bracketed.isna().sum())
    log.info(f"   stripped Codigo matches the code inside Nombre for "
             f"{agree}/{len(z)} rows ({missing} rows carry no bracketed code)")

    n_unique = z['code'].nunique()
    if n_unique < len(z):
        counts = z['code'].value_counts().value_counts().sort_index()
        log.warning(
            f" the catalogue is DUPLICATED: {len(z)} rows are {n_unique} "
            f"stations ({counts.to_dict()} -> rows per station). Counting off "
            f"the raw file would inflate every total by about {len(z)/n_unique:.1f}x.")

    grouped = z.groupby('code')
    nun = grouped[VOTED_FIELDS].nunique()
    conflicted = nun[(nun > 1).any(axis=1)]
    if len(conflicted):
        per_field = {c: int((nun[c] > 1).sum()) for c in VOTED_FIELDS
                     if (nun[c] > 1).any()}
        log.warning(
            f" {len(conflicted)} of {n_unique} stations have duplicate rows "
            f"that DISAGREE: {per_field}. Resolved by majority vote per field, "
            f"flagged in `conflicting_fields`, not dropped.")

    out = grouped[VOTED_FIELDS].agg(_majority).reset_index()
    out['n_source_rows'] = grouped.size().values
    out['conflicting_fields'] = [
        ','.join(c for c in VOTED_FIELDS if nun.loc[code, c] > 1)
        for code in out['code']]
    return out


def classify(df):
    """Attach the precipitation tier, loudly refusing to guess unknown ones."""
    df = df.copy()
    df['precip_tier'] = df['Categoria'].map(PRECIP_TIERS)
    unknown = df[df['precip_tier'].isna()]['Categoria'].dropna().unique()
    for cat in unknown:
        log.warning(f" category '{cat}' is not in PRECIP_TIERS — left "
                    f"unclassified rather than guessed. Add it deliberately.")
    df['precip_tier'] = df['precip_tier'].fillna('unclassified')
    df['measures_precipitation'] = df['precip_tier'].map(
        {'primary': True, 'climate_suite': True,
         'uncertain': None, 'none': False, 'unclassified': None})
    return df


def era5_band(alt_m):
    """Which ERA5-Land elevation-correction band a station falls in.

    The thesis defines factors for 1,000-2,000 m, 2,000-3,500 m and >3,500 m
    (chapter3.tex:635). Below 1,000 m NO factor is defined — a station there
    cannot test a correction that does not exist, which is the point of
    reporting the band at all.
    """
    if pd.isna(alt_m):
        return {'era5_band': cio.NOT_COMPUTABLE_TEXT, 'era5_factor': np.nan}
    if alt_m < cio.ERA5_CORRECTION_UNDEFINED_BELOW_M:
        return {'era5_band': f'<{cio.ERA5_CORRECTION_UNDEFINED_BELOW_M} m',
                'era5_factor': np.nan}
    for (lo, hi), factor in cio.ERA5_CORRECTION_BANDS:
        if alt_m >= lo and (hi is None or alt_m < hi):
            return {'era5_band': f'{lo}-{hi} m' if hi else f'>{lo} m',
                    'era5_factor': factor}
    return {'era5_band': cio.NOT_COMPUTABLE_TEXT, 'era5_factor': np.nan}


def locate_and_measure(df, boundaries, analysis_start, analysis_end):
    """Position, precision, subzone, record period and ERA5 band per station."""
    df = df.copy()
    df['name'] = (df['Nombre'].astype(str)
                  .str.replace(r'\s*\[\d+\]\s*$', '', regex=True).str.strip())
    df['lon'] = pd.to_numeric(df['LONGITUD'], errors='coerce')
    df['lat'] = pd.to_numeric(df['LATITUD'], errors='coerce')
    df['alt_m'] = pd.to_numeric(
        df['Altitud'].astype(str).str.replace(',', '', regex=False),
        errors='coerce')

    n_bad = int(df[['lon', 'lat']].isna().any(axis=1).sum())
    if n_bad:
        log.warning(f" {n_bad} station(s) have unparseable coordinates")

    prec = df.apply(lambda r: pd.Series(
        coordinate_precision(r['LONGITUD'], r['LATITUD']),
        index=['coord_precision', 'coord_uncertainty_km']), axis=1)
    df = pd.concat([df, prec], axis=1)

    df['installed'] = pd.to_datetime(df['Fecha_instalacion'],
                                     format='%d/%m/%Y', errors='coerce')
    df['suspended'] = pd.to_datetime(df['Fecha_suspension'],
                                     format='%d/%m/%Y', errors='coerce')
    rec = df.apply(lambda r: pd.Series(record_overlap(
        r['installed'], r['suspended'], analysis_start, analysis_end)), axis=1)
    df = pd.concat([df, rec.drop(columns=['installed', 'suspended'])], axis=1)

    df = pd.concat([df, df['alt_m'].apply(
        lambda a: pd.Series(era5_band(a)))], axis=1)

    log.info(" locating stations against the 36-subzone layer "
             "(point-in-polygon)...")
    located = df.apply(lambda r: pd.Series(
        locate_subzone(r['lon'], r['lat'], boundaries),
        index=['szh', 'szh_name']), axis=1)
    df = pd.concat([df, located], axis=1)

    outside = int(df['szh'].isna().sum())
    if outside:
        log.warning(
            f" {outside} station(s) labelled Zona Hidrografica Cauca fall "
            f"outside every Zona 26 polygon. Recorded, not corrected.")

    # As in mainstem_check: the catalogue's own subzone text and the geometry
    # disagree for some stations, and the geometry is used.
    def _norm(s):
        return (str(s).strip().lower().replace('í', 'i').replace('ñ', 'n')
                .replace('  ', ' '))
    df['szh_name_catalogue'] = df['Subzona hidrografica']
    df['szh_name_agrees'] = (df['szh_name_catalogue'].map(_norm)
                             == df['szh_name'].map(_norm))
    log.info(f" catalogue subzone NAME agrees with geometry for "
             f"{int(df['szh_name_agrees'].sum())}/{len(df)} stations")
    return df


def dem_cross_check(df, data_path, unique_field, tolerance_m=50.0):
    """Catalogue altitude vs the model DEM at each station's own cell.

    Only possible inside a modelled subzone, and worth doing there: it is the
    one independent test of the catalogue's altitude field. A station recorded
    at 124 m inside a subzone whose DEM never drops below ~979 m cannot be
    where the catalogue says it is, and that is invisible without this check.

    Uses the 500 m grid and DEM only — no HDF5 read — so it is cheap.
    """
    df = df.copy()
    for col in ['dem_mean_m', 'dem_min_m', 'alt_minus_dem_mean_m',
                'alt_outside_dem_range_m']:
        df[col] = np.nan
    df['dem_check'] = cio.NOT_COMPUTABLE_TEXT

    dirs = {cio.subzone_code(d): d
            for d in cio.find_subzone_dirs(data_path, unique_field)}
    for szh, d in dirs.items():
        idx = df.index[df['szh'] == szh]
        if not len(idx):
            continue
        grids = cio.read_subzone_grids(d, grids=('mask', 'dem_mean', 'dem_min'))
        mask_header, mask_array = grids['mask']
        active = cio.active_mask(mask_header, mask_array)
        dem_mean, dem_min = grids['dem_mean'][1], grids['dem_min'][1]
        lon, lat = cio.grid_cell_lonlat(d)
        # Subzone-wide DEM range over active cells, for the plausibility test.
        lo = float(np.nanmin(np.where(active, dem_min, np.nan)))
        hi = float(np.nanmax(np.where(active, dem_mean, np.nan)))

        for i in idx:
            g_lon, g_lat = df.at[i, 'lon'], df.at[i, 'lat']
            if pd.isna(g_lon) or pd.isna(g_lat):
                continue
            km = np.hypot((lon - g_lon) * 111.32 * np.cos(np.radians(g_lat)),
                          (lat - g_lat) * 110.57)
            km = np.where(active, km, np.inf)
            r, c = np.unravel_index(np.argmin(km), km.shape)
            alt = df.at[i, 'alt_m']
            df.at[i, 'dem_mean_m'] = round(float(dem_mean[r, c]), 1)
            df.at[i, 'dem_min_m'] = round(float(dem_min[r, c]), 1)
            if pd.isna(alt):
                continue
            df.at[i, 'alt_minus_dem_mean_m'] = round(
                float(alt - dem_mean[r, c]), 1)
            # Against the whole subzone's DEM range, not just one cell: the
            # question is "could the station be in this subzone at all".
            gap = 0.0 if lo <= alt <= hi else (alt - lo if alt < lo else alt - hi)
            df.at[i, 'alt_outside_dem_range_m'] = round(float(gap), 1)
            # A few metres outside a 500 m DEM's range is DEM error, not a bad
            # station. The tolerance is a convention, exposed as a CLI flag,
            # and the raw gap is always emitted so it can be reapplied.
            if abs(gap) <= tolerance_m:
                df.at[i, 'dem_check'] = (
                    'plausible' if gap == 0 else
                    f'plausible ({abs(gap):.0f} m outside range, within '
                    f'{tolerance_m:.0f} m tolerance)')
            else:
                df.at[i, 'dem_check'] = (
                    f'IMPOSSIBLE: {abs(gap):.0f} m outside the subzone DEM '
                    f'range {lo:.0f}-{hi:.0f} m')

    impossible = df[df['dem_check'].astype(str).str.startswith('IMPOSSIBLE')]
    if len(impossible):
        log.warning(
            f" {len(impossible)} station(s) in a modelled subzone have a "
            f"catalogue altitude outside that subzone's entire DEM range. "
            f"Either the altitude or the coordinates are wrong:")
        for _, r in impossible.iterrows():
            log.warning(f"    {r['code']} {r['name']} ({r['Categoria']}): "
                        f"{r['alt_m']:.0f} m — {r['dem_check']}")
    return df


@click.command()
@click.option('--catalogue', default=DEFAULT_CATALOGUE, show_default=True,
              help='IDEAM national station catalogue CSV.')
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--subzone_boundaries',
              default='../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp',
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--zone_name', default='Cauca', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True)
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--dem_range_tolerance_m', default=50.0, show_default=True,
              help='How far outside the subzone DEM range a catalogue '
                   'altitude may sit before it is called impossible. '
                   'CONVENTION, not a documented threshold; the raw gap is '
                   'always emitted so it can be reapplied.')
@click.option('--output_path', default='results')
def main(catalogue, data_path, subzone_boundaries, unique_field, zone_name,
         analysis_start_date, end_date, dem_range_tolerance_m, output_path):
    """Inventory the precipitation-measuring stations of Zona Hidrografica 26."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(catalogue).exists():
        raise SystemExit(f'catalogue not found at {catalogue}')

    boundaries = cio.load_subzone_boundaries(subzone_boundaries,
                                             with_geometry=True)
    df = classify(load_catalogue(catalogue, zone_name))
    df = locate_and_measure(df, boundaries, analysis_start_date, end_date)

    modelled = sorted(cio.subzone_code(d)
                      for d in cio.find_subzone_dirs(data_path, unique_field))
    df['in_modelled_subzone'] = df['szh'].isin(modelled)

    # A code whose first two digits are not 26 sits in Zona 26 geometrically
    # but is numbered under another zone. Recorded, never corrected.
    df['code_prefix_matches_zone'] = df['code'].astype(str).str.startswith('26')
    odd = df[~df['code_prefix_matches_zone'] & df['szh'].notna()]
    if len(odd):
        log.warning(
            f" {len(odd)} station(s) fall inside a Zona 26 polygon but carry a "
            f"code numbered under another zone: "
            f"{sorted(odd['code'].str[:2].unique())}")

    df = dem_cross_check(df, data_path, unique_field,
                         tolerance_m=dem_range_tolerance_m)
    precip = df[df['precip_tier'].isin(['primary', 'climate_suite'])].copy()

    cols = ['code', 'name', 'Categoria', 'precip_tier', 'Estado', 'Tecnologia',
            'Entidad', 'alt_m', 'era5_band', 'era5_factor', 'lon', 'lat',
            'coord_precision', 'coord_uncertainty_km', 'szh', 'szh_name',
            'szh_name_catalogue', 'szh_name_agrees', 'in_modelled_subzone',
            'code_prefix_matches_zone', 'dem_mean_m', 'dem_min_m',
            'alt_minus_dem_mean_m', 'alt_outside_dem_range_m', 'dem_check',
            'Departamento', 'Municipio', 'Corriente', 'installed', 'suspended',
            'record_overlap_years', 'record_overlaps_window', 'n_source_rows',
            'conflicting_fields']
    frames = {
        'cauca_precip_stations.csv': precip[cols].sort_values(
            ['szh', 'precip_tier', 'alt_m']),
        'cauca_precip_stations_in_modelled_subzones.csv':
            precip.loc[precip['in_modelled_subzone'], cols].sort_values(
                ['szh', 'alt_m']),
        'cauca_all_stations_by_category.csv': df[cols].sort_values(
            ['precip_tier', 'szh', 'alt_m']),
    }
    for fname, frame in frames.items():
        frame.to_csv(out_dir / fname, index=False)
        log.info(f" wrote {fname} ({len(frame)} rows)")

    _report(df, precip, modelled, analysis_start_date, end_date)


def _report(df, precip, modelled, start, end):
    def line(c=''):
        print(c)

    line()
    line('=' * 78)
    line('PRECIPITATION STATIONS — ZONA HIDROGRAFICA 26 (CAUCA)')
    line('=' * 78)
    line(f'unique stations in the zone   {len(df)}')
    line(f'analysis window               {start} to {end}')
    line()
    line('-- by category, deduplicated ' + '-' * 49)
    tab = (df.groupby(['precip_tier', 'Categoria'])
             .size().rename('stations').reset_index())
    tab['precip_tier'] = pd.Categorical(tab['precip_tier'],
                                        TIER_ORDER + ['unclassified'],
                                        ordered=True)
    line(tab.sort_values(['precip_tier', 'stations'],
                         ascending=[True, False]).to_string(index=False))

    line()
    line('-- tier totals ' + '-' * 63)
    line(f"  primary        {int((df['precip_tier'] == 'primary').sum()):>5}   "
         f"precipitation is the defining measurement")
    line(f"  climate_suite  {int((df['precip_tier'] == 'climate_suite').sum()):>5}   "
         f"a rain gauge is part of the standard suite")
    line(f"  uncertain      {int((df['precip_tier'] == 'uncertain').sum()):>5}   "
         f"instrumentation varies — not counted either way")
    line(f"  none           {int((df['precip_tier'] == 'none').sum()):>5}   "
         f"discharge, sounding, air quality")
    line(f"  CANDIDATES     {len(precip):>5}   primary + climate_suite")

    line()
    line('-- record period vs the analysis window ' + '-' * 38)
    line(f"  candidates whose record period covers part of {start[:4]}-{end[:4]}: "
         f"{int(precip['record_overlaps_window'].sum())}")
    act = precip[precip['Estado'].eq('Activa')]
    line(f"  of those, currently Activa: {int(act['record_overlaps_window'].sum())}")

    line()
    line('-- ERA5-Land elevation-correction band ' + '-' * 38)
    band = (precip.groupby('era5_band')
                  .agg(stations=('code', 'size'),
                       factor=('era5_factor', 'first')).reset_index())
    line(band.to_string(index=False))
    undef = int((precip['era5_band'] ==
                 f'<{cio.ERA5_CORRECTION_UNDEFINED_BELOW_M} m').sum())
    line(f"  {undef} candidates sit below {cio.ERA5_CORRECTION_UNDEFINED_BELOW_M} m, "
         f"where the thesis defines NO correction factor.")

    line()
    line('-- coordinate precision ' + '-' * 53)
    line(precip['coord_precision'].value_counts().to_string())

    line()
    line('=' * 78)
    line(f'IN THE {len(modelled)} MODELLED SUBZONES {modelled}')
    line('=' * 78)
    inm = precip[precip['in_modelled_subzone']]
    if inm.empty:
        line(f'none — {cio.NOT_COMPUTABLE_TEXT}')
    else:
        line(inm[['code', 'name', 'Categoria', 'precip_tier', 'Estado',
                  'alt_m', 'era5_band', 'szh', 'record_overlap_years',
                  'dem_check']]
             .sort_values(['szh', 'alt_m'], ascending=[True, False])
             .to_string(index=False))

        # The number that matters: a station only tests the model's input if
        # its declared record spans the whole window and its position is
        # physically possible.
        full = inm[(inm['record_overlap_years'] >= 30)
                   & inm['dem_check'].astype(str).str.startswith('plausible')]
        line()
        line('per subzone — candidates, and those with a full-window record '
             'AND a plausible altitude:')
        summary = (inm.groupby('szh').size().rename('candidates')
                   .to_frame()
                   .join(full.groupby('szh').size().rename('full_window'))
                   .join(inm[inm['Estado'].eq('Activa')].groupby('szh')
                         .size().rename('active'))
                   .fillna(0).astype(int).reset_index())
        line(summary.to_string(index=False))
        line()
        sites = full.assign(
            loc=list(zip(full['lon'].round(3), full['lat'].round(3))))
        line()
        line(f'TOTAL usable candidates across the modelled subzones: '
             f'{len(full)} of {len(inm)}, at {sites["loc"].nunique()} '
             f'distinct sites')
        line()
        line('operating agency — data must be requested from each, not just '
             'IDEAM:')
        line(full['Entidad'].value_counts().to_string())
        line('"Usable" here means declared record period >= 30 of the 31 years '
             'AND altitude inside the subzone DEM range.')
        line('It does NOT mean the data exists or is complete — that needs a '
             'precipitation archive, which is not mounted.')
    line()
    log.warning(
        " these are CANDIDATES from station category alone. The catalogue "
        "lists no per-variable inventory and no precipitation data archive is "
        "mounted, so no station here is confirmed to hold usable "
        "precipitation series. Completeness is unknown.")
    line()


if __name__ == '__main__':
    main()
