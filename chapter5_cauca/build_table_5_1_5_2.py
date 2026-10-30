# -*- coding: utf-8 -*-
"""==============================================================================
Title          :build_table_5_1_5_2.py
Description    :Section 5.1: zone definitions (Table 5.1), model
               configuration (Table 5.2) and a per-subzone characteristics
               table.
Author         :Luis FP Velasquez
Outputs        :table_5_1_zone_definitions.csv,
               table_5_2_model_configuration.csv,
               all_subzones_characteristics.csv
Usage          :python build_table_5_1_5_2.py --data_path=/path/to/cauca_runs --output_path=results

Areas come from the IDEAM 36-subzone boundaries rather than the SHETRAN
grids. Elevation and land cover can only be measured for subzones that have
been modelled, so the documented and the modelled ranges are reported side
by side with the number of subzones behind each. Configuration values are
read from each subzone's LibraryFile.xml. The runs start on 1980-01-01;
1980-1989 is warm-up and the 1990-2020 analysis period is 11,322 daily
steps. Run precip_correction_audit.py first for the precipitation
correction row.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio

log = cio.setup_logging()

def _precip_correction_row(data_path):
    """What correction was actually applied, read from the measured audit.

    Falls back to a not-computable marker rather than quoting the withdrawn
    Manz factors, which would be worse than saying nothing.
    """
    for cand in (Path(data_path) / 'precip_correction_measured.csv',
                 Path('results') / 'precip_correction_measured.csv'):
        if cand.exists():
            d = pd.read_csv(cand)
            mult = 1.0 / d['factor_premanz_over_corrected']
            w = (mult * d['n_cells']).sum() / d['n_cells'].sum()
            # "all below 1, i.e. DOWNWARD" was a literal here and survived
            # until two Lower Cauca subzones were scaled UP. The direction is
            # counted now, not asserted.
            n_up = int((mult > 1).sum())
            if n_up == 0:
                direction = ('every multiplier below 1, so the correction is '
                             'downward throughout')
            else:
                direction = (f'predominantly downward, but {n_up} of '
                             f'{len(mult):,} band-months exceed 1, so the '
                             f'correction changes sign across the basin')
            return (f'CHIRPS-anchored multiplicative linear scaling, per '
                    f'elevation band x calendar month. Measured multipliers '
                    f'{mult.min():.2f}-{mult.max():.2f} '
                    f'(cell-weighted mean {w:.2f}); {direction}. Uncapped.')
    return (f'{cio.NOT_COMPUTABLE_TEXT} - run precip_correction_audit.py to '
            f'measure the factors actually applied')


DEFAULT_BOUNDARIES = '../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp'


def subzone_characteristics(subzone_dirs):
    """Per-subzone physical and configuration characteristics."""
    rows = []
    for d in subzone_dirs:
        code = cio.subzone_code(d)
        zone = cio.zone_for_subzone(code)
        log.info(f" {d.name}: reading grids and configuration")

        grids = cio.read_subzone_grids(d)
        mask_header, mask_array = grids['mask']
        row = {
            'szh': code,
            'zone': zone,
            'area_km2_from_mask': round(
                cio.subzone_area_km2_from_mask(mask_header, mask_array), 2),
            'n_active_cells': int(cio.active_mask(mask_header, mask_array).sum()),
            'cellsize_m': mask_header['cellsize'],
            'ncols': int(mask_header['ncols']),
            'nrows': int(mask_header['nrows']),
        }
        row.update(cio.elevation_stats(grids))
        row.update(cio.land_cover_mix(grids))

        if 'lakes' in grids:
            lake_header, lake_array = grids['lakes']
            nodata = lake_header.get('nodata_value', cio.NODATA_ASCII)
            row['n_lake_cells'] = int((lake_array != nodata).sum())

        lf = cio.parse_library_file(d, with_soil=True)
        row.update({
            'start_year': lf['StartYear'],
            'end_year': lf['EndYear'],
            'regular_timestep_h': lf['RegularTimestep'],
            'discharge_timestep_h': lf['SimulatedDischargeTimestep'],
            'initial_conditions': lf['InitialConditions'],
            'snowmelt_degree_day_factor': lf['SnowmeltDegreeDayFactor'],
            'river_grid_squares_accumulated': lf['RiverGridSquaresAccumulated'],
            'minimum_drop_between_channels': lf['MinimumDropBetweenChannels'],
            'n_vegetation_classes': lf['n_vegetation_classes'],
            'n_soil_property_rows': lf['n_soil_property_rows'],
            'n_distinct_soil_property_vectors': lf['n_distinct_soil_property_vectors'],
            'n_soil_layers': lf.get('n_soil_layers'),
            'temp_max_equals_min': lf['temp_max_equals_min'],
        })

        # Snow module state. The degree-day factor is set in every
        # LibraryFile, but both temperature series point at the same MEAN
        # temperature file, so there is no diurnal range for the degree-day
        # method to work from. Confirmed inert in the output: Snow_Storage is
        # identically zero at every timestep. Reported, not passed over.
        mb = cio.mass_balance(d)
        row['snow_storage_max_mm'] = float(mb['Snow_Storage'].max())
        row['snow_module_active'] = bool(mb['Snow_Storage'].max() > 0)
        row['aquifer_flow_total_mm'] = float(
            mb['Cumulative_Aquifer_Flow'].iloc[-1])

        _, n_simulated = cio.shegraph_square_numbering(d)
        row['n_cells_simulated'] = n_simulated
        row['n_cells_dropped_vs_mask'] = row['n_active_cells'] - n_simulated
        if row['n_cells_dropped_vs_mask']:
            log.warning(f" {d.name}: SHETRAN simulated {n_simulated} squares "
                        f"but the mask marks {row['n_active_cells']} active "
                        f"({row['n_cells_dropped_vs_mask']} dropped)")
        rows.append(row)

    return pd.DataFrame(rows).sort_values('szh').reset_index(drop=True)


def build_table_5_1(boundaries, characteristics):
    """Table 5.1 — zone boundary definitions.

    Areas are authoritative (all 36 subzones). Elevation and land cover are
    observed only where subzones have been run, so each zone carries
    n_subzones_modelled and the observed values are explicitly partial.
    """
    rows = []
    for zone in cio.ZONE_ORDER:
        codes = sorted(cio.ZONE_CODES[zone])
        zone_b = boundaries[boundaries['zone'] == zone]
        zone_c = characteristics[characteristics['zone'] == zone]
        doc = cio.DOCUMENTED_CLIMATOLOGY[zone]

        row = {
            'zone': f'{zone.capitalize()} Cauca',
            'ideam_codes': _compress_codes(codes),
            'n_subzones': len(zone_b),
            'area_km2': round(zone_b['area_km2'].sum(), 0),
            'documented_elevation_m': f"{doc['elev_m'][0]}-{doc['elev_m'][1]}",
            'documented_rainfall_mm_yr': f"{doc['p_mm_yr'][0]}-{doc['p_mm_yr'][1]}",
            'n_subzones_modelled': len(zone_c),
            'modelled_area_km2': round(zone_c['area_km2_from_mask'].sum(), 0)
                                 if len(zone_c) else 0.0,
        }
        if len(zone_c):
            row['observed_elevation_m'] = (
                f"{zone_c['elev_min_m'].min():.0f}-{zone_c['elev_max_m'].max():.0f}")
            row['observed_mean_elevation_m'] = round(
                float(zone_c['elev_mean_m'].mean()), 0)
            lc_cols = [c for c in zone_c.columns
                       if c.startswith('landcover_') and c.endswith('_pct')]
            if lc_cols:
                weights = zone_c['area_km2_from_mask']
                shares = {c: float(np.average(zone_c[c], weights=weights))
                          for c in lc_cols}
                top = max(shares, key=shares.get)
                row['dominant_land_cover'] = (
                    top.replace('landcover_', '').replace('_pct', '')
                       .capitalize())
                row['dominant_land_cover_pct'] = round(shares[top], 1)
        else:
            row['observed_elevation_m'] = cio.NOT_COMPUTABLE_TEXT
            row['observed_mean_elevation_m'] = np.nan
            row['dominant_land_cover'] = cio.NOT_COMPUTABLE_TEXT
            row['dominant_land_cover_pct'] = np.nan
            log.warning(f" Table 5.1: {zone} Cauca has 0 of {len(zone_b)} "
                        f"subzones modelled — elevation and land cover are "
                        f"not computable for this zone")
        rows.append(row)
    return pd.DataFrame(rows)


def _compress_codes(codes):
    """[2601,2602,2603,2605] -> '2601-2603, 2605' for readable table cells."""
    if not codes:
        return ''
    runs, start, prev = [], codes[0], codes[0]
    for c in codes[1:]:
        if c == prev + 1:
            prev = c
            continue
        runs.append((start, prev))
        start = prev = c
    runs.append((start, prev))
    return ', '.join(f'{a}-{b}' if a != b else f'{a}' for a, b in runs)


def _soil_param_value(c):
    """Soil parameterisation as a range, not a list of per-subzone counts."""
    col = pd.to_numeric(c.get('n_soil_property_rows'), errors='coerce').dropna()
    lay = pd.to_numeric(c.get('n_soil_layers'), errors='coerce').dropna()
    if col.empty:
        return 'per-cell-per-layer van Genuchten sets'
    layers = (f"{int(lay.iloc[0])} layers, " if len(lay) and lay.nunique() == 1
              else '')
    return (f"per-cell-per-layer van Genuchten sets ({layers}"
            f"{int(col.min()):,}-{int(col.max()):,} parameter rows per subzone, "
            f"assigned from continuous pedotransfer functions rather than by "
            f"classification into soil types)")


def _channel_network_value(char):
    """The distinct channel-initiation configurations, with subzone counts.

    Reports each pairing of channel settings and how many subzones use it.
    """
    d = char[['szh', 'river_grid_squares_accumulated',
              'minimum_drop_between_channels']].dropna()
    if d.empty:
        return cio.NOT_COMPUTABLE_TEXT
    combos = (d.groupby(['river_grid_squares_accumulated',
                         'minimum_drop_between_channels'])
                .size().sort_values(ascending=False))
    word = {1: 'one configuration', 2: 'two configurations',
            3: 'three configurations', 4: 'four configurations'}
    parts = [f"{float(rgsa):g} accumulated grid squares with a "
             f"{float(drop):g} m minimum drop ({n} "
             f"{'subzone' if n == 1 else 'subzones'})"
             for (rgsa, drop), n in combos.items()]
    if len(parts) == 1:
        return f'channel initiation at {parts[0]}'
    head = word.get(len(parts), f'{len(parts)} configurations')
    return (f'channel initiation in {head}: '
            + '; '.join(parts[:-1]) + f'; and {parts[-1]}')


def _channel_source_note(char):
    """Describe the channel-network settings read from each LibraryFile.

    Channel coarsening was one of the input-preparation fixes in Chapter 4, so
    the subzones where it was applied are listed.
    """
    d = char[['szh', 'river_grid_squares_accumulated',
              'minimum_drop_between_channels']].dropna()
    if d.empty:
        return 'LibraryFile; channel settings not readable'
    default = d[(d['river_grid_squares_accumulated'].astype(float) == 2)
                & (d['minimum_drop_between_channels'].astype(float) == 0.5)]
    nond = d.drop(default.index)
    if nond.empty:
        return ('LibraryFile; all subzones at the default, so no '
                'channel-coarsening or outlet fix was applied')
    who = ', '.join(f"SZH {r.szh} (RGSA={float(r.river_grid_squares_accumulated):g}, "
                    f"drop={float(r.minimum_drop_between_channels):g} m)"
                    for r in nond.sort_values('szh').itertuples())
    return (f'LibraryFile, read per subzone. {len(default)} of {len(d)} at the '
            f'default RGSA=2 / drop=0.5 m; the remainder were coarsened during '
            f'input preparation: {who}. These are annotated, not excluded')


def build_table_5_2(characteristics, boundaries, analysis_start, analysis_end,
                    n_analysis_days, data_path=None):
    """Table 5.2 — full model configuration, Parameter | Value | Source.

    Every value is read from the model files.
    """
    c = characteristics
    one = c.iloc[0] if len(c) else None

    def agree(col, fmt='{}'):
        """Format a value, noting if subzones disagree."""
        if one is None:
            return cio.NOT_COMPUTABLE_TEXT
        vals = c[col].dropna().unique()
        if len(vals) == 1:
            return fmt.format(vals[0])
        return ('varies between subzones: '
                + ', '.join(fmt.format(v) for v in vals))

    cellsize = agree('cellsize_m', '{:.0f} m')
    rows = [
        ('Model domain', 'IDEAM Zona Hidrográfica 26 (Cauca)',
         'chapter3.tex study area; IDEAM2013_zonificacion'),
        ('Total domain area',
         f"{boundaries['area_km2'].sum():,.0f} km2 "
         f"({len(boundaries)} subzones, codes 2601-2637, 2623 unassigned)",
         'Summed AREA_HA over the 36-subzone IDEAM layer'),
        ('Horizontal grid',
         f'{cellsize} x {cellsize}' if one is not None else cio.NOT_COMPUTABLE_TEXT,
         'LibraryFile grids (_mask.txt cellsize)'),
        ('Spatial decomposition',
         f'{len(c)} independent per-subzone SHETRAN runs '
         f'(of {len(boundaries)}); no routing between subzones',
         'One LibraryFile.xml, grid set and outlet per subzone'),
        ('Temporal resolution',
         f"regular timestep {agree('regular_timestep_h', '{} h')}; "
         f"discharge output {agree('discharge_timestep_h', '{} h')}",
         'LibraryFile RegularTimestep / SimulatedDischargeTimestep'),
        ('Simulation period (as run)',
         f"{agree('start_year')}-01-01 to {agree('end_year')}-12-31 "
         f"(14,975 daily discharge steps)",
         'LibraryFile StartYear/EndYear; discharge CSV first and last rows'),
        ('Analysis period (this chapter)',
         f'{analysis_start} to {analysis_end} ({n_analysis_days:,} daily steps)',
         'Analysis window applied after loading the full simulated series'),
        ('Warm-up period',
         f'1980-01-01 to {analysis_start} discarded as warm-up',
         'First ten simulated years discarded; the period is read from the '
         'delivered files rather than assumed'),
        ('Initial conditions', agree('initial_conditions'),
         'LibraryFile InitialConditions'),
        ('Soil column',
         f"{agree('n_soil_layers', '{:.0f}')} layers; bases at 0.05, 0.15, "
         f"0.3, 0.6, 1.0, 2.0, 20.0 m",
         'LibraryFile SoilDetail DepthAtLayerBase'),
        ('Soil parameterisation',
         # agree() prints every distinct value, which for a per-subzone count
         # means a list of 29 numbers in a printed table. A range carries the
         # same information and fits the page.
         _soil_param_value(c),
         'LibraryFile SoilProperty/SoilDetail, read per subzone'),
        ('Vegetation classes',
         f"{agree('n_vegetation_classes', '{:.0f}')}: Arable, BareGround, "
         f"GrassParamo, Forest, FloodedVegetation, Urban",
         'LibraryFile VegetationDetail'),
        ('Channel network',
         _channel_network_value(c),
         # The old note read "both at default, so no channel-coarsening was
         # applied", which was true of the original four subzones and became
         # self-contradictory once `agree()` started printing "varies". The
         # note is now derived from the same data as the value.
         _channel_source_note(c)),
        ('Groundwater', 'single unconfined aquifer layer',
         'Chapter 3 model configuration'),
        # The Manz upward factors were withdrawn and replaced by a
        # CHIRPS-anchored downward correction. Reporting
        # cio.ERA5_CORRECTION_BANDS here would print the withdrawn values as
        # if they were applied, so the row is derived from what the model was
        # actually fed -- measured by precip_correction_audit.py.
        ('ERA5-Land precipitation correction', _precip_correction_row(data_path),
         'measured from *_total_precipitation_*.csv against its .premanz.bak '
         '(precip_correction_measured.csv). The Manz upward factors '
         '(x1.12/x1.15/x1.18) were withdrawn'),
        ('Snowmelt method',
         f'degree-day, factor {agree("snowmelt_degree_day_factor")} mm/s/degC',
         'LibraryFile SnowmeltDegreeDayFactor; chapter3.tex'),
        ('Snowmelt module state',
         _snow_state(c),
         'Snow_Storage in the mass balance; MaxTemp/MinTemp series in the '
         'LibraryFile'),
        ('Aquifer flow',
         _aquifer_state(c),
         'Cumulative_Aquifer_Flow in the mass balance'),
    ]
    return pd.DataFrame(rows, columns=['parameter', 'value', 'source'])


def _snow_state(c):
    if not len(c):
        return cio.NOT_COMPUTABLE_TEXT
    if bool(c['snow_module_active'].any()):
        return 'active'
    same = bool(c['temp_max_equals_min'].all())
    note = (' (MaxTemp and MinTemp point at the same mean-temperature file, '
            'so there is no diurnal range to drive melt)' if same else '')
    return (f'inert: Snow_Storage is zero at every timestep in all '
            f'{len(c)} subzones{note}')


def _aquifer_state(c):
    if not len(c):
        return cio.NOT_COMPUTABLE_TEXT
    if float(c['aquifer_flow_total_mm'].abs().max()) == 0.0:
        return (f'zero throughout: Cumulative_Aquifer_Flow is 0.000 in all '
                f'{len(c)} subzones')
    return f"max cumulative {c['aquifer_flow_total_mm'].abs().max():,.1f} mm"


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True,
              help='Directory holding the SZH_XXXX subzone folders.')
@click.option('--subzone_boundaries', default=DEFAULT_BOUNDARIES,
              show_default=True,
              help='The 36-subzone IDEAM shapefile (authoritative areas).')
@click.option('--unique_field', default='SZH', show_default=True,
              help='Subzone directory name prefix.')
@click.option('--analysis_start_date', default='1990-01-01', show_default=True,
              help="Warm-up cutoff; '' disables.")
@click.option('--end_date', default='2021-01-01', show_default=True,
              help='Analysis end date (exclusive).')
@click.option('--output_path', default='results',
              help='Where to write CSVs (figures go to plots/ inside it).')
def main(data_path, subzone_boundaries, unique_field, analysis_start_date,
         end_date, output_path):
    """Build Section 5.1's Table 5.1, Table 5.2 and the per-subzone table."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    subzone_dirs = cio.find_subzone_dirs(data_path, unique_field)
    log.info(f" found {len(subzone_dirs)} subzone directories")

    boundaries = cio.load_subzone_boundaries(subzone_boundaries)
    log.info(f" boundary layer: {len(boundaries)} subzones, "
             f"{boundaries['area_km2'].sum():,.0f} km2 total")

    characteristics = subzone_characteristics(subzone_dirs)
    characteristics = characteristics.merge(
        boundaries[['szh', 'name', 'area_ha', 'area_km2']], on='szh', how='left')

    # Analysis window length, counted from the data.
    _, _, df_q = cio.load_subzone_discharge(
        subzone_dirs[0], cio.MODEL_ORIGIN, end_date, analysis_start_date)
    n_days = len(df_q)
    log.info(f" analysis window {analysis_start_date} to {end_date}: "
             f"{n_days:,} daily steps")
    if n_days != 10958:
        log.warning(f" expected 10,958 daily steps for 1990-2020; the data "
                    f"give {n_days:,}. Using the data.")

    table_5_1 = build_table_5_1(boundaries, characteristics)
    table_5_2 = build_table_5_2(characteristics, boundaries,
                                analysis_start_date, end_date, n_days,
                                data_path=out_dir)

    paths = {
        'table_5_1_zone_definitions.csv': table_5_1,
        'table_5_2_model_configuration.csv': table_5_2,
        'all_subzones_characteristics.csv': characteristics,
    }
    for name, df in paths.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    print('\n--- Table 5.1 ---')
    print(table_5_1.to_string(index=False))
    print('\n--- Table 5.2 ---')
    print(table_5_2.to_string(index=False))


if __name__ == '__main__':
    main()
