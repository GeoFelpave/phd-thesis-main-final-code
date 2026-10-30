# -*- coding: utf-8 -*-
"""==============================================================================
Title          :catchment_characteristics.py
Description    :Reads the outputs of the UK catchment selection notebook
               (../catchment_selection) and writes them in the column
               format build_table_4_3.py expects. Characteristics come
               from the selection data, not from the SHETRAN input grids.
Author         :Luis FP Velasquez
Outputs        :all_catchments_characteristics.csv  Table 4.1 values (area,
                   MAP, BFIHOST, slope, ESA WorldCover land cover) and the
                   analogue group for the 20 catchments
               all_catchments_signatures.csv  observed hydrological
                   signatures (discharge-derived BFI, runoff coefficient,
                   seasonality, FDC shape, months of peak and lowest flow)
               figure_4_1_spider_plot.png  not used in the thesis; Figure
                   4.1 is drawn by the selection notebook
Usage          :python catchment_characteristics.py
                --selection_data_path='../catchment_selection/data'
                --output_path='/path/to/catchments/folder'

Two different BFI values appear: BFIHOST, the FEH catchment descriptor
reported in Table 4.1, and BFI calculated from the gauged record with the
Lyne-Hollick filter. Land cover is the ESA WorldCover classification of
each catchment, not SHETRAN's own land-cover input grid.
=============================================================================="""
import logging
import click
from pathlib import Path
import numpy as np
import pandas as pd

from bokeh.io import export_png
from bokeh.plotting import figure

from shetran_performance_analysis_new import setup_logging
from plot_style import GROUP_COLOURS, style_figure, EXPORT_SCALE_FACTOR

log = setup_logging()

SOURCE_FILES = {
    'table_4_1':  'Table_4_1_UK_Catchment_Characteristics.csv',
    'final':      'FINAL_UK_Catchments.csv',
    'landcover':  'uk_landcover.csv',
    'fdc_shape':  'uk_fdc_shape.csv',
    'monthly':    'uk_monthly_climatology.csv',
}

# Table 4.1's land-cover columns, renamed to the `landcover_*_pct` convention.
LANDCOVER_COLUMN_MAP = {
    'Arable (%)':        'landcover_arable_pct',
    'Bare Ground (%)':   'landcover_bare_ground_pct',
    'Grass (%)':         'landcover_grass_pct',
    'Forest (%)':        'landcover_forest_pct',
    'Flooded Veg. (%)':  'landcover_flooded_veg_pct',
    'Urban (%)':         'landcover_urban_pct',
}

# SHETRAN input-preparation fixes applied to 7 of the 20 catchments before
# their runs could be prepared (Chapter 3, Table tab:uk_input_fixes). They
# are a confound for the performance vs characteristics analysis in Section
# 4.2, not a calibration. Six of the seven are Middle Cauca analogues;
# Severn at Montford (54005) is the one Middle Cauca catchment without
# fixes. Keep in step with the Chapter 3 table.
INPUT_PREP_FIXES = {
    '15006': ['soil_type', 'channel_network'],              # Tay at Ballathie
    '55023': ['soil_type', 'channel_network'],              # Wye at Redbrook
    '76007': ['soil_type', 'channel_network'],              # Eden at Sheepmount
    '8006':  ['soil_type', 'channel_network'],              # Spey at Boat o Brig
    '21009': ['soil_type', 'channel_network', 'mask'],      # Tweed at Norham
    '21021': ['channel_network', 'mask'],                   # Tweed at Sprouston
    '18011': ['outlet'],                                    # Forth at Craigforth (Upper — unrelated case)
}

# Spider plot axes (Area, MAP, BFI, Slope, Woodland %, Arable %); 'Woodland'
# is the 'Forest' WorldCover class.
SPIDER_AXES = {
    'area_km2':               'Area',
    'map_mm':                 'MAP',
    'bfihost':                'BFI',
    'slope_pct':               'Slope',
    'landcover_forest_pct':   'Woodland %',
    'landcover_arable_pct':   'Arable %',
}


#############################################################
# FUNCTIONS
#############################################################
def load_source_tables(selection_data_path):
    """Load the 5 notebook-output CSVs SOURCE_FILES names, keyed by id.

    Raises if any are missing — unlike build_table_4_3.py's optional-source
    pattern, these are all confirmed to exist (Section 4.1 is fully
    resolved) and Table 4.1/Figure 4.1 cannot be built from a subset.
    """
    _dir = Path(selection_data_path)
    tables = {}
    for key, filename in SOURCE_FILES.items():
        path = _dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{filename} not found under {selection_data_path}; run the "
                f"catchment selection notebook first or check "
                f"--selection_data_path.")
        df = pd.read_csv(path)
        tables[key] = df
        log.info(f" Loaded {filename} ({len(df)} rows)")
    return tables


def build_characteristics_table(tables):
    """Table 4.1, with column names standardised.

    BFI here is `bfihost`, the static FEH catchment descriptor reported in
    Table 4.1 (0.42-0.61 across the 20 catchments). It is a different
    quantity from `bfi_calculated` in build_signatures_table() (BFI from the
    gauged record with the Lyne-Hollick filter, 0.61-0.80).
    """
    t41 = tables['table_4_1'].rename(columns={
        'NRFA ID': 'catchment_id',
        'Cauca Zone Analogue': 'analogue_group',
        'Catchment Name': 'catchment_name',
        'River': 'river',
        'Area (km2)': 'area_km2',
        'MAP (mm)': 'map_mm',
        'BFI': 'bfihost',
        'Dominant Land Cover': 'dominant_landcover',
        **LANDCOVER_COLUMN_MAP,
    })
    # Table 4.1's own 'Slope (%)' column, kept under its own name to avoid
    # colliding with FINAL_UK_Catchments' independently-sourced slope_pct
    # (dpsbar-derived, and should match Table 4.1's — merge validates this).
    t41 = t41.rename(columns={'Slope (%)': 'slope_pct'})
    t41['catchment_id'] = t41['catchment_id'].astype(str)

    water = tables['landcover'][['id', 'water_area_pct_of_catchment']].rename(
        columns={'id': 'catchment_id', 'water_area_pct_of_catchment': 'landcover_water_pct'})
    water['catchment_id'] = water['catchment_id'].astype(str)

    dpsbar = tables['final'][['id', 'dpsbar']].rename(columns={'id': 'catchment_id'})
    dpsbar['catchment_id'] = dpsbar['catchment_id'].astype(str)

    df = t41.merge(water, on='catchment_id', how='left') \
            .merge(dpsbar, on='catchment_id', how='left')

    mismatch = (df['slope_pct'] - df['dpsbar'] / 10.0).abs() > 1.0
    if mismatch.any():
        log.warning(f" Table 4.1's slope_pct disagrees with FINAL_UK_Catchments' "
                    f"dpsbar/10 by >1 point for {df.loc[mismatch, 'catchment_id'].tolist()} "
                    f"— both are supposed to be the same FEH DPSBAR descriptor, check sources.")

    # Flag catchments with input-preparation fixes; they are kept, not dropped.
    df['input_prep_fixes'] = df['catchment_id'].map(
        lambda cid: ','.join(INPUT_PREP_FIXES.get(cid, [])))
    df['input_prep_clean'] = df['catchment_id'].apply(lambda cid: cid not in INPUT_PREP_FIXES)

    ordered = ['catchment_id', 'catchment_name', 'river', 'analogue_group',
               'area_km2', 'map_mm', 'bfihost', 'slope_pct', 'dpsbar'] + \
        list(LANDCOVER_COLUMN_MAP.values()) + ['landcover_water_pct', 'dominant_landcover',
        'input_prep_fixes', 'input_prep_clean']
    return df[ordered]


def build_signatures_table(tables):
    """Observed hydrological signatures for Section 4.1: discharge-derived
    BFI, runoff coefficient, seasonality, FDC shape, and seasonal
    peak/trough month, all from the observed NRFA record used in catchment
    selection.
    """
    final = tables['final'].rename(columns={'id': 'catchment_id'})
    final['catchment_id'] = final['catchment_id'].astype(str)
    signature_cols = ['catchment_id', 'bfi_calculated', 'q_mean', 'q_cv',
                       'runoff_coef', 'seasonality', 'q_specific', 'flashiness']
    final = final[signature_cols]

    fdc = tables['fdc_shape'].rename(columns={'id': 'catchment_id'})
    fdc['catchment_id'] = fdc['catchment_id'].astype(str)

    monthly = tables['monthly'].rename(columns={'id': 'catchment_id'})
    monthly['catchment_id'] = monthly['catchment_id'].astype(str)
    monthly = monthly[['catchment_id', 'peak_month', 'trough_month',
                        'peak_month_num', 'trough_month_num']]

    return final.merge(fdc, on='catchment_id', how='left') \
                .merge(monthly, on='catchment_id', how='left')


def spider_plot(df_chars, output_path):
    """Six-axis spider plot (Area, MAP, BFI, Slope, Woodland %, Arable %),
    one line per catchment, coloured by Cauca-analogue group. Not used in
    the thesis; Figure 4.1 is drawn by the selection notebook.
    """
    value_columns = list(SPIDER_AXES.keys())
    normed = df_chars[value_columns].copy()
    for col in value_columns:
        col_min, col_max = normed[col].min(), normed[col].max()
        span = col_max - col_min
        normed[col] = (normed[col] - col_min) / span if span > 0 else 0.5

    n_axes = len(value_columns)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False)
    angles = np.append(angles, angles[0])

    p = figure(width=750, height=750, title='Catchment Characteristics — Spider Plot',
               toolbar_location=None, match_aspect=True)
    style_figure(p)
    p.axis.visible = False
    p.grid.visible = False

    for radius in [0.25, 0.5, 0.75, 1.0]:
        p.line(radius * np.cos(angles), radius * np.sin(angles),
               line_color='#cccccc', line_width=1)

    for i, col in enumerate(value_columns):
        x, y = 1.12 * np.cos(angles[i]), 1.12 * np.sin(angles[i])
        p.text([x], [y], text=[SPIDER_AXES[col]], text_font_size='9pt',
               text_align='center', text_baseline='middle')

    legend_items = []
    for group in ['upper', 'middle', 'lower']:
        group_df = df_chars[df_chars['analogue_group'] == group]
        colour = GROUP_COLOURS.get(group, '#999999')
        renderer = None
        for _, row in group_df.iterrows():
            r = normed.loc[row.name, value_columns].values.astype(float)
            r = np.append(r, r[0])
            x = r * np.cos(angles)
            y = r * np.sin(angles)
            renderer = p.line(x, y, line_color=colour, line_width=1.5, line_alpha=0.6)
        if renderer is not None:
            legend_items.append((f'{group.capitalize()} Cauca analogue', [renderer]))

    from bokeh.models import Legend, LegendItem
    legend = Legend(items=[LegendItem(label=lbl, renderers=r) for lbl, r in legend_items],
                     location='top_right')
    legend.label_text_font_size = '10pt'
    legend.background_fill_alpha = 0.7
    p.add_layout(legend)

    out_file = str(Path(output_path) / 'figure_4_1_spider_plot.png')
    export_png(p, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("catchment characteristics")
@click.option("--selection_data_path", default=None,
              help="Path to the UK Catchment Selection notebook's 'data' "
                   "folder, containing Table_4_1_UK_Catchment_Characteristics"
                   ".csv, FINAL_UK_Catchments.csv, uk_landcover.csv, "
                   "uk_fdc_shape.csv, uk_monthly_climatology.csv")
@click.option("--output_path", default=None,
              help="Path to write all_catchments_characteristics.csv, "
                   "all_catchments_signatures.csv, and plots/figure_4_1_"
                   "spider_plot.png — should match --ctchmnt_path used by "
                   "the other scripts so build_table_4_3.py's join finds it")
def catchment_characteristics(selection_data_path, output_path):

    log.info("\n --- \n Catchment Characteristics (Table 4.1 / Figure 4.1)\n --- \n")

    tables = load_source_tables(selection_data_path)

    df_chars = build_characteristics_table(tables)
    df_signatures = build_signatures_table(tables)

    _out = Path(output_path)
    _out.mkdir(parents=True, exist_ok=True)

    out_csv = _out / 'all_catchments_characteristics.csv'
    df_chars.round(3).to_csv(out_csv, index=False)
    log.info(f"\n Catchment characteristics table (Table 4.1) saved: {out_csv}")
    log.info(f"\n{df_chars.to_string(index=False)}\n")

    out_sig_csv = _out / 'all_catchments_signatures.csv'
    df_signatures.round(4).to_csv(out_sig_csv, index=False)
    log.info(f"\n Hydrological signatures table saved: {out_sig_csv}")
    log.info(f"\n{df_signatures.to_string(index=False)}\n")

    plots_dir = _out / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    spider_plot(df_chars, plots_dir)

    log.info(f"\n --- \n Completed: {len(df_chars)}/20 catchments\n --- \n")


if __name__ == "__main__":
    catchment_characteristics()
