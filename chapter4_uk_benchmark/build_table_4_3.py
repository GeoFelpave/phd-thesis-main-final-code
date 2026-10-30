# -*- coding: utf-8 -*-
"""==============================================================================
Title          :build_table_4_3.py
Description    :Merges the per-catchment outputs of the other Chapter 4
               scripts into one table and summarises them by Cauca-analogue
               group (Tables 4.2 and 4.3). Also draws the box plots by
               group, the NSE histogram and the performance vs catchment
               characteristics panels, and writes the zone PBIAS spread
               used in Chapter 5 and the NSE threshold check of Section 4.6.
Author         :Luis FP Velasquez
Outputs        :table_4_3_per_catchment.csv, table_4_2_group_summary.csv,
               characteristics_correlation_stats.csv,
               zone_pbias_uncertainty_bounds.csv,
               nse_threshold_sensitivity.csv,
               plots/figure_4_2_group_boxplots.png,
               plots/figure_4_2b_nse_histogram.png,
               plots/figure_4_3_characteristics_correlation.png
Usage          :python build_table_4_3.py --ctchmnt_path='/path/to/catchments/folder'

Run after the other scripts. Reads from ctchmnt_path:
    all_catchments_performance_stats.csv   (shetran_performance_analysis_new.py)
    all_catchments_bfi.csv                 (calculate_bfi.py)
    all_catchments_fdc_regime_errors.csv   (calculate_fdc.py)
    all_catchments_seasonal_timing.csv     (calculate_seasonal.py)
    all_catchments_iua_ranking.csv         (calculate_iua.py)
    all_catchments_characteristics.csv     (catchment_characteristics.py,
                                            needed for the group splits)
A missing file is logged and its columns are left out of the merged table.
=============================================================================="""
import logging
import click
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats as sp_stats

from bokeh.io import export_png
from bokeh.plotting import figure
from bokeh.layouts import row as bokeh_row, gridplot
from bokeh.models import Whisker, ColumnDataSource, FactorRange, Label

from shetran_performance_analysis_new import setup_logging
from plot_style import (GROUP_COLOURS, COLOUR_SIMULATED, COLOUR_FILL,
                        style_figure, EXPORT_SCALE_FACTOR, COLOUR_TEXT,
                        COLOUR_THIRD)

log = setup_logging()

GROUP_ORDER = ['upper', 'middle', 'lower']

# Zone PBIAS spread (Section 3.7) excludes Tay at Kenmore (15016): its PBIAS
# has an independent, published, non-model explanation (inter-basin transfer
# through the Breadalbane hydro scheme; Salwey 2023). 15016 is kept in every
# other table and figure; the exclusion applies to this calculation only.
PBIAS_UNCERTAINTY_EXCLUDED_CATCHMENTS = ['15016']

SOURCE_FILES = {
    'performance': 'all_catchments_performance_stats.csv',
    'bfi':         'all_catchments_bfi.csv',
    'fdc':         'all_catchments_fdc_regime_errors.csv',
    'seasonal':    'all_catchments_seasonal_timing.csv',
    'iua':         'all_catchments_iua_ranking.csv',
    'characteristics': 'all_catchments_characteristics.csv',
}


#############################################################
# FUNCTIONS
#############################################################
def load_source_tables(ctchmnt_path):
    """Load whichever of SOURCE_FILES exist at ctchmnt_path.

    Returns:
        dict: {key: DataFrame} for files found; missing files are logged
        and simply absent from the dict.
    """
    tables = {}
    for key, filename in SOURCE_FILES.items():
        path = Path(ctchmnt_path) / filename
        if path.exists():
            df = pd.read_csv(path, dtype={'catchment_id': str})
            tables[key] = df
            log.info(f" Loaded {filename} ({len(df)} rows)")
        else:
            log.warning(f" Missing {filename} — run the corresponding script "
                        f"first if this table is needed. Skipping.")
    return tables


def merge_per_catchment_table(tables):
    """Outer-join all available per-catchment tables on catchment_id.

    Outer join (not inner) so a catchment present in some tables but not
    others still appears in the combined table, with NaN for the missing
    metrics — makes gaps visible rather than silently dropping catchments.
    """
    if not tables:
        raise ValueError("No source tables found — nothing to merge.")

    merged = None
    for key, df in tables.items():
        df = df.copy()
        df['catchment_id'] = df['catchment_id'].astype(str)
        if key != 'characteristics':
            # Avoid duplicate n_days / n_months columns across sources.
            df = df.rename(columns={
                c: f'{c}_{key}' for c in df.columns
                if c in ('n_days', 'n_months') and c != 'catchment_id'
            })
        merged = df if merged is None else merged.merge(
            df, on='catchment_id', how='outer', suffixes=('', f'_{key}'))
    return merged


def group_summary(df_merged, metric_columns, group_column='analogue_group'):
    """Table 4.2-style group summary: mean/median/std per group plus an
    'ALL' aggregate row, for the given metric columns.

    If group_column is missing or empty, only the 'ALL' row is produced.

    `n_catchments` counts rows with at least one non-NaN metric value, so it
    gives the number of catchments that actually contribute to each mean.

    `n_catchments_clean` counts how many of those have
    `input_prep_clean == True`, i.e. needed no SHETRAN input-preparation
    fixes (7 of the 20 did, mostly Middle Cauca analogues). A group with one
    clean catchment or fewer is logged as a warning.
    """
    metric_columns = [c for c in metric_columns if c in df_merged.columns]
    rows = []

    has_groups = (group_column in df_merged.columns
                  and df_merged[group_column].notna().any())
    has_data = df_merged[metric_columns].notna().any(axis=1) if metric_columns else \
        pd.Series(False, index=df_merged.index)
    has_clean_col = 'input_prep_clean' in df_merged.columns

    if has_groups:
        for group_name, group_df in df_merged.groupby(group_column):
            n = int(has_data.loc[group_df.index].sum())
            row = {'group': group_name, 'n_catchments': n}
            if has_clean_col:
                clean_mask = has_data.loc[group_df.index] & group_df['input_prep_clean'].fillna(False)
                n_clean = int(clean_mask.sum())
                row['n_catchments_clean'] = n_clean
                if n > 0 and n_clean <= 1:
                    log.warning(f" Group '{group_name}': only {n_clean}/{n} catchments with "
                                f"performance data are free of SHETRAN input-preparation fixes "
                                f"— a within-group characteristics comparison for "
                                f"this group cannot cleanly separate a real zone effect from an "
                                f"input-preparation artifact.")
            for col in metric_columns:
                row[f'{col}_mean']   = group_df[col].mean()
                row[f'{col}_median'] = group_df[col].median()
                row[f'{col}_std']    = group_df[col].std()
            rows.append(row)
    else:
        log.warning(f" '{group_column}' not available or empty — skipping "
                    f"group-level rows, producing only the ALL aggregate.")

    all_row = {'group': 'ALL', 'n_catchments': int(has_data.sum())}
    if has_clean_col:
        all_row['n_catchments_clean'] = int((has_data & df_merged['input_prep_clean'].fillna(False)).sum())
    for col in metric_columns:
        all_row[f'{col}_mean']   = df_merged[col].mean()
        all_row[f'{col}_median'] = df_merged[col].median()
        all_row[f'{col}_std']    = df_merged[col].std()
    rows.append(all_row)

    return pd.DataFrame(rows)


def nse_histogram_plot(nse_values, output_path):
    """NSE histogram across all available catchments (Section 4.2 P3 /
    Figure 4.2's supporting histogram — "a histogram of NSE across all 20
    catchments")."""
    nse_values = nse_values.dropna()
    counts, edges = np.histogram(nse_values, bins=min(10, max(3, len(nse_values))))

    p = figure(width=650, height=450, title='NSE Distribution — All Catchments',
               x_axis_label='NSE', y_axis_label='Number of catchments',
               toolbar_location=None)
    style_figure(p)
    p.quad(top=counts, bottom=0, left=edges[:-1], right=edges[1:],
           fill_color=COLOUR_FILL, line_color='white')
    p.y_range.start = 0

    out_file = str(Path(output_path) / 'figure_4_2b_nse_histogram.png')
    export_png(p, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


def group_boxplot(df_merged, metric_columns, output_path, group_column='analogue_group'):
    """Figure 4.2: box plots of the given metrics (NSE/KGE/PBIAS) by
    Cauca-analogue group, one panel per metric, coloured with the shared
    GROUP_COLOURS palette (plot_style.py).

    Groups are small (6-7 catchments), so the quartiles should be read with
    care; a warning is logged if a group is very small.
    """
    if group_column not in df_merged.columns or not df_merged[group_column].notna().any():
        log.warning(f" '{group_column}' not available — skipping Figure 4.2 box plots.")
        return

    present_metrics = [c for c in metric_columns if c in df_merged.columns]
    has_data = df_merged[present_metrics].notna().any(axis=1) if present_metrics else \
        pd.Series(False, index=df_merged.index)
    n_by_group = df_merged.loc[has_data].groupby(group_column).size()
    groups_present = [g for g in GROUP_ORDER if g in n_by_group.index]
    if not groups_present:
        log.warning(" No group has any catchment with performance data yet — "
                    "skipping Figure 4.2 box plots.")
        return
    min_n = n_by_group.min()
    if min_n < 5:
        log.warning(f" Smallest analogue group has only {min_n} catchment(s) with "
                    f"performance data — Figure 4.2's box-plot quartiles are "
                    f"illustrative only until more of the 20 catchments are available.")

    panels = []
    for metric in metric_columns:
        if metric not in df_merged.columns:
            continue
        p = figure(x_range=FactorRange(*groups_present), width=350, height=400,
                   title=metric, toolbar_location=None)
        style_figure(p)

        q1s, q2s, q3s, uppers, lowers = [], [], [], [], []
        for g in groups_present:
            vals = df_merged.loc[df_merged[group_column] == g, metric].dropna()
            q1, q2, q3 = vals.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            upper = min(vals.max(), q3 + 1.5 * iqr)
            lower = max(vals.min(), q1 - 1.5 * iqr)
            q1s.append(q1); q2s.append(q2); q3s.append(q3)
            uppers.append(upper); lowers.append(lower)

        source = ColumnDataSource(dict(
            group=groups_present, q1=q1s, q2=q2s, q3=q3s,
            upper=uppers, lower=lowers,
            colour=[GROUP_COLOURS.get(g, '#999999') for g in groups_present],
        ))

        whisker = Whisker(base='group', upper='upper', lower='lower', source=source)
        p.add_layout(whisker)
        p.vbar('group', 0.6, 'q2', 'q3', source=source, fill_color='colour', line_color='black')
        p.vbar('group', 0.6, 'q1', 'q2', source=source, fill_color='colour', line_color='black')
        p.xgrid.grid_line_color = None
        panels.append(p)

    layout = bokeh_row(*panels)
    out_file = str(Path(output_path) / 'figure_4_2_group_boxplots.png')
    export_png(layout, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


# Printed labels for Figure 4.3's axes. Raw dataframe column names are
# unreadable in a thesis figure and carry no units.
AXIS_LABELS = {
    'area_km2':             'Catchment area (km\u00b2)',
    'slope_pct':            'Mean drainage path slope (%)',
    'bfihost':              'BFIHOST (\u2013)',
    'map_mm':               'Mean annual precipitation (mm)',
    'landcover_arable_pct': 'Arable land cover (%)',
    'nse':                  'NSE (\u2013)',
    'abs_error':            'BFI absolute error (\u2013)',
    'kge_2012':             'KGE (\u2013)',
    'pbias':                'PBIAS (%)',
}


def characteristics_correlation(df_merged, metric_columns, characteristic_columns,
                                output_path, ncols=2):
    """Figure 4.3: performance against catchment characteristics, as a grid of
    small multiples with Pearson r and p annotated on every panel.

    Laid out `ncols` wide (default 2) so each panel stays readable on a
    printed page.

    Significance is shown by an asterisk in the annotation and a heavier
    marker outline, not by colour alone.

    Do not pass both 'abs_error' as a metric and 'bfi_overestimate' as a
    characteristic: simulated BFI exceeds observed in every catchment, so
    |sim - obs| and (sim - obs) are the same variable and the panel would
    show r = 1 by construction.
    """
    stats_rows, panels = [], []
    for metric in metric_columns:
        if metric not in df_merged.columns:
            continue
        for char in characteristic_columns:
            if char not in df_merged.columns:
                continue
            paired = df_merged[[metric, char]].dropna()
            if len(paired) < 3:
                log.warning(f" Only {len(paired)} catchments have both "
                            f"'{metric}' and '{char}' \u2014 skipping correlation.")
                continue
            r, p_value = sp_stats.pearsonr(paired[char], paired[metric])
            if abs(r) > 0.999:
                log.warning(f" {metric} vs {char}: r={r:.4f} \u2014 these are "
                            f"almost certainly the same variable; panel omitted.")
                continue
            stats_rows.append({'metric': metric, 'characteristic': char,
                               'pearson_r': r, 'p_value': p_value, 'n': len(paired)})
            sig = p_value < 0.05
            log.info(f" {metric} vs {char}: Pearson r={r:.3f}, p={p_value:.4g}, "
                     f"n={len(paired)}{' *' if sig else ''}")

            fig = figure(width=430, height=300,
                         x_axis_label=AXIS_LABELS.get(char, char),
                         y_axis_label=AXIS_LABELS.get(metric, metric),
                         toolbar_location=None)
            style_figure(fig)
            fig.scatter(paired[char], paired[metric], size=9,
                        fill_color=COLOUR_SIMULATED, fill_alpha=0.85,
                        line_color=COLOUR_THIRD, line_width=2 if sig else 0.8)

            # Least-squares line, drawn only for significant relationships.
            if sig:
                slope, intercept = np.polyfit(paired[char], paired[metric], 1)
                xs = np.array([paired[char].min(), paired[char].max()])
                fig.line(xs, slope * xs + intercept, line_color=COLOUR_THIRD,
                         line_width=1.5, line_dash='dashed', level='underlay')

            p_txt = '< 0.001' if p_value < 0.001 else f'= {p_value:.3f}'
            fig.add_layout(Label(
                x=8, y=8, x_units='screen', y_units='screen',
                text=f"r = {r:+.3f}   p {p_txt}{'  *' if sig else ''}",
                text_font_size='10pt',
                text_font_style='bold' if sig else 'normal',
                text_color=COLOUR_TEXT, background_fill_color='white',
                background_fill_alpha=0.75))
            panels.append(fig)

    if panels:
        # Shared y-range down each column keeps rows visually comparable.
        rows = [panels[i:i + ncols] for i in range(0, len(panels), ncols)]
        layout = gridplot(rows, toolbar_location=None)
        out_file = str(Path(output_path) / 'figure_4_3_characteristics_correlation.png')
        export_png(layout, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
        log.info(f" Plot saved: {out_file} ({len(panels)} panels, {ncols} columns)")

    df_stats = pd.DataFrame(stats_rows)
    if not df_stats.empty:
        out_csv = Path(output_path).parent / 'characteristics_correlation_stats.csv'
        df_stats.round(4).to_csv(out_csv, index=False)
        log.info(f" Correlation statistics saved: {out_csv}")
    return df_stats


def nse_threshold_sensitivity(df_merged, thresholds=(0.30, 0.40, 0.50)):
    """Does an NSE threshold select the catchments that rank well?

    Section 4.6 proposes NSE >= 0.30 as the threshold for ranking (Decision
    Type A), below the 0.40-0.55 range reported for uncalibrated models in
    ungauged basins. A threshold for ranking is judged here by whether the
    catchments it admits actually rank correctly.

    For each candidate threshold, reports how many catchments pass, how many
    of those rank correctly under both IUA scenarios, and how many of the
    excluded catchments would have ranked correctly anyway.
    """
    needed = {'nse', 'tercile_match_medio', 'tercile_match_seco'}
    if not needed.issubset(df_merged.columns):
        log.warning(" NSE and/or IUA tercile columns unavailable — skipping "
                    "NSE threshold sensitivity (Section 4.6 Table 4.3).")
        return pd.DataFrame()

    df = df_merged[df_merged['nse'].notna()].copy()
    df['ranks_ok_both'] = (df['tercile_match_medio'].astype(bool)
                           & df['tercile_match_seco'].astype(bool))
    n = len(df)

    rows = []
    for t in thresholds:
        passed = df[df['nse'] >= t]
        failed = df[df['nse'] < t]
        rows.append({
            'nse_threshold': t,
            'n_catchments': n,
            'n_pass': len(passed),
            'pct_pass': 100.0 * len(passed) / n if n else float('nan'),
            'n_pass_ranking_correct': int(passed['ranks_ok_both'].sum()),
            'pct_pass_ranking_correct': (100.0 * passed['ranks_ok_both'].mean()
                                         if len(passed) else float('nan')),
            'n_excluded': len(failed),
            # The cost of the threshold: catchments it rejects that would
            # have ranked correctly in both scenarios anyway.
            'n_excluded_but_ranking_correct': int(failed['ranks_ok_both'].sum()),
            'excluded_but_ranking_correct': ';'.join(
                sorted(failed.loc[failed['ranks_ok_both'], 'catchment_id'].astype(str))),
        })

    df_out = pd.DataFrame(rows)
    for r in df_out.itertuples():
        log.info(f" NSE >= {r.nse_threshold:.2f}: {r.n_pass}/{n} pass "
                 f"({r.pct_pass:.1f}%); of those {r.n_pass_ranking_correct} rank "
                 f"correctly; of the {r.n_excluded} excluded, "
                 f"{r.n_excluded_but_ranking_correct} would have ranked correctly anyway")

    # The decoupling itself, reported once: if NSE strongly predicted ranking
    # success, a literature-derived NSE floor would be a reasonable proxy for
    # ranking fitness. It does not, which is why it isn't.
    ok = df.loc[df['ranks_ok_both'], 'nse']
    bad = df.loc[~df['ranks_ok_both'], 'nse']
    if len(ok) > 1 and len(bad) > 1:
        r_pb, p_pb = sp_stats.pointbiserialr(df['ranks_ok_both'].astype(int), df['nse'])
        log.info(f" NSE vs ranking success: point-biserial r = {r_pb:.3f}, "
                 f"p = {p_pb:.3f} (n={n}); mean NSE {ok.mean():.3f} where ranking "
                 f"is correct vs {bad.mean():.3f} where it is not")
        df_out.attrs['pointbiserial_r'] = r_pb
        df_out.attrs['pointbiserial_p'] = p_pb
    return df_out


def pbias_iqr_by_zone(df_merged, group_column='analogue_group',
                      exclude_catchment_ids=PBIAS_UNCERTAINTY_EXCLUDED_CATCHMENTS):
    """Zone-specific PBIAS uncertainty bounds (method in Section 3.7), used
    in Chapters 5 and 6.

    For each Cauca-analogue zone: PBIAS Q1, Q3 and IQR (Q3-Q1) across the
    zone's catchments with performance data, excluding
    `exclude_catchment_ids` (Tay at Kenmore, 15016, by default; see
    PBIAS_UNCERTAINTY_EXCLUDED_CATCHMENTS). IQR/2 is also reported as a
    symmetric ±X% value; Q1 and Q3 are kept so any asymmetry stays visible.

    A very small group gives an IQR of limited meaning; this is logged as a
    warning.
    """
    if group_column not in df_merged.columns or 'pbias' not in df_merged.columns:
        log.warning(" 'analogue_group' or 'pbias' not available — skipping "
                    "zone-specific PBIAS IQR (Section 3.7).")
        return pd.DataFrame()

    # df_all = every catchment with a PBIAS value; df = those actually used
    # (i.e. after the §3.7 exclusions). Keeping both lets the output record
    # what was left out per zone rather than only the surviving count.
    df_all = df_merged[df_merged['pbias'].notna()].copy()
    excluded_present = [c for c in exclude_catchment_ids if c in df_all['catchment_id'].values]
    if excluded_present:
        log.info(f" Excluding {excluded_present} from zone PBIAS IQR (independently-"
                 f"documented non-model cause — see PBIAS_UNCERTAINTY_EXCLUDED_CATCHMENTS). "
                 f"Zone counts below will therefore sum to {len(df_all) - len(excluded_present)}, "
                 f"not {len(df_all)}.")
    df = df_all[~df_all['catchment_id'].isin(exclude_catchment_ids)]

    rows = []
    for group in GROUP_ORDER:
        group_all = df_all[df_all[group_column] == group]
        group_df = df[df[group_column] == group]
        n = len(group_df)
        if n == 0:
            continue
        dropped = sorted(set(group_all['catchment_id']) - set(group_df['catchment_id']))
        q1, q3 = group_df['pbias'].quantile([0.25, 0.75])
        iqr = q3 - q1
        # n_zone_with_data vs n_catchments makes the exclusion visible in the
        # file itself — otherwise a reader seeing the zone counts sum to one
        # less than the catchment total can't tell intent from bug.
        row = {'group': group,
               'n_catchments': n,
               'n_zone_with_data': len(group_all),
               'n_excluded': len(dropped),
               'excluded_catchments': ';'.join(dropped),
               'pbias_q1': q1, 'pbias_q3': q3,
               'pbias_iqr': iqr, 'pbias_iqr_half_pct': iqr / 2}
        rows.append(row)
        if n < 4:
            log.warning(f" Zone '{group}': PBIAS IQR computed from only {n} catchment(s) — "
                        f"not statistically meaningful yet, revisit once more of the 20 "
                        f"catchments are available.")
        log.info(f" Zone '{group}' PBIAS IQR (n={n}, excl. {exclude_catchment_ids}): "
                 f"Q1={q1:.2f}%, Q3={q3:.2f}%, IQR=±{iqr/2:.2f}%")

    return pd.DataFrame(rows)


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("build table 4.3")
@click.option("--ctchmnt_path", default=None,
              help="Path to folder containing the per-catchment output CSVs "
                   "from the other Chapter 4 scripts")
def build_table_4_3(ctchmnt_path):

    log.info("\n --- \n Building Table 4.3 (per-catchment) and Table 4.2 "
             "(group summary)\n --- \n")

    _dir_catchmt = Path(ctchmnt_path)
    tables = load_source_tables(ctchmnt_path)
    df_merged = merge_per_catchment_table(tables)

    # BFI overestimate size (sim - obs) — feeds the Section 4.2/4.4
    # pending-finding cross-check: does BFI error correlate with how much
    # the model over-routes water to baseflow, not just with overall NSE.
    if {'bfi_obs', 'bfi_sim'}.issubset(df_merged.columns):
        df_merged['bfi_overestimate'] = df_merged['bfi_sim'] - df_merged['bfi_obs']

    out_per_catchment = _dir_catchmt / 'table_4_3_per_catchment.csv'
    df_merged.round(4).to_csv(out_per_catchment, index=False)
    log.info(f"\n Per-catchment table (4.3) saved: {out_per_catchment}")
    log.info(f"\n{df_merged.to_string(index=False)}\n")

    # Metric columns worth summarising in Table 4.2 — only those that
    # actually exist in the merged table are kept (see group_summary()).
    candidate_metrics = [
        'nse', 'kge_2012', 'pbias', 'pearson_r', 'log_nse', 'volume_error',
        'bfi_obs', 'bfi_sim', 'abs_error', 'bfi_overestimate',
        'pbias_high_flow_Q5_10_pct', 'pbias_median_flow_Q40_60_pct',
        'pbias_low_flow_Q90_95_pct',
        'S_obs_medio', 'S_sim_medio', 'rank_obs_medio', 'rank_sim_medio',
        'S_obs_seco', 'S_sim_seco', 'rank_obs_seco', 'rank_sim_seco',
    ]
    df_summary = group_summary(df_merged, candidate_metrics)

    out_summary = _dir_catchmt / 'table_4_2_group_summary.csv'
    df_summary.round(4).to_csv(out_summary, index=False)
    log.info(f"\n Group summary table (4.2) saved: {out_summary}")
    log.info(f"\n{df_summary.to_string(index=False)}\n")

    plots_dir = _dir_catchmt / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    if 'nse' in df_merged.columns:
        nse_histogram_plot(df_merged['nse'], plots_dir)

    group_boxplot(df_merged, ['nse', 'kge_2012', 'pbias'], plots_dir)

    characteristics_correlation(
        df_merged,
        metric_columns=['nse', 'abs_error'],
        characteristic_columns=['area_km2', 'slope_pct', 'bfihost',
                                'landcover_arable_pct'],
        output_path=plots_dir, ncols=2,
    )

    # NSE against the size of the BFI overestimate is quoted in Section 4.2
    # but is not a panel of the characteristics figure, since the
    # overestimate is a model error, not a catchment characteristic. It is
    # computed here so the quoted value can be reproduced.
    if {'nse', 'bfi_overestimate'}.issubset(df_merged.columns):
        paired = df_merged[['nse', 'bfi_overestimate']].dropna()
        if len(paired) >= 3:
            r, p_value = sp_stats.pearsonr(paired['bfi_overestimate'], paired['nse'])
            log.info(f" [model diagnostic, not a Figure 4.3 panel] nse vs "
                     f"bfi_overestimate: r={r:.3f}, p={p_value:.4g}, n={len(paired)}")
            stats_csv = _dir_catchmt / 'characteristics_correlation_stats.csv'
            if stats_csv.is_file():
                df_s = pd.read_csv(stats_csv)
                df_s = df_s[df_s['characteristic'] != 'bfi_overestimate']
                df_s = pd.concat([df_s, pd.DataFrame([{
                    'metric': 'nse', 'characteristic': 'bfi_overestimate',
                    'pearson_r': r, 'p_value': p_value, 'n': len(paired),
                    'note': 'model diagnostic; not plotted in Figure 4.3'}])],
                    ignore_index=True)
                df_s.round(4).to_csv(stats_csv, index=False)

    df_pbias_iqr = pbias_iqr_by_zone(df_merged)
    if not df_pbias_iqr.empty:
        out_iqr = _dir_catchmt / 'zone_pbias_uncertainty_bounds.csv'
        df_pbias_iqr.round(4).to_csv(out_iqr, index=False)
        log.info(f"\n Zone PBIAS uncertainty bounds (Section 3.7) "
                 f"saved: {out_iqr}")
        log.info(f"\n{df_pbias_iqr.to_string(index=False)}\n")

    df_nse_thresh = nse_threshold_sensitivity(df_merged)
    if not df_nse_thresh.empty:
        out_thresh = _dir_catchmt / 'nse_threshold_sensitivity.csv'
        df_nse_thresh.round(4).to_csv(out_thresh, index=False)
        log.info(f"\n NSE threshold sensitivity (Section 4.6 Table 4.3) "
                 f"saved: {out_thresh}")
        log.info(f"\n{df_nse_thresh.to_string(index=False)}\n")


if __name__ == "__main__":
    build_table_4_3()
