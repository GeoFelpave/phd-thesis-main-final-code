# -*- coding: utf-8 -*-
"""==============================================================================
Title          :calculate_iua.py
Description    :Ranks the catchments by streamflow-based water scarcity,
               from observed and from simulated discharge, and compares the
               two rankings (Spearman's rho, tercile agreement). Sections
               4.5 and 4.6.
Author         :Luis FP Velasquez
Outputs        :all_catchments_iua_ranking.csv, iua_scenario_summary.csv,
               figure_4_28_iua_ranking.png
Usage          :python calculate_iua.py
                --ctchmnt_path='/path/to/catchments/folder'
                --nrfa_path='/path/to/nrfa/data/'
                --unique_field='ID_STRING'

IDEAM's water-use index is IUA = 100 * D / S. There are no equivalent
water-demand data (D) for the UK catchments, so the ranking uses supply S
alone, with lower S ranked as more water-scarce. S is computed for the two
hydrological-year scenarios used in Chapter 6:
  año medio : mean of the 12 climatological monthly means
  año seco  : mean of the 12 climatological monthly minima (a composite
              dry year, not an observed one)
Each scenario is ranked and compared separately.

Discharge loading and the monthly climatology are imported from
shetran_performance_analysis_new.py and calculate_seasonal.py.
=============================================================================="""
import logging
import click
from pathlib import Path
from datetime import datetime as dt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from bokeh.io import export_png
from bokeh.plotting import figure
from bokeh.layouts import row

from shetran_performance_analysis_new import (
    setup_logging, find_catchment_dirs, load_aligned_discharge,
)
from calculate_seasonal import (
    climatological_monthly_means, climatological_monthly_minimums,
)
from plot_style import (COLOUR_OBSERVED, COLOUR_SIMULATED, COLOUR_THIRD,
                        style_figure, figure_with_stats, EXPORT_SCALE_FACTOR)

log = setup_logging()

SCENARIOS = ('medio', 'seco')


#############################################################
# FUNCTIONS
#############################################################
def annual_S_medio_seco(df_merged):
    """S (streamflow) under both año medio and año seco constructions.
    año medio = mean of the 12 climatological monthly means; año
    seco = mean of the 12 climatological monthly minima. Returns a dict
    {'S_obs_medio': ..., 'S_sim_medio': ..., 'S_obs_seco': ..., 'S_sim_seco': ...}.
    """
    medio = climatological_monthly_means(df_merged)
    seco = climatological_monthly_minimums(df_merged)
    return {
        'S_obs_medio': medio['Discharge_obs'].mean(),
        'S_sim_medio': medio['Discharge_sim'].mean(),
        'S_obs_seco':  seco['Discharge_obs'].mean(),
        'S_sim_seco':  seco['Discharge_sim'].mean(),
    }


def scenario_diagnostics(df_iua, scenario):
    """Per-catchment diagnostics for one scenario: how wrong S
    is, and how far that moved the catchment's rank.

    `s_bias_pct` is signed — its *sign* is the point. Under año medio S is
    built from monthly means and is underestimated in every catchment
    (consistent with the negative PBIAS of Section 4.2); under año seco it
    is built from monthly minima, lands in the low-flow regime Section 4.4
    shows is overestimated, and flips positive in every catchment. The
    rank correlation barely moves across that sign reversal (Section 4.5).
    """
    bias = 100.0 * (df_iua[f'S_sim_{scenario}'] - df_iua[f'S_obs_{scenario}']) \
           / df_iua[f'S_obs_{scenario}']
    shift = df_iua[f'rank_sim_{scenario}'] - df_iua[f'rank_obs_{scenario}']
    return bias, shift


def rank_by_scarcity(s_values):
    """Rank catchments by water scarcity: lower S = higher scarcity =
    rank 1. Returns integer ranks aligned
    to the input Series' index."""
    return s_values.rank(method='average', ascending=True)


def tercile_labels(s_values):
    """Classify each catchment into a scarcity tercile ('low', 'mid',
    'high' flow) using quantile cut-points of S. 'low' = bottom third of
    flow = highest scarcity."""
    return pd.qcut(s_values, q=3, labels=['low', 'mid', 'high'])


def iua_scatter_plot(df_iua, rho_by_scenario, output_path):
    """Figure 4.28: observed-rank vs. simulated-rank scatter, one panel per
    scenario (año medio, año seco), each with its own Spearman's rho annotated."""
    n = len(df_iua)
    panels = []
    for scenario in SCENARIOS:
        p = figure(
            width=500, height=500,
            title=f'IUA Ranking — Año {scenario.capitalize()}',
            x_axis_label='Scarcity rank, observed (1 = most scarce)',
            y_axis_label='Scarcity rank, simulated (1 = most scarce)',
            toolbar_location=None,
        )
        style_figure(p)
        p.line([1, n], [1, n], line_color=COLOUR_THIRD, line_dash='dashed',
               line_width=1.5, legend_label='1:1')
        p.scatter(df_iua[f'rank_obs_{scenario}'], df_iua[f'rank_sim_{scenario}'],
                   size=9, fill_color=COLOUR_SIMULATED, line_color=COLOUR_OBSERVED,
                   fill_alpha=0.85)
        p.x_range.start, p.x_range.end = 0, n + 1
        p.y_range.start, p.y_range.end = 0, n + 1
        p.legend.location = 'top_left'
        p.legend.background_fill_alpha = 0.7

        stats = [('Spearman ρ', f"{rho_by_scenario[scenario]:.3f}"), ('n', f"{n}")]
        panels.append(figure_with_stats(p, stats))

    layout = row(*panels)
    out_file = str(Path(output_path) / 'figure_4_28_iua_ranking.png')
    export_png(layout, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("calculate IUA")
@click.option("--ctchmnt_path", default=None,
              help="Path to folder containing one subfolder per catchment")
@click.option("--nrfa_path", default=None,
              help="Path to folder containing NRFA observed discharge data")
@click.option("--unique_field", default='ID_STRING',
              help="Field used as unique catchment identifier")
@click.option("--start_date", default='1980-01-01',
              help="Simulation start date YYYY-MM-DD (default: 1980-01-01)")
@click.option("--end_date", default='2020-12-31',
              help="Simulation end date YYYY-MM-DD (default: 2020-12-31)")
@click.option("--analysis_start_date", default='1990-01-01',
              help="First date included in IUA calculation, excludes model "
                   "warm-up (default: 1990-01-01). Pass '' to disable.")
def calculate_iua(ctchmnt_path, nrfa_path, unique_field, start_date, end_date,
                  analysis_start_date):

    log.info("\n --- \n IUA Ranking & Tercile Classification "
             "(año medio / año seco)\n --- \n")

    _dir_catchmt = Path(ctchmnt_path)
    start = dt.strptime(start_date, '%Y-%m-%d')
    end   = dt.strptime(end_date,   '%Y-%m-%d')
    warmup_cutoff = (dt.strptime(analysis_start_date, '%Y-%m-%d')
                     if analysis_start_date else None)

    _lst_dir = find_catchment_dirs(ctchmnt_path, unique_field)
    log.info(f" Found {len(_lst_dir)} catchment folders matching '{unique_field}_*'\n")

    rows = []
    errors = []

    for _dir in _lst_dir:
        try:
            catchment_id, df_merged = load_aligned_discharge(
                _dir, nrfa_path, start, end,
                analysis_start_date=warmup_cutoff,
            )
            if len(df_merged) < 10:
                raise ValueError(f"Only {len(df_merged)} overlapping days after alignment.")

            s_values = annual_S_medio_seco(df_merged)
            rows.append({'catchment_id': catchment_id, **s_values})
            log.info(f" {catchment_id}: S_medio obs={s_values['S_obs_medio']:.3f} "
                     f"sim={s_values['S_sim_medio']:.3f}  |  "
                     f"S_seco obs={s_values['S_obs_seco']:.3f} "
                     f"sim={s_values['S_sim_seco']:.3f}")

        except Exception as e:
            log.error(f" ✗ {_dir.name}: {e}")
            errors.append(_dir.name)

    if not rows:
        log.error(" No catchments processed successfully — nothing to save.")
        return

    df_iua = pd.DataFrame(rows).set_index('catchment_id')

    rho_by_scenario = {}
    summary_rows = []
    for scenario in SCENARIOS:
        df_iua[f'rank_obs_{scenario}'] = rank_by_scarcity(df_iua[f'S_obs_{scenario}'])
        df_iua[f'rank_sim_{scenario}'] = rank_by_scarcity(df_iua[f'S_sim_{scenario}'])
        df_iua[f'tercile_obs_{scenario}'] = tercile_labels(df_iua[f'S_obs_{scenario}'])
        df_iua[f'tercile_sim_{scenario}'] = tercile_labels(df_iua[f'S_sim_{scenario}'])
        df_iua[f'tercile_match_{scenario}'] = (df_iua[f'tercile_obs_{scenario}']
                                                == df_iua[f'tercile_sim_{scenario}'])
        rho, p_value = sp_stats.spearmanr(df_iua[f'rank_obs_{scenario}'],
                                           df_iua[f'rank_sim_{scenario}'])
        rho_by_scenario[scenario] = rho
        log.info(f" Año {scenario}: Spearman's rho (obs rank vs sim rank) = "
                 f"{rho:.4f} (p={p_value:.4g})")
        tercile_success = df_iua[f'tercile_match_{scenario}'].mean()
        log.info(f" Año {scenario}: tercile-classification success "
                 f"(Section 4.6): {tercile_success:.2%} of catchments correctly placed")

        # How wrong S is, and how far that moved the rank.
        bias, shift = scenario_diagnostics(df_iua, scenario)
        df_iua[f's_bias_pct_{scenario}'] = bias
        df_iua[f'rank_shift_{scenario}'] = shift
        n_over = int((bias > 0).sum())
        log.info(f" Año {scenario}: S bias median {bias.median():+.1f}% "
                 f"(range {bias.min():+.1f}% to {bias.max():+.1f}%), "
                 f"overestimated in {n_over}/{len(bias)} catchments; "
                 f"mean |rank shift| {shift.abs().mean():.2f}, max {shift.abs().max():.0f}")
        summary_rows.append({
            'scenario': f'ano_{scenario}', 'n_catchments': len(df_iua),
            'spearman_rho': rho, 'p_value': p_value,
            'tercile_success_pct': 100.0 * tercile_success,
            'n_tercile_misclassified': int((~df_iua[f'tercile_match_{scenario}']).sum()),
            'misclassified_catchments': ','.join(
                df_iua.index[~df_iua[f'tercile_match_{scenario}']].astype(str)),
            's_bias_median_pct': bias.median(),
            's_bias_min_pct': bias.min(), 's_bias_max_pct': bias.max(),
            'n_s_overestimated': n_over, 'n_s_underestimated': int((bias < 0).sum()),
            'mean_abs_rank_shift': shift.abs().mean(),
            'max_abs_rank_shift': shift.abs().max(),
        })

    # The headline cross-scenario comparison: the bias reverses sign between
    # scenarios while rho barely moves (Section 4.5 P4).
    df_summary = pd.DataFrame(summary_rows)
    log.info(f"\n Cross-scenario: rho differs by "
             f"{abs(rho_by_scenario['medio'] - rho_by_scenario['seco']):.4f} between "
             f"año medio and año seco, despite the S bias reversing sign "
             f"(medio {df_summary.loc[0, 's_bias_median_pct']:+.1f}% median vs "
             f"seco {df_summary.loc[1, 's_bias_median_pct']:+.1f}%)")

    df_iua = df_iua.reset_index().round(4)
    out_csv = _dir_catchmt / 'all_catchments_iua_ranking.csv'
    df_iua.to_csv(out_csv, index=False)
    log.info(f"\n IUA ranking table saved: {out_csv}")
    log.info(f"\n{df_iua.to_string(index=False)}\n")

    out_summary = _dir_catchmt / 'iua_scenario_summary.csv'
    df_summary.round(4).to_csv(out_summary, index=False)
    log.info(f" IUA scenario summary saved: {out_summary}")

    plots_dir = _dir_catchmt / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    iua_scatter_plot(df_iua, rho_by_scenario, plots_dir)

    n_ok = len(_lst_dir) - len(errors)
    log.info(f"\n --- \n Completed: {n_ok}/{len(_lst_dir)} catchments OK")
    if errors:
        log.error(f" Failed: {errors}\n --- \n")


if __name__ == "__main__":
    calculate_iua()
