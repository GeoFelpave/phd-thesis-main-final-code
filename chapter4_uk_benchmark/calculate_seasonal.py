# -*- coding: utf-8 -*-
"""==============================================================================
Title          :calculate_seasonal.py
Description    :Climatological monthly mean discharge, observed and
               simulated; R² across the pooled monthly means of all
               catchments; and whether the month of lowest flow is
               simulated within one month of the observed. Sections 4.4
               and 4.6.
Author         :Luis FP Velasquez
Outputs        :all_catchments_seasonal_timing.csv,
               figure_4_26_seasonal_ensemble.png
Usage          :python calculate_seasonal.py
                --ctchmnt_path='/path/to/catchments/folder'
                --nrfa_path='/path/to/nrfa/data/'
                --unique_field='ID_STRING'

Discharge loading is imported from shetran_performance_analysis_new.py.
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

from shetran_performance_analysis_new import (
    setup_logging, find_catchment_dirs, load_aligned_discharge,
)
from plot_style import (COLOUR_OBSERVED, COLOUR_SIMULATED, COLOUR_THIRD, style_figure,
                        obs_sim_legend, figure_with_stats, EXPORT_SCALE_FACTOR)

log = setup_logging()

# Timing tolerance for the Section 4.6 success statistic: one month, with
# calendar wraparound (Dec vs. Jan counts as 1 month, not 11).
TIMING_TOLERANCE_MONTHS = 1


#############################################################
# FUNCTIONS
#############################################################
def monthly_means(df_merged):
    """Aggregate daily aligned obs/sim discharge to calendar-month means.

    Returns a DataFrame indexed by year-month with columns
    ['Discharge_obs', 'Discharge_sim'].
    """
    df = df_merged.set_index('date')[['Discharge_obs', 'Discharge_sim']]
    return df.resample('MS').mean()


def climatological_monthly_means(df_merged):
    """Average monthly means across all years, giving one value per calendar
    month (1-12) — used to find the seasonal low-flow month, independent of
    any single year's anomaly."""
    df = monthly_means(df_merged)
    df = df.copy()
    df['month'] = df.index.month
    return df.groupby('month')[['Discharge_obs', 'Discharge_sim']].mean()


def climatological_monthly_minimums(df_merged):
    """Per-calendar-month MINIMUM of monthly means across all years — the
    driest occurrence of each calendar month on record, i.e. the building
    block of the "año seco" synthetic composite year (Chapter 6's IUA
    methodology, per calculate_iua.py's año medio/año seco S construction).
    Same shape as climatological_monthly_means(), min() instead of mean()."""
    df = monthly_means(df_merged)
    df = df.copy()
    df['month'] = df.index.month
    return df.groupby('month')[['Discharge_obs', 'Discharge_sim']].min()


def single_catchment_seasonal_figure(catchment_id, climatology, width=450, height=400):
    """Build (but do not export) one catchment's climatological monthly
    mean comparison — obs vs sim across the 12 calendar months. Used by the
    Appendix B composite figure alongside that
    catchment's hydrograph and FDC panels; `climatology` is
    climatological_monthly_means()'s output for this catchment."""
    p = figure(
        width=width, height=height,
        title=f'Seasonal Pattern — {catchment_id}',
        x_axis_label='Month', y_axis_label='Mean discharge (m³/s)',
        toolbar_location=None,
    )
    style_figure(p)
    months = climatology.index.tolist()
    obs_r = p.line(months, climatology['Discharge_obs'], line_color=COLOUR_OBSERVED,
                    line_width=1.8)
    sim_r = p.line(months, climatology['Discharge_sim'], line_color=COLOUR_SIMULATED,
                    line_width=1.5, line_alpha=0.85)
    p.scatter(months, climatology['Discharge_obs'], size=6, fill_color=COLOUR_OBSERVED, line_color=None)
    p.scatter(months, climatology['Discharge_sim'], size=6, fill_color=COLOUR_SIMULATED, line_color=None)
    obs_sim_legend(p, obs_r, sim_r, location='top_right')
    p.xaxis.ticker = list(range(1, 13))
    return p


def low_flow_month(climatology, column):
    """Calendar month (1-12) with the lowest climatological mean flow."""
    return int(climatology[column].idxmin())


def circular_month_difference(month_a, month_b):
    """Shortest distance between two calendar months, respecting wraparound
    (e.g. Dec=12 vs Jan=1 is a difference of 1, not 11)."""
    diff = abs(month_a - month_b)
    return min(diff, 12 - diff)


def seasonal_ensemble_r2(pooled_obs, pooled_sim):
    """Pearson R² between pooled monthly means across all catchments
    (all 20 together), not computed per catchment and then averaged."""
    if len(pooled_obs) < 2:
        return np.nan
    r, _ = sp_stats.pearsonr(pooled_obs, pooled_sim)
    return r ** 2


def seasonal_ensemble_plot(pooled_obs, pooled_sim, r2, output_path):
    """Figure 4.26: pooled monthly-mean obs vs. sim scatter across all
    catchments, with the ensemble R² annotated."""
    p = figure(
        width=650, height=650,
        title='Seasonal Ensemble — Monthly Mean Discharge, Observed vs. Simulated',
        x_axis_label='Monthly mean discharge, observed (m³/s)',
        y_axis_label='Monthly mean discharge, simulated (m³/s)',
        toolbar_location=None,
    )
    style_figure(p)

    lo = 0.0
    hi = float(max(np.max(pooled_obs), np.max(pooled_sim)) * 1.05)
    p.line([lo, hi], [lo, hi], line_color=COLOUR_THIRD, line_dash='dashed',
           line_width=1.5, legend_label='1:1')
    p.scatter(pooled_obs, pooled_sim, size=6, fill_color=COLOUR_SIMULATED,
               line_color=COLOUR_OBSERVED, fill_alpha=0.5)

    p.x_range.start, p.x_range.end = lo, hi
    p.y_range.start, p.y_range.end = lo, hi
    p.legend.location = 'top_left'
    p.legend.background_fill_alpha = 0.7

    stats = [('R²', f"{r2:.3f}"), ('n', f"{len(pooled_obs)}")]
    layout = figure_with_stats(p, stats)

    out_file = str(Path(output_path) / 'figure_4_26_seasonal_ensemble.png')
    export_png(layout, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("calculate seasonal metrics")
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
              help="First date included in seasonal calculation, excludes "
                   "model warm-up (default: 1990-01-01). Pass '' to disable.")
def calculate_seasonal(ctchmnt_path, nrfa_path, unique_field, start_date,
                       end_date, analysis_start_date):

    log.info("\n --- \n Seasonal Metrics Calculation\n --- \n")

    _dir_catchmt = Path(ctchmnt_path)
    start = dt.strptime(start_date, '%Y-%m-%d')
    end   = dt.strptime(end_date,   '%Y-%m-%d')
    warmup_cutoff = (dt.strptime(analysis_start_date, '%Y-%m-%d')
                     if analysis_start_date else None)

    _lst_dir = find_catchment_dirs(ctchmnt_path, unique_field)
    log.info(f" Found {len(_lst_dir)} catchment folders matching '{unique_field}_*'\n")

    rows = []
    errors = []
    pooled_obs = []
    pooled_sim = []

    for _dir in _lst_dir:
        try:
            catchment_id, df_merged = load_aligned_discharge(
                _dir, nrfa_path, start, end,
                analysis_start_date=warmup_cutoff,
            )
            if len(df_merged) < 10:
                raise ValueError(f"Only {len(df_merged)} overlapping days after alignment.")

            monthly = monthly_means(df_merged)
            pooled_obs.extend(monthly['Discharge_obs'].dropna().tolist())
            pooled_sim.extend(monthly['Discharge_sim'].dropna().tolist())

            climatology = climatological_monthly_means(df_merged)
            low_month_obs = low_flow_month(climatology, 'Discharge_obs')
            low_month_sim = low_flow_month(climatology, 'Discharge_sim')
            month_diff = circular_month_difference(low_month_obs, low_month_sim)
            timed_correctly = month_diff <= TIMING_TOLERANCE_MONTHS

            rows.append({
                'catchment_id': catchment_id,
                'n_months': len(monthly),
                'low_flow_month_obs': low_month_obs,
                'low_flow_month_sim': low_month_sim,
                'month_diff': month_diff,
                'timed_within_tolerance': timed_correctly,
            })

            log.info(f" {catchment_id}: low-flow month obs={low_month_obs} "
                     f"sim={low_month_sim} (diff={month_diff}, "
                     f"within tolerance={timed_correctly})")

        except Exception as e:
            log.error(f" ✗ {_dir.name}: {e}")
            errors.append(_dir.name)

    if not rows:
        log.error(" No catchments processed successfully — nothing to save.")
        return

    df_seasonal = pd.DataFrame(rows)
    out_csv = _dir_catchmt / 'all_catchments_seasonal_timing.csv'
    df_seasonal.to_csv(out_csv, index=False)
    log.info(f"\n Seasonal timing table saved: {out_csv}")
    log.info(f"\n{df_seasonal.to_string(index=False)}\n")

    success_fraction = df_seasonal['timed_within_tolerance'].mean()
    log.info(f" Seasonal-timing success statistic (Section 4.6): "
             f"{success_fraction:.2%} of catchments within "
             f"{TIMING_TOLERANCE_MONTHS}-month tolerance")

    pooled_obs = np.array(pooled_obs)
    pooled_sim = np.array(pooled_sim)
    r2 = seasonal_ensemble_r2(pooled_obs, pooled_sim)
    log.info(f" Pooled-ensemble R² (n={len(pooled_obs)} catchment-months): {r2:.4f}")

    plots_dir = _dir_catchmt / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    seasonal_ensemble_plot(pooled_obs, pooled_sim, r2, plots_dir)

    n_ok = len(_lst_dir) - len(errors)
    log.info(f"\n --- \n Completed: {n_ok}/{len(_lst_dir)} catchments OK")
    if errors:
        log.error(f" Failed: {errors}\n --- \n")


if __name__ == "__main__":
    calculate_seasonal()
