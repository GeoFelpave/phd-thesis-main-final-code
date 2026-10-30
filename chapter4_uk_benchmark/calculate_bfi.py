# -*- coding: utf-8 -*-
"""==============================================================================
Title          :calculate_bfi.py
Description    :Baseflow index (BFI) of observed and simulated discharge
               for every catchment, using the Lyne-Hollick digital filter
               (alpha 0.925, three passes). Section 4.4.
Author         :Luis FP Velasquez
Outputs        :all_catchments_bfi.csv, figure_4_25_bfi_scatter.png
Usage          :python calculate_bfi.py
                --ctchmnt_path='/path/to/catchments/folder'
                --nrfa_path='/path/to/nrfa/data/'
                --unique_field='ID_STRING'

Discharge loading and date alignment are imported from
shetran_performance_analysis_new.py.
=============================================================================="""
import logging
import click
from pathlib import Path
from datetime import datetime as dt
import numpy as np
import pandas as pd

from bokeh.io import export_png
from bokeh.plotting import figure

from shetran_performance_analysis_new import (
    setup_logging, find_catchment_dirs, load_aligned_discharge,
)
from plot_style import (COLOUR_OBSERVED, COLOUR_SIMULATED, COLOUR_THIRD,
                        style_figure, figure_with_stats, EXPORT_SCALE_FACTOR)

log = setup_logging()


#############################################################
# FUNCTIONS
#############################################################
def lyne_hollick_filter(q, alpha=0.925, n_passes=3):
    """Lyne-Hollick recursive digital filter for baseflow separation.

    Standard implementation (Lyne & Hollick, 1979; as commonly applied e.g.
    Ladson et al., 2013): each pass produces a 'quickflow' series

        qf[i] = alpha * qf[i-1] + ((1 + alpha) / 2) * (q[i] - q[i-1])

    clipped to qf >= 0, then baseflow = q - qf, clipped to [0, q]. Passes
    alternate direction (forward, backward, forward, ...) so the filter is
    applied n_passes times, each time re-filtering the previous pass's
    baseflow estimate. Lyne-Hollick is used rather than the Eckhardt
    filter as the simpler of the two.

    Args:
        q (np.ndarray): daily discharge, no NaN.
        alpha (float): filter parameter, typically 0.925 for daily data.
        n_passes (int): number of filter passes (3 = forward-backward-forward).

    Returns:
        np.ndarray: baseflow series, same length as q.
    """
    baseflow = np.asarray(q, dtype=float).copy()

    for pass_i in range(n_passes):
        reverse = (pass_i % 2 == 1)
        series = baseflow[::-1] if reverse else baseflow

        qf = np.zeros_like(series)
        for i in range(1, len(series)):
            qf[i] = alpha * qf[i - 1] + ((1 + alpha) / 2) * (series[i] - series[i - 1])
            if qf[i] < 0:
                qf[i] = 0.0

        pass_baseflow = series - qf
        pass_baseflow = np.clip(pass_baseflow, 0, series)

        baseflow = pass_baseflow[::-1] if reverse else pass_baseflow

    return baseflow


def bfi_from_series(q):
    """BFI = sum(baseflow) / sum(total flow), via the Lyne-Hollick filter."""
    q = np.asarray(q, dtype=float)
    q_sum = np.sum(q)
    if q_sum == 0 or len(q) == 0:
        return np.nan
    baseflow = lyne_hollick_filter(q)
    return np.sum(baseflow) / q_sum


def bfi_scatter_plot(df_bfi, mae, output_path):
    """Figure 4.25: BFI observed vs. simulated scatter, one point per
    catchment, with a 1:1 reference line and the MAE annotated."""
    p = figure(
        width=650, height=650,
        title='BFI — Observed vs. Simulated (Lyne-Hollick)',
        x_axis_label='BFI observed',
        y_axis_label='BFI simulated',
        toolbar_location=None,
    )
    style_figure(p)

    lo = float(min(df_bfi['bfi_obs'].min(), df_bfi['bfi_sim'].min(), 0))
    hi = float(max(df_bfi['bfi_obs'].max(), df_bfi['bfi_sim'].max(), 1))
    p.line([lo, hi], [lo, hi], line_color=COLOUR_THIRD, line_dash='dashed',
           line_width=1.5, legend_label='1:1')

    p.scatter(df_bfi['bfi_obs'], df_bfi['bfi_sim'], size=9,
               fill_color=COLOUR_SIMULATED, line_color=COLOUR_OBSERVED,
               fill_alpha=0.85)

    p.x_range.start, p.x_range.end = lo, hi
    p.y_range.start, p.y_range.end = lo, hi
    p.legend.location = 'top_left'
    p.legend.background_fill_alpha = 0.7

    stats = [('MAE (BFI)', f"{mae:.3f}"), ('n', f"{len(df_bfi)}")]
    layout = figure_with_stats(p, stats)

    out_file = str(Path(output_path) / 'figure_4_25_bfi_scatter.png')
    export_png(layout, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("calculate BFI")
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
              help="First date included in BFI calculation, excludes model "
                   "warm-up (default: 1990-01-01). Pass '' to disable.")
@click.option("--alpha", default=0.925, type=float,
              help="Lyne-Hollick filter parameter (default: 0.925)")
@click.option("--n_passes", default=3, type=int,
              help="Number of filter passes (default: 3)")
def calculate_bfi(ctchmnt_path, nrfa_path, unique_field, start_date, end_date,
                  analysis_start_date, alpha, n_passes):

    log.info("\n --- \n BFI Calculation (Lyne-Hollick)\n --- \n")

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

            bfi_obs = bfi_from_series(df_merged['Discharge_obs'].values)
            bfi_sim = bfi_from_series(df_merged['Discharge_sim'].values)

            rows.append({
                'catchment_id': catchment_id,
                'bfi_obs': bfi_obs,
                'bfi_sim': bfi_sim,
                'abs_error': abs(bfi_sim - bfi_obs),
                'n_days': len(df_merged),
            })
            log.info(f" {catchment_id}: BFI_obs={bfi_obs:.3f}  BFI_sim={bfi_sim:.3f}")

        except Exception as e:
            log.error(f" ✗ {_dir.name}: {e}")
            errors.append(_dir.name)

    if not rows:
        log.error(" No catchments processed successfully — nothing to save.")
        return

    df_bfi = pd.DataFrame(rows).round(4)
    mae = float(df_bfi['abs_error'].mean())

    out_csv = _dir_catchmt / 'all_catchments_bfi.csv'
    df_bfi.to_csv(out_csv, index=False)
    log.info(f"\n BFI table saved: {out_csv}")
    log.info(f"\n{df_bfi.to_string(index=False)}\n")
    log.info(f" MAE (BFI obs vs sim) across {len(df_bfi)} catchments: {mae:.4f}")

    plots_dir = _dir_catchmt / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    bfi_scatter_plot(df_bfi, mae, plots_dir)

    n_ok = len(_lst_dir) - len(errors)
    log.info(f"\n --- \n Completed: {n_ok}/{len(_lst_dir)} catchments OK")
    if errors:
        log.error(f" Failed: {errors}\n --- \n")


if __name__ == "__main__":
    calculate_bfi()
