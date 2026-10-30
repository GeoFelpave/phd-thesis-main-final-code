# -*- coding: utf-8 -*-
"""==============================================================================
Title          :calculate_fdc.py
Description    :Flow duration curves of observed and simulated discharge,
               and percent bias within three flow regimes (high Q5-10,
               median Q40-60, low Q90-95). Also tests whether a Q95
               low-flow trigger would fire. Sections 4.4 and 4.6.
Author         :Luis FP Velasquez
Outputs        :all_catchments_fdc_regime_errors.csv,
               all_catchments_q95_trigger_diagnostics.csv,
               figure_4_24_composite_fdc.png
Usage          :python calculate_fdc.py
                --ctchmnt_path='/path/to/catchments/folder'
                --nrfa_path='/path/to/nrfa/data/'
                --unique_field='ID_STRING'

Observed and simulated flows are each sorted independently and compared at
the same exceedance probability, not on the same date, so timing errors do
not count as FDC errors. Discharge loading is imported from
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
from plot_style import (COLOUR_OBSERVED, COLOUR_SIMULATED, COLOUR_FILL,
                        style_figure, obs_sim_legend, EXPORT_SCALE_FACTOR)

log = setup_logging()

# Flow regime bands as fractional exceedance.
REGIME_BANDS = {
    'high_flow_Q5_10':    (0.05, 0.10),
    'median_flow_Q40_60': (0.40, 0.60),
    'low_flow_Q90_95':    (0.90, 0.95),
}


#############################################################
# FUNCTIONS
#############################################################
def flow_duration_curve(q):
    """Sort discharge descending and assign fractional exceedance.

    exceedance[i] = (i+1) / n, i.e. the fraction of the record equalled or
    exceeded by q_sorted[i]. Flow is sorted largest-first, so low fractions
    correspond to high flows.
    """
    q_sorted = np.sort(np.asarray(q, dtype=float))[::-1]
    n = len(q_sorted)
    exceedance = np.arange(1, n + 1) / n
    return exceedance, q_sorted


def regime_errors(obs, sim):
    """Percent bias between obs and sim FDCs within each regime band.

    obs and sim must be the same length (i.e. from an already-aligned
    obs/sim pair) so that index i in each sorted series corresponds to the
    same exceedance fraction in both.

    Returns:
        dict: {band_name: pbias_percent} for each entry in REGIME_BANDS.
    """
    exceedance_obs, q_obs_sorted = flow_duration_curve(obs)
    exceedance_sim, q_sim_sorted = flow_duration_curve(sim)

    results = {}
    for band_name, (lo, hi) in REGIME_BANDS.items():
        mask = (exceedance_obs >= lo) & (exceedance_obs <= hi)
        obs_band = q_obs_sorted[mask]
        sim_band = q_sim_sorted[mask]
        if len(obs_band) == 0 or np.sum(obs_band) == 0:
            results[band_name] = np.nan
            continue
        pbias = 100 * (np.sum(sim_band) - np.sum(obs_band)) / np.sum(obs_band)
        results[band_name] = pbias
    return results


def low_flow_trigger_diagnostics(obs, sim, exceedance=95):
    """Can simulated discharge support a low-flow *magnitude* trigger, as an
    early-warning system would need (Section 4.6, Decision Type B)?

    Timing accuracy (calculate_seasonal.py) does not show whether a
    threshold-crossing alert would fire, because that depends on magnitude,
    and simulated low flows are biased high (Q90-95 overestimated by about
    105% across the catchments). This quantifies the consequence for the
    three ways such a trigger could be built:

      A. Absolute, model-derived: the alert is set at the model's own Q95
         and applied to the real world. `pct_real_days_below_model_trigger` should
         be ~5% if unbiased; higher means over-warning.
      B. Absolute, requirement-derived: the alert level is a real physical
         threshold (abstraction limit, intake level), here proxied by observed
         Q95, and the model must predict crossing it.
         `pct_model_days_below_obs_threshold` should be ~5%; near zero means the
         alert never fires (missed alarms).
      C. Relative: "alert when flow enters its own lowest 5%", which avoids
         absolute magnitude entirely. Scored as precision/recall against the
         days observed discharge is genuinely in its own lowest 5%.

    Returns a dict; `exceedance` is the FDC exceedance percentile defining
    "low flow" (95 → Q95, i.e. the 5th percentile of magnitude).
    """
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    pct = 100 - exceedance  # Q95 is the 5th percentile of magnitude

    obs_q, sim_q = np.percentile(obs, pct), np.percentile(sim, pct)
    obs_dry, sim_dry = obs < obs_q, sim < sim_q  # each in its OWN lowest 5%
    n_sim_dry, n_obs_dry = sim_dry.sum(), obs_dry.sum()

    return {
        f'obs_Q{exceedance}': obs_q,
        f'sim_Q{exceedance}': sim_q,
        'sim_obs_ratio': sim_q / obs_q if obs_q else np.nan,
        # A — model-derived absolute trigger applied to reality
        'pct_real_days_below_model_trigger': 100.0 * np.mean(obs < sim_q),
        # B — real requirement; can the model ever predict crossing it?
        'pct_model_days_below_obs_threshold': 100.0 * np.mean(sim < obs_q),
        # C — relative trigger, scored against genuine dry days
        'relative_trigger_precision_pct': 100.0 * (obs_dry & sim_dry).sum() / n_sim_dry if n_sim_dry else np.nan,
        'relative_trigger_recall_pct': 100.0 * (obs_dry & sim_dry).sum() / n_obs_dry if n_obs_dry else np.nan,
    }


def single_catchment_fdc_figure(catchment_id, exc_obs, q_obs, exc_sim, q_sim,
                                width=450, height=400):
    """Build (but do not export) one catchment's own FDC — raw discharge,
    not normalised (unlike composite_fdc_plot(), which normalises so 20
    catchments of different scale can share one axis). Used by the
    Appendix B composite figure alongside that
    catchment's hydrograph and seasonal panels."""
    p = figure(
        width=width, height=height,
        title=f'Flow Duration Curve — {catchment_id}',
        x_axis_label='Exceedance probability',
        y_axis_label='Discharge (m³/s)',
        y_axis_type='log',
        toolbar_location=None,
    )
    style_figure(p)
    obs_r = p.line(exc_obs, q_obs, line_color=COLOUR_OBSERVED, line_width=1.8)
    sim_r = p.line(exc_sim, q_sim, line_color=COLOUR_SIMULATED, line_width=1.5, line_alpha=0.85)
    obs_sim_legend(p, obs_r, sim_r, location='top_right')
    for lo, hi in REGIME_BANDS.values():
        p.varea(x=[lo, hi], y1=[1e-4, 1e-4], y2=[1e4, 1e4],
                fill_color=COLOUR_FILL, fill_alpha=0.12)
    return p


def composite_fdc_plot(catchment_curves, output_path):
    """Figure 4.24: composite FDC across all catchments.

    Each catchment's discharge is normalised by its own observed mean flow
    before plotting, so catchments of very different scale can be overlaid
    on one axis (a standard dimensionless-FDC convention). Thin lines per
    catchment; obs and sim distinguished by colour, not by catchment.
    """
    p = figure(
        width=900, height=600,
        title='Composite Flow Duration Curve — All Catchments',
        x_axis_label='Exceedance probability',
        y_axis_label='Q / mean(Q obs)  (dimensionless)',
        y_axis_type='log',
        toolbar_location=None,
    )
    style_figure(p)

    obs_renderer = None
    sim_renderer = None
    for catchment_id, (exc_obs, q_obs, exc_sim, q_sim) in catchment_curves.items():
        mean_obs = np.mean(q_obs)
        if mean_obs == 0 or np.isnan(mean_obs):
            continue
        r_obs = p.line(exc_obs, q_obs / mean_obs, line_color=COLOUR_OBSERVED,
                        line_width=1.2, line_alpha=0.5)
        r_sim = p.line(exc_sim, q_sim / mean_obs, line_color=COLOUR_SIMULATED,
                        line_width=1.2, line_alpha=0.5)
        obs_renderer = obs_renderer or r_obs
        sim_renderer = sim_renderer or r_sim

    if obs_renderer is not None:
        obs_sim_legend(p, obs_renderer, sim_renderer, location='top_right')

    for lo, hi in REGIME_BANDS.values():
        p.varea(x=[lo, hi], y1=[1e-4, 1e-4], y2=[1e4, 1e4],
                fill_color=COLOUR_FILL, fill_alpha=0.12)

    out_file = str(Path(output_path) / 'figure_4_24_composite_fdc.png')
    export_png(p, filename=out_file, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("calculate FDC")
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
              help="First date included in FDC calculation, excludes model "
                   "warm-up (default: 1990-01-01). Pass '' to disable.")
def calculate_fdc(ctchmnt_path, nrfa_path, unique_field, start_date, end_date,
                  analysis_start_date):

    log.info("\n --- \n FDC & Regime-Specific Error Calculation\n --- \n")

    _dir_catchmt = Path(ctchmnt_path)
    start = dt.strptime(start_date, '%Y-%m-%d')
    end   = dt.strptime(end_date,   '%Y-%m-%d')
    warmup_cutoff = (dt.strptime(analysis_start_date, '%Y-%m-%d')
                     if analysis_start_date else None)

    _lst_dir = find_catchment_dirs(ctchmnt_path, unique_field)
    log.info(f" Found {len(_lst_dir)} catchment folders matching '{unique_field}_*'\n")

    rows = []
    trigger_rows = []
    errors = []
    catchment_curves = {}

    for _dir in _lst_dir:
        try:
            catchment_id, df_merged = load_aligned_discharge(
                _dir, nrfa_path, start, end,
                analysis_start_date=warmup_cutoff,
            )
            if len(df_merged) < 10:
                raise ValueError(f"Only {len(df_merged)} overlapping days after alignment.")

            obs = df_merged['Discharge_obs'].values
            sim = df_merged['Discharge_sim'].values

            errs = regime_errors(obs, sim)
            row = {'catchment_id': catchment_id, 'n_days': len(df_merged)}
            row.update({f'pbias_{k}_pct': v for k, v in errs.items()})
            rows.append(row)

            trigger_rows.append({'catchment_id': catchment_id,
                                 **low_flow_trigger_diagnostics(obs, sim)})

            exc_obs, q_obs_sorted = flow_duration_curve(obs)
            exc_sim, q_sim_sorted = flow_duration_curve(sim)
            catchment_curves[catchment_id] = (exc_obs, q_obs_sorted, exc_sim, q_sim_sorted)

            log.info(f" {catchment_id}: " +
                     "  ".join(f"{k}={v:.1f}%" for k, v in errs.items()))

        except Exception as e:
            log.error(f" ✗ {_dir.name}: {e}")
            errors.append(_dir.name)

    if not rows:
        log.error(" No catchments processed successfully — nothing to save.")
        return

    df_fdc = pd.DataFrame(rows).round(3)
    out_csv = _dir_catchmt / 'all_catchments_fdc_regime_errors.csv'
    df_fdc.to_csv(out_csv, index=False)
    log.info(f"\n FDC regime-error table saved: {out_csv}")
    log.info(f"\n{df_fdc.to_string(index=False)}\n")

    numeric_cols = [c for c in df_fdc.columns if c.startswith('pbias_')]
    log.info(" Mean |PBIAS| by regime across all catchments:")
    for c in numeric_cols:
        log.info(f"   {c}: {df_fdc[c].abs().mean():.2f}%")

    # Low-flow magnitude-trigger diagnostics, used in Section 4.6 (Decision
    # Type B: timing only, or timing and magnitude).
    if trigger_rows:
        df_trig = pd.DataFrame(trigger_rows).round(4)
        out_trig = _dir_catchmt / 'all_catchments_q95_trigger_diagnostics.csv'
        df_trig.to_csv(out_trig, index=False)
        log.info(f"\n Low-flow trigger diagnostics saved: {out_trig}")
        log.info(f"   sim Q95 / obs Q95: median {df_trig['sim_obs_ratio'].median():.2f}x "
                 f"(range {df_trig['sim_obs_ratio'].min():.2f}-{df_trig['sim_obs_ratio'].max():.2f}x)")
        log.info(f"   A) model-derived trigger applied to reality: flags "
                 f"{df_trig['pct_real_days_below_model_trigger'].median():.1f}% of real days "
                 f"(intended 5%) — over-warning")
        n_never = (df_trig['pct_model_days_below_obs_threshold'] == 0).sum()
        log.info(f"   B) real Q95 requirement: model predicts crossing on "
                 f"{df_trig['pct_model_days_below_obs_threshold'].median():.1f}% of days "
                 f"(should be 5%); NEVER fires in {n_never}/{len(df_trig)} catchments")
        log.info(f"   C) relative trigger: median precision "
                 f"{df_trig['relative_trigger_precision_pct'].median():.1f}%, recall "
                 f"{df_trig['relative_trigger_recall_pct'].median():.1f}%")

    plots_dir = _dir_catchmt / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    composite_fdc_plot(catchment_curves, plots_dir)

    n_ok = len(_lst_dir) - len(errors)
    log.info(f"\n --- \n Completed: {n_ok}/{len(_lst_dir)} catchments OK")
    if errors:
        log.error(f" Failed: {errors}\n --- \n")


if __name__ == "__main__":
    calculate_fdc()
