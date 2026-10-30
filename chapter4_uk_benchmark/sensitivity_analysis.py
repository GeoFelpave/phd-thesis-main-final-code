# -*- coding: utf-8 -*-
"""==============================================================================
Title          :sensitivity_analysis.py
Description    :Reads the finished perturbation runs set up by
               build_sensitivity_runs.py, computes the change in NSE
               against the unperturbed baseline, and draws the tornado
               diagram. Section 4.5.
Author         :Luis FP Velasquez
Outputs        :all_catchments_sensitivity.csv, figure_4_27_tornado_<id>.png
Usage          :python sensitivity_analysis.py
                --runs_path='/path/to/sensitivity_runs'
                --baseline_path='/path/to/catchments'
                --nrfa_path='/path/to/nrfa/data/'

Only reads run output; it does not run SHETRAN.

The baseline NSE is recomputed from each catchment's original run with the
same code as the perturbed runs, rather than read from
all_catchments_performance_stats.csv, so both go through identical
alignment and warm-up handling.

Runs that have not finished are listed as missing. A catchment's tornado
diagram is drawn only when all of its runs are complete.
=============================================================================="""
import logging
import click
from pathlib import Path
from datetime import datetime as dt
import numpy as np
import pandas as pd
import HydroErr as he

from bokeh.io import export_png
from bokeh.plotting import figure
from bokeh.models import ColumnDataSource, Span
from bokeh.layouts import column as bk_column

from shetran_performance_analysis_new import (
    setup_logging, load_aligned_discharge, pbias,
)
from calculate_bfi import bfi_from_series
from calculate_fdc import regime_errors
from plot_style import (PALETTE_BLUE_MEDIUM, PALETTE_ORANGE, COLOUR_THIRD,
                        style_figure, figure_with_stats, EXPORT_SCALE_FACTOR)

log = setup_logging()

PARAM_LABELS = {
    'ksat':    'Soil Ksat',
    'manning': "Channel Manning's n",
    'lai':     'Leaf area index',
    'canopy':  'Canopy storage capacity',
}


#############################################################
# FUNCTIONS
#############################################################
def run_metrics(run_dir, catchment_id, nrfa_path, start, end, warmup_cutoff):
    """Metrics for one run folder, against observed discharge.

    Reports the baseflow index and FDC regime errors alongside NSE, not just
    NSE. A tornado diagram ranks parameters by their effect on aggregate fit,
    but Section 4.4 established that the model's defining problem is a
    *structural* one — excess routing to baseflow — and the question that
    actually matters is whether any parameter moves that. NSE alone cannot
    answer it, and can actively mislead: a perturbation that improves NSE by
    flattening peaks may simultaneously worsen the low-flow bias that
    Chapter 6's indices depend on.
    """
    _, df = load_aligned_discharge(
        run_dir, nrfa_path, start, end,
        analysis_start_date=warmup_cutoff, catchment_id=catchment_id,
    )
    if len(df) < 10:
        raise ValueError(f"Only {len(df)} overlapping days after alignment.")
    sim = df['Discharge_sim'].to_numpy()
    obs = df['Discharge_obs'].to_numpy()
    bfi_obs, bfi_sim = bfi_from_series(obs), bfi_from_series(sim)
    regime = regime_errors(obs, sim)
    return {'nse': he.nse(sim, obs), 'kge': he.kge_2012(sim, obs),
            'pbias': pbias(sim, obs), 'n_days': len(df),
            'bfi_sim': bfi_sim, 'bfi_overestimate': bfi_sim - bfi_obs,
            'pbias_high_flow': regime['high_flow_Q5_10'],
            'pbias_low_flow': regime['low_flow_Q90_95']}


def tornado_plot(df_catch, catchment_id, baseline_nse, output_path):
    """Figure 4.27: one tornado diagram per catchment.

    Bars run from the baseline NSE, so bar length reads directly as the
    damage (or benefit) the perturbation did. Parameters are ordered by
    largest absolute effect at the top, which is what makes a tornado a
    tornado -- do not sort alphabetically.
    """
    order = (df_catch.groupby('parameter')['abs_delta_nse'].max()
             .sort_values(ascending=True).index.tolist())  # bokeh y: bottom-up
    labels = [PARAM_LABELS.get(p, p) for p in order]

    p = figure(
        y_range=labels, width=760, height=90 + 70 * len(order),
        title=f'Parameter sensitivity — {catchment_id}',
        x_axis_label='Change in NSE from unperturbed baseline',
        y_axis_label=None, toolbar_location=None,
    )
    style_figure(p)

    for direction, colour, offset in (('p', PALETTE_ORANGE, 0.17),
                                      ('m', PALETTE_BLUE_MEDIUM, -0.17)):
        sub = df_catch[df_catch['direction'] == direction].set_index('parameter')
        src = ColumnDataSource(dict(
            y=[(lbl, offset) for lbl in labels],
            right=[sub['delta_nse'].get(prm, np.nan) for prm in order],
        ))
        # The sign already says increase/decrease -- don't repeat it in words.
        # Magnitude is read from the data rather than hardcoded, since the
        # perturbation size is a CLI option in build_sensitivity_runs.py.
        pct = abs(sub['magnitude_pct'].iloc[0]) if len(sub) else 30
        p.hbar(y='y', right='right', left=0, height=0.3, source=src,
               fill_color=colour, line_color=COLOUR_THIRD, line_width=0.5,
               legend_label=f"{'+' if direction == 'p' else chr(0x2212)}{pct:g}%")

    p.add_layout(Span(location=0, dimension='height',
                      line_color=COLOUR_THIRD, line_width=1.5))
    p.legend.location = 'bottom_right'
    p.legend.background_fill_alpha = 0.7

    stats = [('Baseline NSE', f"{baseline_nse:.3f}"),
             ('Max |ΔNSE|', f"{df_catch['abs_delta_nse'].max():.3f}")]
    out_file = str(Path(output_path) /
                   f'figure_4_27_tornado_{catchment_id}.png')
    export_png(figure_with_stats(p, stats), filename=out_file,
               scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {out_file}")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("sensitivity analysis")
@click.option("--runs_path", default=None, required=True,
              help="Folder holding the generated run folders + manifest")
@click.option("--baseline_path", default=None, required=True,
              help="Folder holding the original ID_STRING_* catchment folders")
@click.option("--nrfa_path", default=None, required=True,
              help="Path to folder containing NRFA observed discharge data")
@click.option("--start_date", default='1980-01-01')
@click.option("--end_date", default='2020-12-31')
@click.option("--analysis_start_date", default='1990-01-01',
              help="Excludes model warm-up. Must match the baseline analysis.")
def sensitivity_analysis(runs_path, baseline_path, nrfa_path, start_date,
                         end_date, analysis_start_date):

    log.info("\n --- \n Parameter Sensitivity\n --- \n")

    runs_root = Path(runs_path)
    base_root = Path(baseline_path)
    start = dt.strptime(start_date, '%Y-%m-%d')
    end   = dt.strptime(end_date,   '%Y-%m-%d')
    warmup_cutoff = (dt.strptime(analysis_start_date, '%Y-%m-%d')
                     if analysis_start_date else None)

    manifest_path = runs_root / 'sensitivity_run_manifest.csv'
    if not manifest_path.is_file():
        log.error(f" No manifest at {manifest_path} — run "
                  f"build_sensitivity_runs.py first.")
        return
    manifest = pd.read_csv(manifest_path, dtype={'catchment_id': str})
    log.info(f" Manifest lists {len(manifest)} runs\n")

    # Baselines, recomputed (see module docstring).
    baselines = {}
    for catchment_id in sorted(manifest['catchment_id'].unique()):
        try:
            baselines[catchment_id] = run_metrics(
                base_root / f'ID_STRING_{catchment_id}', catchment_id,
                nrfa_path, start, end, warmup_cutoff)
            log.info(f" Baseline {catchment_id}: "
                     f"NSE {baselines[catchment_id]['nse']:.4f}")
        except Exception as e:
            log.error(f" ✗ Baseline {catchment_id}: {e}")

    rows, pending = [], []
    for _, run in manifest.iterrows():
        run_dir = runs_root / run['run_id']
        catchment_id = run['catchment_id']
        if catchment_id not in baselines:
            continue
        try:
            m = run_metrics(run_dir, catchment_id, nrfa_path, start, end,
                            warmup_cutoff)
        except Exception as e:
            pending.append((run['run_id'], str(e).split('\n')[0][:70]))
            continue
        base = baselines[catchment_id]
        rows.append({
            'run_id': run['run_id'], 'catchment_id': catchment_id,
            'parameter': run['parameter'], 'direction': run['direction'],
            'magnitude_pct': run['magnitude_pct'],
            'baseline_nse': base['nse'], 'nse': m['nse'],
            'delta_nse': m['nse'] - base['nse'],
            'abs_delta_nse': abs(m['nse'] - base['nse']),
            'baseline_pbias': base['pbias'], 'pbias': m['pbias'],
            'delta_pbias': m['pbias'] - base['pbias'],
            'delta_kge': m['kge'] - base['kge'],
            'bfi_overestimate': m['bfi_overestimate'],
            'delta_bfi_overestimate': m['bfi_overestimate'] - base['bfi_overestimate'],
            'delta_pbias_high_flow': m['pbias_high_flow'] - base['pbias_high_flow'],
            'delta_pbias_low_flow': m['pbias_low_flow'] - base['pbias_low_flow'],
            # A perturbation can improve NSE while making the low-flow bias
            # worse; flag that explicitly rather than leaving it in the data.
            'nse_improves_but_low_flow_worsens': bool(
                (m['nse'] > base['nse'])
                and (abs(m['pbias_low_flow']) > abs(base['pbias_low_flow']))),
        })

    if pending:
        log.warning(f"\n {len(pending)} run(s) not yet readable — expected "
                    f"while runs are still executing:")
        for run_id, why in pending:
            log.warning(f"   · {run_id}: {why}")

    if not rows:
        log.error("\n No completed runs to analyse yet.")
        return

    df = pd.DataFrame(rows)
    out_csv = runs_root / 'all_catchments_sensitivity.csv'
    df.round(5).to_csv(out_csv, index=False)
    log.info(f"\n Sensitivity table saved: {out_csv}")

    plots_dir = runs_root / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    for catchment_id, df_catch in df.groupby('catchment_id'):
        expected = len(manifest[manifest['catchment_id'] == catchment_id])
        if len(df_catch) < expected:
            log.warning(f" {catchment_id}: {len(df_catch)}/{expected} runs "
                        f"complete — tornado diagram deferred until all are in")
            continue
        tornado_plot(df_catch, catchment_id,
                     baselines[catchment_id]['nse'], plots_dir)

        ranked = (df_catch.groupby('parameter')['abs_delta_nse'].max()
                  .sort_values(ascending=False))
        log.info(f"\n {catchment_id} — parameters by max |ΔNSE|:")
        for prm, val in ranked.items():
            sub = df_catch[df_catch['parameter'] == prm]
            detail = ', '.join(
                f"{r.magnitude_pct:+g}% → ΔNSE {r.delta_nse:+.4f} "
                f"(ΔBFI-over {r.delta_bfi_overestimate:+.3f}, "
                f"Δlow-flow bias {r.delta_pbias_low_flow:+.1f}pp)"
                for r in sub.itertuples())
            log.info(f"   {PARAM_LABELS.get(prm, prm):<26} {val:.4f}   {detail}")
        flagged = df_catch[df_catch['nse_improves_but_low_flow_worsens']]
        for r in flagged.itertuples():
            log.warning(f"   ⚠ {r.run_id}: NSE improves ({r.delta_nse:+.4f}) but the "
                        f"low-flow bias worsens ({r.delta_pbias_low_flow:+.1f}pp) — "
                        f"optimising aggregate fit degrades the signature Chapter 6 needs")
        log.info(f"\n   → Tier B parameters for this design would be: "
                 f"{list(ranked.index[:2])}")

    log.info(f"\n --- \n {len(df)}/{len(manifest)} runs harvested")


if __name__ == "__main__":
    sensitivity_analysis()
