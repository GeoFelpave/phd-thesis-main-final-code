# -*- coding: utf-8 -*-
"""==============================================================================
Title          :uncertainty_bounds.py
Description    :Zone-specific discharge uncertainty interval used by the
               Chapter 5 and Chapter 6 outputs. Read from Chapter 4's
               zone_pbias_uncertainty_bounds.csv rather than hard-coded.
Author         :Luis FP Velasquez

Method (Section 3.7): the interquartile range (25th-75th percentile) of
PBIAS across the UK validation catchments assigned to each Cauca-analogue
zone, excluding Tay at Kenmore (inter-basin transfer). The bound is used as
the [Q1, Q3] interval, not as a symmetric half-IQR, and is not reported for
a zone with fewer than MIN_N_CATCHMENTS contributing catchments.
=============================================================================="""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cauca_io import ZONE_ORDER

log = logging.getLogger(__name__)

# Below this many contributing catchments an interquartile range does not
# describe a distribution and no bound is reported. Chapter 4's own producer
# (build_table_4_3.py:pbias_iqr_by_zone) warns at the same threshold.
MIN_N_CATCHMENTS = 4

NOT_COMPUTABLE = 'not computable'

# Chapter 4's output location. Passed as a CLI argument everywhere; this is
# only the documented default.
# Chapter 4's flow-duration-curve regime errors, read from its results so the
# low-flow |PBIAS| is never a hard-coded value.
DEFAULT_FDC_REGIME_PATH = ('../chapter4_uk_benchmark/results/'
                           'all_catchments_fdc_regime_errors.csv')


def low_flow_pbias(path=DEFAULT_FDC_REGIME_PATH):
    """Mean low-flow (Q90-95) PBIAS across Chapter 4's benchmark catchments.

    Returns a dict with mean/median/min/max/n, or None when the file is
    absent, so callers degrade loudly instead of printing a stale constant.
    """
    f = Path(path)
    if not f.exists():
        log.warning(f' Chapter 4 FDC regime errors not found at {path}; '
                    f'low-flow bias will be reported as not available')
        return None
    df = pd.read_csv(f)
    col = 'pbias_low_flow_Q90_95_pct'
    if col not in df.columns or df[col].dropna().empty:
        log.warning(f' {f.name} has no usable {col}')
        return None
    v = df[col].dropna()
    return {'mean': float(v.mean()), 'median': float(v.median()),
            'min': float(v.min()), 'max': float(v.max()), 'n': int(len(v))}


DEFAULT_BOUNDS_PATH = ('../chapter4_uk_benchmark/results/'
                       'zone_pbias_uncertainty_bounds.csv')

EXPECTED_COLUMNS = ['group', 'n_catchments', 'pbias_q1', 'pbias_q3',
                    'pbias_iqr', 'pbias_iqr_half_pct']


def load_zone_bounds(path=DEFAULT_BOUNDS_PATH):
    """Read Chapter 4's zone_pbias_uncertainty_bounds.csv.

    Returns {zone: bound_dict} for all three zones, always — a zone absent
    from the file (Chapter 4 omits zones with no data entirely rather than
    writing a NaN row) still gets an entry, marked not computable. Reading
    defensively matters: the file does not exist at all if analogue_group or
    pbias is missing upstream.

    Each bound dict carries:
      zone, n_catchments, q1_pct, q3_pct, iqr_pct, computable, reason, label
    """
    bounds = {z: _not_computable(z, 0, 'zone absent from the bounds file')
              for z in ZONE_ORDER}

    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        log.warning(f" uncertainty bounds file not found at {path} — every "
                    f"zone envelope will report '{NOT_COMPUTABLE}'. Chapter 4's "
                    f"build_table_4_3.py writes this file.")
        return bounds

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        log.warning(f" {path}: missing expected column(s) {missing} — every "
                    f"zone envelope will report '{NOT_COMPUTABLE}'")
        return bounds

    for _, row in df.iterrows():
        zone = str(row['group']).strip().lower()
        if zone not in bounds:
            log.warning(f" {path}: unrecognised group {zone!r}, ignored")
            continue
        n = int(row['n_catchments'])
        q1, q3 = float(row['pbias_q1']), float(row['pbias_q3'])

        if n < MIN_N_CATCHMENTS:
            bounds[zone] = _not_computable(
                zone, n,
                f'PBIAS IQR over n={n} catchment(s) does not describe a '
                f'distribution (minimum {MIN_N_CATCHMENTS})')
            log.warning(
                f" zone '{zone}': n={n} contributing catchment(s) — no "
                f"uncertainty bound reported. Chapter 4 currently has SHETRAN "
                f"output for 9 of 20 UK catchments; this resolves when the "
                f"remaining 11 are run.")
            continue

        bounds[zone] = {
            'zone': zone,
            'n_catchments': n,
            'q1_pct': q1,
            'q3_pct': q3,
            'iqr_pct': float(row['pbias_iqr']),
            'computable': True,
            'reason': None,
            'label': f'{q1:+.2f}% to {q3:+.2f}% (PBIAS IQR, n={n})',
        }
        log.info(f"   zone '{zone}': PBIAS IQR {q1:+.2f}% to {q3:+.2f}% "
                 f"(n={n})")
    return bounds


def _not_computable(zone, n, reason):
    return {'zone': zone, 'n_catchments': n, 'q1_pct': np.nan,
            'q3_pct': np.nan, 'iqr_pct': np.nan, 'computable': False,
            'reason': reason, 'label': f'{NOT_COMPUTABLE} (n={n})'}


def bound_for_zone(bounds, zone):
    """The bound dict for a zone, or a not-computable stub for None/unknown."""
    if zone is None:
        return _not_computable('unknown', 0, 'subzone has no zone assignment')
    return bounds.get(zone,
                      _not_computable(zone, 0, 'zone absent from the bounds file'))


def bound_columns(bounds, zone, prefix='uncertainty'):
    """Flat columns to attach to any per-subzone or per-zone output table, so
    the envelope travels with the number as data rather than as prose.
    """
    b = bound_for_zone(bounds, zone)
    return {
        f'{prefix}_q1_pct': b['q1_pct'],
        f'{prefix}_q3_pct': b['q3_pct'],
        f'{prefix}_n_catchments': b['n_catchments'],
        f'{prefix}_computable': b['computable'],
        f'{prefix}_label': b['label'],
    }


def apply_interval(value, bounds, zone):
    """Translate a modelled value into its (low, high) uncertainty interval.

    PBIAS is defined as 100*(sim-obs)/obs, so a PBIAS of q means the observed
    value implied by a simulated value is sim/(1+q/100). The interval returned
    is therefore the range of observed values consistent with `value`, which
    is the direction Chapter 5 needs: "the true value lies within this range".

    Returns (nan, nan) when the zone's bound is not computable, so callers
    propagate the gap rather than silently falling back to a point estimate.
    """
    b = bound_for_zone(bounds, zone)
    if not b['computable'] or value is None or not np.isfinite(value):
        return (np.nan, np.nan)
    implied = [value / (1.0 + q / 100.0) for q in (b['q1_pct'], b['q3_pct'])]
    return (min(implied), max(implied))


def rank_stability(df, value_column, zone_column, bounds,
                   id_column='szh', n_draws=200, random_state=0):
    """Does the ranking survive each zone's uncertainty bound?

    Section 5.3's evidence line 4 and Section 5.4's cross-check. Each unit's
    value is perturbed by a PBIAS drawn uniformly from its own zone's
    [Q1, Q3] interval, repeatedly, and the resulting rankings are compared
    against the unperturbed one.

    Units whose zone has no computable bound are not perturbed; they are
    counted and reported separately.

    Returns a dict with the baseline ranking, mean Spearman rho across draws,
    top-n stability, and the counts of perturbed vs unperturbed units.
    """
    from scipy.stats import spearmanr

    work = df[[id_column, value_column, zone_column]].dropna(
        subset=[value_column]).copy()
    n_units = len(work)
    if n_units < 2:
        log.warning(f" rank_stability: only {n_units} unit(s) with a "
                    f"{value_column} value — ranking is undefined")
        return {'n_units': n_units, 'testable': False,
                'reason': f'fewer than 2 units with {value_column}'}

    intervals, n_perturbed = [], 0
    for zone in work[zone_column]:
        b = bound_for_zone(bounds, zone)
        if b['computable']:
            intervals.append((b['q1_pct'], b['q3_pct']))
            n_perturbed += 1
        else:
            intervals.append((0.0, 0.0))

    baseline = work[value_column].rank(ascending=False, method='average')

    if n_perturbed == 0:
        log.warning(
            f" rank_stability: no unit has a computable zone bound, so no "
            f"perturbation was applied. The stability result below is "
            f"vacuous — it reports the unperturbed ranking against itself.")
        return {
            'n_units': n_units, 'n_perturbed': 0,
            'n_unperturbed': n_units, 'testable': False,
            'reason': 'no zone with a computable uncertainty bound',
            'baseline_order': work.sort_values(value_column, ascending=False)[id_column].tolist(),
            'mean_spearman_rho': np.nan,
            'top3_stability_pct': np.nan,
        }

    rng = np.random.default_rng(random_state)
    values = work[value_column].to_numpy(dtype=float)
    lows = np.array([lo for lo, _ in intervals])
    highs = np.array([hi for _, hi in intervals])

    rhos, top_n = [], min(3, n_units)
    baseline_top = set(work.nlargest(top_n, value_column)[id_column])
    top_hits = 0
    for _ in range(n_draws):
        pbias = rng.uniform(lows, highs)
        perturbed = values / (1.0 + pbias / 100.0)
        rho = spearmanr(values, perturbed).statistic
        if np.isfinite(rho):
            rhos.append(rho)
        drawn = work.assign(_p=perturbed)
        if set(drawn.nlargest(top_n, '_p')[id_column]) == baseline_top:
            top_hits += 1

    return {
        'n_units': n_units,
        'n_perturbed': n_perturbed,
        'n_unperturbed': n_units - n_perturbed,
        'testable': True,
        'reason': None,
        'n_draws': n_draws,
        'baseline_order': work.sort_values(value_column, ascending=False)[id_column].tolist(),
        'mean_spearman_rho': float(np.mean(rhos)) if rhos else np.nan,
        'min_spearman_rho': float(np.min(rhos)) if rhos else np.nan,
        f'top{top_n}_stability_pct': 100.0 * top_hits / n_draws,
    }


def noise_floor_pct_per_decade(bounds, zone, n_years):
    """Smallest trend distinguishable from the zone's uncertainty envelope.

    Section 5.5 needs a reportable minimum detectable trend. Derived from the
    zone's own interval width spread over the record: a trend whose total
    change across the record is smaller than the envelope width cannot be
    separated from it. Returns NaN where the bound is not computable.
    """
    b = bound_for_zone(bounds, zone)
    if not b['computable'] or not n_years:
        return np.nan
    width_pct = abs(b['q3_pct'] - b['q1_pct'])
    return width_pct / (n_years / 10.0)
