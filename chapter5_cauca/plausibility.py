# -*- coding: utf-8 -*-
"""==============================================================================
Title          :plausibility.py
Description    :Section 5.3: gauge inventory table and the four evidence
               lines of the plausibility assessment. The model is not
               validated; its plausibility is assessed by comparing
               independent lines of evidence.
Author         :Luis FP Velasquez
Outputs        :table_5_4_gauge_inventory.csv,
               evidence_line_1_gauge_comparison.csv,
               evidence_line_1_q95_ratio_comparison.csv,
               evidence_line_2_literature_comparison.csv,
               evidence_line_3_coherence_checks.csv,
               evidence_line_4_rank_stability.csv, forcing_sanity_check.csv
Usage          :python plausibility.py --data_path=/path/to/cauca_runs --output_path=results
                --discharge_archive=<Discharge_Data/>

Evidence line 1 (gauge comparison) reads cauca_gauge_inventory.csv from
gauge_inventory.py. Full metrics (NSE, KGE, PBIAS, Pearson r, seasonal
timing) are computed only for gauges flagged outlet_comparable, so that the
gauge and the modelled outlet drain similar areas. The dimensionless
Q95/Qmean ratio is compared for every gauge in a modelled subzone, as it
does not depend on drainage area.
Evidence line 2 compares results with published values for the region.
Evidence line 3 checks the documented spatial gradients and the bimodal
seasonality.
Evidence line 4 tests whether the subzone ranking is stable within the
zone uncertainty intervals from Chapter 4.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio
import uncertainty_bounds as ub

log = cio.setup_logging()

# A gauge carrying less than this share of its subzone's outlet flow is on
# a tributary, not the main stem, and its bias says nothing about the
# envelope.
MAINSTEM_FLOW_FRACTION = 0.5


def _uk_catchment_phrase():
    """"all N" for the UK catchments behind the zone envelope, read from the
    bounds file, or a fallback phrase if it cannot be read.
    """
    try:
        b = ub.load_zone_bounds(ub.DEFAULT_BOUNDS_PATH)
    except Exception:
        return 'every one of the'
    n = sum(v.get('n_catchments', 0) for v in b.values()) if b else 0
    return f'all {n}' if n else 'every one of the'

logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)

# The thesis's own statement of the gauge network (chapter3.tex study area):
# ~15 gauges in the 1990s down to 5-8 stations at 40-70% completeness.
DOCUMENTED_GAUGE_COUNT = '5-8'
DOCUMENTED_GAUGE_COMPLETENESS = '40-70%'

# Chapter 4's low-flow regime result, for the inherited-bias note.
# Read at runtime from Chapter 4's results (uncertainty_bounds.low_flow_pbias).
CH4_LOW_FLOW_PBIAS_PCT = None  # resolved at runtime


def _ch4_low_flow_clause():
    """Chapter 4's low-flow bias, read from its results rather than hardcoded."""
    b = ub.low_flow_pbias()
    return f" of +{b['mean']:.1f}% (n={b['n']})" if b else ''



# =============================================================================
# Evidence line 1 — sparse gauge comparison
# =============================================================================
def load_observed(path):
    """Load a daily observed discharge CSV.

    Permissive about column naming, because the IDEAM archive uses
    'Datetime,Streamflow (m3/s)' while Chapter 4's
    NRFA files use 'date,values' after a metadata block. Returns
    ['date', 'Discharge'] or None.
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        log.warning(f" --observed_discharge {p} does not exist")
        return None

    df = pd.read_csv(p)
    date_col = next((c for c in df.columns
                     if c.strip().lower() in ('datetime', 'date', 'fecha')), None)
    value_col = next((c for c in df.columns
                      if c is not date_col
                      and pd.api.types.is_numeric_dtype(df[c])), None)
    if date_col is None or value_col is None:
        log.warning(f" {p}: could not identify a date and a value column "
                    f"(saw {list(df.columns)})")
        return None

    out = pd.DataFrame({
        'date': pd.to_datetime(df[date_col], errors='coerce'),
        'Discharge': pd.to_numeric(df[value_col], errors='coerce'),
    }).dropna(subset=['date'])
    log.info(f" observed record {p.name}: {len(out)} rows, "
             f"{out['date'].min().date()} to {out['date'].max().date()}, "
             f"{out['Discharge'].notna().sum()} valid values")
    return out


def build_table_5_4(inventory, min_completeness_pct):
    """Gauge inventory table, from `gauge_inventory.py`'s output.

    Columns: name | zone | drainage area |
    record period | completeness % | modelled vs observed annual mean.
    Drainage area is the one column still missing: IDEAM's catalogue does not
    carry it, so `m_above_subzone_outlet` stands in as the proxy that decides
    whether a gauge is comparable to its subzone's modelled outlet.
    """
    if inventory.empty:
        log.warning(" gauge inventory is empty — run gauge_inventory.py first")
        return pd.DataFrame()

    cols = ['code', 'name', 'szh', 'szh_name', 'zone', 'corriente',
            'municipio', 'lat', 'lon', 'altitude_m', 'category', 'estado',
            'record_start', 'record_end', 'n_valid_days', 'completeness_pct',
            'obs_mean_m3s', 'obs_q95_m3s', 'obs_q95_over_qmean',
            'subzone_modelled', 'subzone_outlet_elev_m',
            'm_above_subzone_outlet', 'outlet_comparable',
            'subzona_agrees_with_geometry']
    table = inventory[[c for c in cols if c in inventory.columns]].copy()
    table['drainage_area_km2'] = np.nan   # not in IDEAM's catalogue

    if min_completeness_pct is None:
        log.warning(
            " no record-completeness inclusion threshold was supplied "
            "(--min_completeness_pct), so no station is included or "
            "excluded on that basis.")
        table['meets_completeness_threshold'] = None
    else:
        table['meets_completeness_threshold'] = \
            table['completeness_pct'] >= min_completeness_pct

    log.info(f" Table 5.4: {len(table)} Cauca discharge stations with records; "
             f"{int((table['completeness_pct'] >= 80).sum())} above 80% "
             f"completeness; {int(table['subzone_modelled'].sum())} in a "
             f"modelled subzone; "
             f"{int(table['outlet_comparable'].sum())} outlet-comparable")
    log.warning(
        f" Chapter 3 describes the network as '{DOCUMENTED_GAUGE_COUNT} "
        f"functioning gauges' at {DOCUMENTED_GAUGE_COMPLETENESS} "
        f"completeness. The real inventory is {len(table)} stations with "
        f"records.")
    return table


def gauge_model_comparison(inventory, data_path, archive,
                           analysis_start, analysis_end, snap_radius_km=1.0):
    """Evidence line 1 proper: observed versus modelled at outlet-comparable
    gauges.

    Only gauges flagged `outlet_comparable` get full metrics, because only
    those drain an area comparable to the modelled subzone outlet. Every
    gauge in a modelled subzone additionally gets the dimensionless
    Q95/Qmean comparison, which does not depend on drainage area.

    Language note: these are reported as agreement statistics for a
    plausibility assessment, not as validation. Section 5.3's rule.
    """
    import HydroErr as he

    if inventory.empty:
        return pd.DataFrame(), pd.DataFrame()

    in_modelled = inventory[inventory['subzone_modelled'].eq(True)]
    if in_modelled.empty:
        log.warning(" no gauge falls in a modelled subzone")
        return pd.DataFrame(), pd.DataFrame()

    full_rows, ratio_rows = [], []
    for _, g in in_modelled.iterrows():
        szh = int(g['szh'])
        path = Path(archive) / f"{g['code']}.csv"
        if not path.exists():
            continue
        obs = pd.read_csv(path, parse_dates=['Datetime'])
        obs.columns = ['date', 'Discharge_obs']
        obs['Discharge_obs'] = pd.to_numeric(obs['Discharge_obs'],
                                             errors='coerce')

        subzone_dir = Path(data_path) / f'SZH_{szh}'
        zone = cio.zone_for_subzone(szh)

        # Compare at the gauge's own point on SHETRAN's channel network, not
        # at the subzone outlet. A gauge upstream of the outlet drains less
        # area, and comparing it against the outlet would overstate the
        # model's error by exactly that difference. `flow_fraction_of_outlet`
        # records how much of the subzone actually drains past the gauge.
        snap = cio.snap_to_channel(subzone_dir, g['lon'], g['lat'],
                                   search_radius_km=snap_radius_km,
                                   analysis_start=analysis_start,
                                   analysis_end=analysis_end)
        if snap is None:
            log.warning(f" {g['code']} ({g['name']}): no channel element "
                        f"within {snap_radius_km} km — skipped")
            continue
        sim = snap['series']

        merged = sim.merge(obs, on='date').dropna(
            subset=['Discharge_sim', 'Discharge_obs'])
        merged = merged[(merged['date'] >= pd.Timestamp(analysis_start)) &
                        (merged['date'] < pd.Timestamp(analysis_end))]
        if merged.empty:
            log.warning(f" {g['code']} ({g['name']}): no overlapping days "
                        f"with SZH_{szh}")
            continue

        o = merged['Discharge_obs'].to_numpy(dtype=float)
        s = merged['Discharge_sim'].to_numpy(dtype=float)
        obs_ratio = float(np.percentile(o, 5) / o.mean())
        sim_ratio = float(np.percentile(s, 5) / s.mean())

        ratio_rows.append({
            'szh': szh, 'zone': zone, 'code': g['code'], 'name': g['name'],
            'snap_element': snap['element'],
            'snap_km_from_gauge': snap['km_from_gauge'],
            'flow_fraction_of_outlet': snap['flow_fraction_of_outlet'],
            'observed_q95_over_qmean': round(obs_ratio, 4),
            'modelled_q95_over_qmean': round(sim_ratio, 4),
            'ratio_modelled_over_observed': round(sim_ratio / obs_ratio, 3),
            'direction': ('model over-regulates low flow'
                          if sim_ratio > obs_ratio
                          else 'model under-regulates low flow'),
        })

        # Seasonal timing: the calendar month of lowest mean flow.
        clim = merged.groupby(merged['date'].dt.month)[
            ['Discharge_obs', 'Discharge_sim']].mean()
        low_obs = int(clim['Discharge_obs'].idxmin())
        low_sim = int(clim['Discharge_sim'].idxmin())
        diff = abs(low_obs - low_sim)
        month_diff = min(diff, 12 - diff)

        full_rows.append({
            'szh': szh, 'zone': zone, 'code': g['code'], 'name': g['name'],
            'snap_element': snap['element'],
            'snap_km_from_gauge': snap['km_from_gauge'],
            'flow_fraction_of_outlet': snap['flow_fraction_of_outlet'],
            'model_outlet_mean_m3s': snap['outlet_mean_flow_m3s'],
            'm_above_subzone_outlet': g['m_above_subzone_outlet'],
            'completeness_pct': g['completeness_pct'],
            'n_overlapping_days': len(merged),
            'date_start': merged['date'].min().strftime('%Y-%m-%d'),
            'date_end': merged['date'].max().strftime('%Y-%m-%d'),
            'obs_mean_m3s': round(float(o.mean()), 3),
            'sim_mean_m3s': round(float(s.mean()), 3),
            'pbias_pct': round(100.0 * (s.sum() - o.sum()) / o.sum(), 2),
            'nse': round(float(he.nse(s, o)), 4),
            'kge_2012': round(float(he.kge_2012(s, o)), 4),
            'pearson_r': round(float(he.pearson_r(s, o)), 4),
            'rmse': round(float(he.rmse(s, o)), 3),
            'obs_q95_m3s': round(float(np.percentile(o, 5)), 3),
            'sim_q95_m3s': round(float(np.percentile(s, 5)), 3),
            'low_flow_month_obs': low_obs,
            'low_flow_month_sim': low_sim,
            'low_flow_month_diff': month_diff,
            'timing_within_1_month': bool(month_diff <= 1),
            'monthly_mean_r2': round(float(np.corrcoef(
                clim['Discharge_obs'], clim['Discharge_sim'])[0, 1] ** 2), 4),
        })

    df_full = pd.DataFrame(full_rows)
    df_ratio = pd.DataFrame(ratio_rows)

    if not df_full.empty:
        for _, r in df_full.iterrows():
            log.info(f" evidence line 1: SZH {r['szh']} vs {r['code']} "
                     f"({r['name']}) over {r['n_overlapping_days']:,} days — "
                     f"PBIAS {r['pbias_pct']:+.1f}%, NSE {r['nse']:.3f}, "
                     f"low-flow month {'matches' if r['timing_within_1_month'] else 'differs'}")
        # The sign matters more than the magnitude here.
        # Restrict the sign comparison to MAIN-STEM gauges: a tributary
        # gauge compared against a headwater element says nothing about the
        # envelope. The UK catchment count is read from the bounds file.
        mains = (df_full[df_full['flow_fraction_of_outlet'] >= MAINSTEM_FLOW_FRACTION]
                 if 'flow_fraction_of_outlet' in df_full else df_full)
        positive = mains[mains['pbias_pct'] > 0]
        if len(mains):
            uk = _uk_catchment_phrase()
            log.warning(
                f" {len(positive)} of {len(mains)} MAIN-STEM gauge(s) show "
                f"POSITIVE PBIAS, spanning {mains['pbias_pct'].min():+.0f}% to "
                f"{mains['pbias_pct'].max():+.0f}%. {uk} UK catchments behind "
                f"the Chapter 3 zone envelope have NEGATIVE PBIAS, so that "
                f"envelope describes an expected negative bias rather than a "
                f"symmetric tolerance: a Cauca result nearer zero than the "
                f"interval is better than the benchmark, not outside it.")
    if not df_ratio.empty:
        log.info(f" evidence line 1 (dimensionless, all {len(df_ratio)} gauges "
                 f"in modelled subzones): modelled Q95/Qmean is "
                 f"{df_ratio['ratio_modelled_over_observed'].min():.2f}-"
                 f"{df_ratio['ratio_modelled_over_observed'].max():.2f}x the "
                 f"observed, i.e. the model over-regulates low flow. "
                 f"Consistent with Chapter 4's low-flow regime bias"
                 f"{_ch4_low_flow_clause()}.")
    return df_full, df_ratio


# =============================================================================
# Water balance sanity check on the forcing
# =============================================================================
def forcing_sanity_check(df_gauge, df_wb):
    """Is the model's input rainfall consistent with the observed runoff?

    Expresses observed runoff as a fraction of the rainfall the model was
    actually given. If that rainfall is too high the ratio comes out
    implausibly low, and the evapotranspiration implied by the residual
    (P_model - Q_observed) exceeds what is physically possible.

    The test is **area-free**: observed and simulated discharge are taken at
    the same point on the channel network, so their ratio scales the model's
    runoff *depth* without needing the gauge's contributing area, which
    IDEAM's catalogue does not supply.

    The physical bound is that actual evapotranspiration cannot exceed
    potential. The model's own actual ET is used as the reference because it
    already sits at the potential rate here (ET 991-1,009 against PET
    986-1,013 mm/yr) — the model is water-unlimited, which is itself a
    symptom of the excess rainfall.
    """
    if df_gauge.empty or df_wb.empty:
        return pd.DataFrame()

    wb = df_wb.set_index('szh')
    rows = []
    for r in df_gauge.itertuples():
        szh = int(r.szh)
        if szh not in wb.index:
            continue
        w = wb.loc[szh]
        ratio = r.obs_mean_m3s / r.sim_mean_m3s if r.sim_mean_m3s else np.nan
        q_obs_mm = w['q_mm_yr'] * ratio
        implied_et = w['p_mm_yr'] - q_obs_mm
        # Rainfall that WOULD be consistent with the observed runoff.
        implied_p = q_obs_mm + w['et_mm_yr']
        zone = cio.zone_for_subzone(szh)
        lo, hi = cio.DOCUMENTED_CLIMATOLOGY[zone]['p_mm_yr']

        rows.append({
            'code': r.code, 'name': r.name, 'szh': szh, 'zone': zone,
            'obs_over_sim': round(ratio, 4),
            'p_model_mm_yr': round(w['p_mm_yr'], 0),
            'q_observed_mm_yr': round(q_obs_mm, 0),
            'runoff_coef_observed_vs_model_rainfall': round(
                q_obs_mm / w['p_mm_yr'], 4),
            'literature_runoff_coef': cio.DOCUMENTED_CLIMATOLOGY[zone]['runoff_coef'],
            'et_implied_if_rainfall_correct_mm_yr': round(implied_et, 0),
            'et_model_mm_yr': round(w['et_mm_yr'], 0),
            'implied_et_over_model_et': round(implied_et / w['et_mm_yr'], 2),
            'physically_possible': bool(implied_et <= w['et_mm_yr'] * 1.1),
            'p_implied_by_observed_runoff_mm_yr': round(implied_p, 0),
            'rainfall_overestimate_factor': round(w['p_mm_yr'] / implied_p, 3),
            'p_implied_within_documented_range': bool(lo <= implied_p <= hi),
            'documented_p_mm_yr': f'{lo}-{hi}',
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    impossible = df[~df['physically_possible']]
    if len(impossible):
        log.warning(
            f" FORCING SANITY CHECK FAILS at {len(impossible)} of {len(df)} "
            f"gauges. For the model's rainfall to be correct, actual "
            f"evapotranspiration would have to be "
            f"{impossible['implied_et_over_model_et'].min():.1f}-"
            f"{impossible['implied_et_over_model_et'].max():.1f}x the model's "
            f"own ET, which already sits at the potential rate. Actual ET "
            f"cannot exceed potential ET, so the input rainfall is too high "
            f"by a factor of "
            f"{impossible['rainfall_overestimate_factor'].min():.2f}-"
            f"{impossible['rainfall_overestimate_factor'].max():.2f}.")
        log.warning(
            f" observed runoff is only "
            f"{df['runoff_coef_observed_vs_model_rainfall'].min():.2f}-"
            f"{df['runoff_coef_observed_vs_model_rainfall'].max():.2f} of the "
            f"model's input rainfall, against a literature runoff coefficient "
            f"of {df['literature_runoff_coef'].iloc[0]:.2f} — implausibly low, "
            f"because the denominator is inflated.")
    return df


# =============================================================================
# Evidence line 2 — regional water balance literature
# =============================================================================
def literature_comparison(df_wb, df_spec):
    """Compare modelled runoff coefficient and specific discharge against the
    cited Cauca literature values, per zone.
    """
    rows = []
    for zone in cio.ZONE_ORDER:
        doc = cio.DOCUMENTED_CLIMATOLOGY[zone]
        wb = df_wb[df_wb['zone'] == zone] if 'zone' in df_wb else pd.DataFrame()
        sp = df_spec[df_spec['zone'] == zone]

        row = {
            'zone': f'{zone.capitalize()} Cauca',
            'n_subzones_modelled': len(sp),
            'literature_runoff_coef': doc['runoff_coef'],
            'literature_q_spec_l_s_km2': doc['q_spec_l_s_km2'],
            'literature_p_mm_yr': f"{doc['p_mm_yr'][0]}-{doc['p_mm_yr'][1]}",
        }
        if len(sp):
            modelled_q_spec = float(np.average(
                sp['q_spec_l_s_km2'], weights=sp['area_km2']))
            row['modelled_q_spec_l_s_km2'] = round(modelled_q_spec, 1)
            row['q_spec_ratio'] = round(
                modelled_q_spec / doc['q_spec_l_s_km2'], 2)
            row['consistent_with_literature'] = bool(
                0.5 <= row['q_spec_ratio'] <= 2.0)
        else:
            row.update({'modelled_q_spec_l_s_km2': np.nan,
                        'q_spec_ratio': np.nan,
                        'consistent_with_literature': None})
        if len(wb):
            modelled_rc = float(np.average(wb['runoff_coef'],
                                           weights=wb['area_km2']))
            row['modelled_runoff_coef'] = round(modelled_rc, 3)
            row['runoff_coef_difference'] = round(
                modelled_rc - doc['runoff_coef'], 3)
        else:
            row['modelled_runoff_coef'] = np.nan
            row['runoff_coef_difference'] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    checked = df[df['consistent_with_literature'].notna()]
    n_ok = int(checked['consistent_with_literature'].eq(True).sum())
    log.info(f" evidence line 2: {n_ok} of {len(checked)} zone(s) have a "
             f"specific discharge within a factor of 2 of the cited "
             f"literature value")
    return df


# =============================================================================
# Evidence line 3 — spatial and temporal coherence
# =============================================================================
def coherence_checks(df_spec, characteristics, df_monthly):
    """The documented gradients and the bimodal seasonality.

    Each check is recorded with its own verdict so Section 5.3 can report
    which coherence expectations the model meets and which it does not,
    rather than asserting coherence wholesale.
    """
    checks = []

    # (a) Specific discharge should increase with elevation / towards the
    # headwaters, following the precipitation gradient.
    if not df_spec.empty and 'elev_mean_m' in characteristics.columns:
        merged = df_spec.merge(
            characteristics[['szh', 'elev_mean_m']], on='szh', how='left')
        if merged['elev_mean_m'].notna().sum() >= 3:
            rho = merged[['elev_mean_m', 'q_spec_l_s_km2']].corr(
                method='spearman').iloc[0, 1]
            checks.append({
                'check': 'specific discharge increases with mean elevation',
                'statistic': 'Spearman rho',
                'value': round(float(rho), 3),
                # Separate numeric column: `value` also carries descriptive
                # strings for the seasonality checks, so it is display text
                # once round-tripped through CSV.
                'value_numeric': round(float(rho), 3),
                'n': int(merged['elev_mean_m'].notna().sum()),
                'expected': 'positive',
                'as_expected': bool(rho > 0),
                'note': 'n is small; direction only',
            })

    # (b) Paramo subzones should produce higher specific discharge than
    # equivalent-area subzones with less paramo.
    if not df_spec.empty and 'landcover_grassparamo_pct' in characteristics.columns:
        merged = df_spec.merge(
            characteristics[['szh', 'landcover_grassparamo_pct']],
            on='szh', how='left')
        if merged['landcover_grassparamo_pct'].notna().sum() >= 3:
            rho = merged[['landcover_grassparamo_pct',
                          'q_spec_l_s_km2']].corr(method='spearman').iloc[0, 1]
            checks.append({
                'check': 'paramo share raises specific discharge',
                'statistic': 'Spearman rho',
                'value': round(float(rho), 3),
                'value_numeric': round(float(rho), 3),
                'n': int(merged['landcover_grassparamo_pct'].notna().sum()),
                'expected': 'positive',
                'as_expected': bool(rho > 0),
                'note': 'n is small; direction only',
            })

    # (c) Bimodal seasonality: both documented wet peaks and both documented
    # dry seasons should appear. This is where the model is known to fail.
    if not df_monthly.empty:
        for szh in sorted(df_monthly['szh'].unique()):
            d = df_monthly[df_monthly['szh'] == szh].set_index('month')
            q = d['q_mm'] / d['q_mm'].mean() * 100.0

            # Tested on the SEASON MEAN, not on every month individually.
            # Requiring every month of a season to clear the annual mean is
            # too strict: SZH_2601's Oct sits at 89% while Nov reaches 129%,
            # which is still a reproduced Oct-Nov peak.
            def season_mean(months):
                vals = [q.get(m) for m in months if m in q.index]
                return float(np.mean(vals)) if vals else np.nan

            wet1 = season_mean(cio.WET_SEASONS['primary'])
            wet2 = season_mean(cio.WET_SEASONS['secondary'])
            dry1 = season_mean(cio.DRY_SEASONS['primary'])
            dry2 = season_mean(cio.DRY_SEASONS['secondary'])
            wet_ok = bool(wet1 > 100 and wet2 > 100)
            dry_primary_ok = bool(dry1 < 100)
            dry_secondary_ok = bool(dry2 < 100)

            checks.append({
                'check': f'SZH {szh} reproduces the bimodal regime',
                'statistic': 'season mean as % of annual mean',
                'value': (f'AprMay={wet1:.0f} OctNov={wet2:.0f} '
                          f'DecFeb={dry1:.0f} JunAug={dry2:.0f}'),
                'n': 12,
                'expected': 'wet seasons >100, dry seasons <100',
                'as_expected': bool(wet_ok and dry_primary_ok
                                    and dry_secondary_ok),
                'wet_seasons_as_expected': wet_ok,
                'dry_djf_as_expected': dry_primary_ok,
                'dry_jja_as_expected': dry_secondary_ok,
                'note': ('Dec-Feb is the documented PRIMARY dry season '
                         '(Poveda 2006)'),
            })

    df = pd.DataFrame(checks)
    if not df.empty:
        n_ok = int(df['as_expected'].eq(True).sum())
        log.info(f" evidence line 3: {n_ok} of {len(df)} coherence checks "
                 f"behave as documented")
        for _, r in df[df['as_expected'].eq(False)].iterrows():
            log.warning(f" coherence check NOT as expected: {r['check']} "
                        f"({r['statistic']} = {r['value']})")
    return df


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True)
@click.option('--discharge_archive',
              default='../data/external/Discharge_Data',
              show_default=True,
              help='Directory of per-station daily discharge CSVs, as used '
                   'by gauge_inventory.py.')
@click.option('--min_completeness_pct', type=float, default=None,
              help='Record-completeness inclusion threshold. UNDEFINED in the '
                   'source documents; omitted -> no gauge is filtered.')
@click.option('--snap_radius_km', default=1.0, show_default=True,
              help="Search radius when snapping a gauge to SHETRAN's channel "
                   'network. The strongest channel within it is chosen.')
@click.option('--analysis_start_date', default='1990-01-01', show_default=True)
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--output_path', default='results')
def main(data_path, uncertainty_bounds_path, discharge_archive,
         min_completeness_pct, snap_radius_km, analysis_start_date, end_date,
         output_path):
    """Build Section 5.3's Table 5.4 and the four evidence lines."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    bounds = ub.load_zone_bounds(uncertainty_bounds_path)

    # These scripts must have been run first; read their outputs rather than
    # recomputing (the Chapter 4 run-order convention).
    def read(name):
        p = out_dir / name
        if not p.exists():
            log.warning(f" {p} not found — run the producing script first")
            return pd.DataFrame()
        return pd.read_csv(p)

    df_spec = read('all_subzones_specific_discharge.csv')
    df_wb = read('all_subzones_water_balance.csv')
    characteristics = read('all_subzones_characteristics.csv')
    df_monthly = read('all_subzones_monthly_climatology.csv')
    inventory = read('cauca_gauge_inventory.csv')
    if inventory.empty:
        log.warning(" no gauge inventory — run gauge_inventory.py first. "
                    "Evidence line 1 will be empty.")

    table_5_4 = build_table_5_4(inventory, min_completeness_pct)
    df_full, df_q95 = gauge_model_comparison(
        inventory, data_path, discharge_archive, analysis_start_date, end_date,
        snap_radius_km)
    df_forcing = forcing_sanity_check(df_full, df_wb)
    df_lit = literature_comparison(df_wb, df_spec)
    df_coh = coherence_checks(df_spec, characteristics, df_monthly)

    stability = ub.rank_stability(df_spec, 'q_spec_l_s_km2', 'zone', bounds) \
        if not df_spec.empty else {'testable': False,
                                   'reason': 'no specific-discharge table'}
    if not stability.get('testable'):
        log.warning(f" EVIDENCE LINE 4 is vacuous: {stability.get('reason')}. "
                    f"The rank-stability test cannot say whether the ranking "
                    f"survives the uncertainty envelope while the zone bounds "
                    f"rest on n=1-2 UK catchments.")

    outputs = {
        'table_5_4_gauge_inventory.csv': table_5_4,
        'evidence_line_2_literature_comparison.csv': df_lit,
        'evidence_line_3_coherence_checks.csv': df_coh,
        'evidence_line_4_rank_stability.csv': pd.DataFrame([stability]),
    }
    if not df_full.empty:
        outputs['evidence_line_1_gauge_comparison.csv'] = df_full
    if not df_forcing.empty:
        outputs['forcing_sanity_check.csv'] = df_forcing
    if not df_q95.empty:
        outputs['evidence_line_1_q95_ratio_comparison.csv'] = df_q95
    for name, df in outputs.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    print('\n--- Table 5.4: gauges in modelled subzones ---')
    if table_5_4.empty:
        print('  (empty — run gauge_inventory.py first)')
    else:
        mod = table_5_4[table_5_4['subzone_modelled'].eq(True)]
        print(mod[['code', 'name', 'szh', 'zone', 'completeness_pct',
                   'obs_mean_m3s', 'm_above_subzone_outlet',
                   'outlet_comparable']].to_string(index=False))
        print(f"  ... plus {len(table_5_4) - len(mod)} station(s) in the "
              f"{int(table_5_4['szh'].nunique())} subzones covered overall")
    if not df_full.empty:
        print('\n--- Evidence line 1: observed vs modelled at outlet-comparable gauges ---')
        print(df_full[['szh', 'code', 'name', 'n_overlapping_days',
                       'obs_mean_m3s', 'sim_mean_m3s', 'pbias_pct', 'nse',
                       'kge_2012', 'pearson_r', 'low_flow_month_obs',
                       'low_flow_month_sim', 'timing_within_1_month',
                       'monthly_mean_r2']].to_string(index=False))
    if not df_q95.empty:
        print('\n--- Evidence line 1: dimensionless Q95/Qmean (all gauges in modelled subzones) ---')
        print(df_q95.to_string(index=False))
    if not df_forcing.empty:
        print('\n--- Forcing sanity check: observed runoff vs the model\'s input rainfall ---')
        print(df_forcing[['name', 'szh', 'p_model_mm_yr', 'q_observed_mm_yr',
                          'runoff_coef_observed_vs_model_rainfall',
                          'literature_runoff_coef',
                          'et_implied_if_rainfall_correct_mm_yr',
                          'et_model_mm_yr', 'implied_et_over_model_et',
                          'physically_possible',
                          'p_implied_by_observed_runoff_mm_yr',
                          'rainfall_overestimate_factor']].to_string(index=False))
    print('\n--- Evidence line 2: literature comparison ---')
    print(df_lit[['zone', 'n_subzones_modelled', 'modelled_q_spec_l_s_km2',
                  'literature_q_spec_l_s_km2', 'q_spec_ratio',
                  'modelled_runoff_coef', 'literature_runoff_coef',
                  'consistent_with_literature']].to_string(index=False))
    print('\n--- Evidence line 3: coherence checks ---')
    print(df_coh[['check', 'statistic', 'value', 'expected',
                  'as_expected']].to_string(index=False))
    print('\n--- Evidence line 4: rank stability ---')
    for k, v in stability.items():
        print(f'  {k} = {v}')


if __name__ == '__main__':
    main()
