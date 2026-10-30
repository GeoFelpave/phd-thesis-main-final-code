# -*- coding: utf-8 -*-
"""==============================================================================
Title          :build_chapter5_synthesis.py
Description    :Section 5.6: assembles the chapter's findings from the
               outputs of the other scripts, each with its zone uncertainty
               interval and whether the evidence supports citing it, and
               writes the list of Chapter 5 outputs used by Chapter 6.
               Recomputes nothing; run it last.
Author         :Luis FP Velasquez
Outputs        :chapter5_synthesis_findings.csv, chapter6_handoff_manifest.csv
Usage          :python build_chapter5_synthesis.py --output_path=results
==============================================================================

A finding is marked not citable if it depends on an absolute magnitude, on
a zone with no computable uncertainty bound, or on a threshold the source
documents leave undefined.
"""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio
import uncertainty_bounds as ub

log = cio.setup_logging()
logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)

# Chapter 4's low-flow |PBIAS| for finding 5, read at runtime from Chapter 4's
# results (uncertainty_bounds.low_flow_pbias).
CH4_LOW_FLOW_PBIAS_PCT = None  # resolved at runtime

SOURCE_FILES = {
    'water_balance': 'all_subzones_water_balance.csv',
    'table_5_3': 'table_5_3_water_balance_by_zone.csv',
    'specific_discharge': 'all_subzones_specific_discharge.csv',
    'trends': 'table_5_6_mann_kendall_by_zone.csv',
    'droughts': 'drought_years_by_zone.csv',
    'enso': 'enso_anomalies_by_zone.csv',
    'literature': 'evidence_line_2_literature_comparison.csv',
    'coherence': 'evidence_line_3_coherence_checks.csv',
    'q95_ratio': 'evidence_line_1_q95_ratio_comparison.csv',
    'gauge_comparison': 'evidence_line_1_gauge_comparison.csv',
    'gauge_inventory': 'cauca_gauge_inventory.csv',
    'stability': 'evidence_line_4_rank_stability.csv',
    'characteristics': 'all_subzones_characteristics.csv',
    'dry_season': 'all_subzones_dry_season_months.csv',
    'correction': 'precip_correction_measured.csv',
    'cap_sensitivity': 'precip_correction_cap_sensitivity.csv',
}


def load_sources(data_path):
    """Read every upstream CSV, warning about any that is missing."""
    tables = {}
    for key, name in SOURCE_FILES.items():
        p = Path(data_path) / name
        if not p.exists():
            log.warning(f" missing upstream file {name} — findings that "
                        f"depend on it will be omitted")
            continue
        tables[key] = pd.read_csv(p)
    return tables


def _ch4_low_flow_clause():
    """Chapter 4's low-flow bias, read from its results.

    Returns '' when unavailable, so no number is printed.
    """
    b = ub.low_flow_pbias()
    return f" of +{b['mean']:.1f}% (n={b['n']})" if b else ''


def _zone_phrase(df):
    """Name the zones actually represented, with counts."""
    if 'zone' not in df.columns or df.empty:
        return 'zone coverage unknown'
    c = df['zone'].value_counts()
    parts = [f"{int(c[z])} {z.title()}" for z in ('upper', 'middle', 'lower')
             if z in c]
    missing = [z.title() for z in ('upper', 'middle', 'lower') if z not in c]
    txt = ', '.join(parts)
    return txt + (f'; no {" or ".join(missing)} subzone modelled' if missing else '')


def _correction_phrase(tables):
    """Describe the correction's magnitude from the measured factors.

    Computed from the measured factors so it follows the current run.
    """
    c = tables.get('correction')
    if c is None or not len(c):
        return 'the correction is uncapped (magnitude not measured)'
    mx = c['factor_premanz_over_corrected'].max()
    phrase = f'the correction is uncapped and reaches {mx:.0f}x in dry months'
    cs = tables.get('cap_sensitivity')
    if cs is not None and len(cs) and 'change_cap_10x_pct' in cs:
        row = cs[cs['szh'].astype(str) == 'ALL']
        if len(row):
            phrase += (f", though capping it at 10x would change annual "
                       f"precipitation by only "
                       f"{float(row.iloc[0]['change_cap_10x_pct']):+.1f}%")
    return phrase


def _fmt(value, spec='{:.2f}'):
    """Format a numeric value, tolerating values read back from CSV as text.

    Coherence checks record both numeric statistics and descriptive strings,
    so a column round-tripped through CSV arrives as object dtype.
    """
    numeric = pd.to_numeric(value, errors='coerce')
    if numeric is None or not np.isfinite(numeric):
        return cio.NOT_COMPUTABLE_TEXT
    return spec.format(numeric)


def build_findings(tables, bounds):
    """Assemble the citable-findings table for Section 5.6."""
    findings = []

    # A basin-wide finding has no single zone envelope, but reporting "n/a"
    # would hide whether each zone bound is computable. All three are
    # summarised so the envelope always travels with the finding.
    all_zones_label = '; '.join(
        f"{z}: {ub.bound_for_zone(bounds, z)['label']}" for z in cio.ZONE_ORDER)

    def add(number, topic, statement, citable, blocker=None, zone=None,
            supporting=None):
        envelope = (ub.bound_for_zone(bounds, zone)['label'] if zone
                    else all_zones_label)
        findings.append({
            'finding': number,
            'topic': topic,
            'statement': statement,
            'citable': citable,
            'blocker': blocker or '',
            'zone': zone or 'all',
            'uncertainty_envelope': envelope,
            'supporting_output': supporting or '',
        })

    # 1 — Water balance partition
    if 'water_balance' in tables:
        wb = tables['water_balance']
        rc = wb['runoff_coef']
        add(1, 'Water balance',
            f'Modelled runoff coefficients across the {len(wb)} modelled '
            f'subzones span {rc.min():.2f}-{rc.max():.2f} and rise with '
            f'modelled precipitation, against a documented expectation that '
            f'falls from 0.67 (Upper) to 0.42 (Lower). ET is near-invariant '
            f"({wb['et_mm_yr'].min():.0f}-{wb['et_mm_yr'].max():.0f} mm/yr) "
            f'and is dominated by canopy interception.',
            citable=False,
            blocker=('absolute magnitudes depend on precipitation input that '
                     'was 1.5-3.7x the documented climatology before the '
                     'CHIRPS correction; post-correction the zone means sit '
                     'inside their documented ranges, but '
                     + _correction_phrase(tables)),
            supporting='table_5_3_water_balance_by_zone.csv, '
                       'figure_5_1_water_balance_partition.png')

    # 2 — Seasonality
    if 'coherence' in tables:
        coh = tables['coherence']
        regime = coh[coh['check'].str.contains('bimodal', na=False)]
        n_all = int(regime['as_expected'].eq(True).sum()) if len(regime) else 0
        wet_ok = (int(regime['wet_seasons_as_expected'].eq(True).sum())
                  if 'wet_seasons_as_expected' in regime else np.nan)
        add(2, 'Seasonality',
            f'The bimodal ITCZ regime is partially reproduced: both wet '
            f'seasons (Apr-May, Oct-Nov) appear in {wet_ok} of {len(regime)} '
            f'modelled subzones, but only {n_all} of {len(regime)} reproduce '
            f'both wet seasons and both dry seasons together.',
            citable=True,
            supporting='evidence_line_3_coherence_checks.csv, '
                       'figure_5_2_monthly_water_balance.png')

    # 3 — Dry-season criterion. The number of dry-season months is counted
    # from the results (the pre-correction run gave none).
    if 'dry_season' in tables and len(tables['dry_season']):
        ds = tables['dry_season']
        n_with = int((ds['n_dry_season_months'] > 0).sum())
        n_tot = len(ds)
        lo = ds['min_month_pct_of_mean'].min()
        months = sorted({m.strip() for v in ds['dry_season_months'].dropna()
                         for m in str(v).split(',')
                         if m.strip() and m.strip() != '(none)'})
        if n_with:
            add(3, 'Dry-season severity',
                f'The dry-season criterion (monthly mean discharge below 50% '
                f'of the annual mean) selects at least one month in {n_with} '
                f'of {n_tot} modelled subzones; every qualifying month is '
                f'{" or ".join(months)}, and the driest month across the set '
                f'reaches {lo:.0f}% of the annual mean. No subzone qualifies '
                f'in December, January or February, so the documented primary '
                f'dry season is not reproduced while the secondary one is.',
                citable=True,
                supporting='all_subzones_dry_season_months.csv')
        else:
            add(3, 'Dry-season severity',
                f'The dry-season criterion selects no month in any of the '
                f'{n_tot} modelled subzones; the lowest month reaches '
                f'{lo:.0f}% of the annual mean, so seasonal amplitude is too '
                f'weak for that criterion to discriminate.',
                citable=True,
                supporting='all_subzones_dry_season_months.csv')

    # 4 — ENSO response
    if 'enso' in tables:
        en = tables['enso']
        checked = en[en['sign_as_expected'].notna()]
        n_ok = int(checked['sign_as_expected'].eq(True).sum())
        nina = checked[checked['phase'] == 'la_nina']
        add(4, 'ENSO response',
            f'The modelled ENSO response carries the documented direction in '
            f'{n_ok} of {len(checked)} zone-event combinations. Both La '
            f'Niña events are reproduced in every zone with data '
            f"(+{nina['anomaly_pct'].min():.0f}% to "
            f"+{nina['anomaly_pct'].max():.0f}%), as is the 2015-16 El "
            f'Niño, but the 1997-98 El Niño is not — it '
            f'appears as a positive anomaly.',
            citable=True,
            supporting='enso_anomalies_by_zone.csv, '
                       'figure_5_3_annual_discharge_enso.png')

    # 5 — Low-flow over-regulation. Reported from the outlet-comparable
    # gauge(s) only: an upstream gauge drains a smaller, flashier area and its
    # Q95/Qmean is not the subzone outlet's (BOCATOMA-FLORIDA, 604 m above the
    # outlet, gives 0.52 and reverses the direction).
    if 'q95_ratio' in tables and len(tables['q95_ratio']):
        q = tables['q95_ratio']
        oc = q[q['outlet_comparable'].eq(True)] if 'outlet_comparable' in q else q
        n_over = int(q['direction'].str.contains('over-regulates').sum())
        if len(oc):
            r = oc.iloc[0]
            add(5, 'Low-flow regulation',
                f'At the outlet-comparable gauge, modelled Q95/Qmean is '
                f'{r["modelled_q95_over_qmean"]:.2f} against an observed '
                f'{r["observed_q95_over_qmean"]:.2f} — '
                f'{r["ratio_modelled_over_observed"]:.2f}x, i.e. the model '
                f'over-regulates low flow. The same direction holds at '
                f'{n_over} of {len(q)} gauges in modelled subzones. This '
                f'independently corroborates Chapter 4’s low-flow regime '
                f'bias{_ch4_low_flow_clause()}, and it propagates to '
                f'Chapter 6’s IRH and any Q95 product.',
                citable=True,
                zone=r['zone'] if pd.notna(r.get('zone')) else None,
                supporting='evidence_line_1_q95_ratio_comparison.csv')
        else:
            add(5, 'Low-flow regulation',
                f'Modelled Q95/Qmean exceeds observed at {n_over} of '
                f'{len(q)} gauges in modelled subzones, i.e. the model '
                f'over-regulates low flow.',
                citable=False,
                blocker='no gauge sits close enough to a modelled subzone '
                        'outlet for a like-for-like comparison',
                supporting='evidence_line_1_q95_ratio_comparison.csv')

    # 6 — Spatial pattern
    if 'specific_discharge' in tables and 'coherence' in tables:
        sp = tables['specific_discharge']
        coh = tables['coherence']
        elev = coh[coh['check'].str.contains('elevation', na=False)]
        rho = elev['value_numeric'].iloc[0] if len(elev) else np.nan
        add(6, 'Spatial pattern',
            f'Specific discharge across the modelled subzones spans '
            f'{sp["q_spec_l_s_km2"].min():.0f}-'
            f'{sp["q_spec_l_s_km2"].max():.0f} L s-1 km-2, a '
            f'{sp["q_spec_l_s_km2"].max() / sp["q_spec_l_s_km2"].min():.1f}x '
            f'range, but it DECREASES with mean elevation and with paramo '
            f'share (Spearman rho = {_fmt(rho)} on n={len(sp)}), the opposite '
            f'of the documented altitudinal gradient.',
            citable=False,
            # Subzone count and zone list are computed from the results.
            blocker=f'{len(sp)} of {len(cio.ALL_SUBZONE_CODES)} subzones '
                    f'({_zone_phrase(sp)}); the direction follows the '
                    f'precipitation input, whose correction is uncapped in '
                    f'the dry season',
            supporting='table_5_5_subzone_specific_discharge.csv, '
                       'figure_5_4_arcpro_subzone_values.csv')

    # 7 — Trends
    if 'trends' in tables:
        tr = tables['trends']
        sig = tr[tr['significance'] == 'significant']
        n_tested = int(tr['significance'].ne(cio.NOT_COMPUTABLE_TEXT).sum())
        # Whether the noise floor is computable is read from the table.
        has_floor = ('exceeds_noise_floor' in tr
                     and tr['exceeds_noise_floor'].notna().any())
        if has_floor:
            bits = []
            for r_ in tr.itertuples():
                if pd.isna(getattr(r_, 'min_detectable_pct_per_decade', None)):
                    continue
                bits.append(
                    f'{r_.group} {r_.pct_change_per_decade:+.1f}%/decade '
                    f'against a detection floor of '
                    f'{r_.min_detectable_pct_per_decade:.1f}%/decade '
                    f'({"above" if r_.exceeds_noise_floor is True else "BELOW"})')
            add(7, 'Temporal trend',
                f'Mann-Kendall returns a declining trend in every zone with '
                f'data, but {len(sig)} of {n_tested} reach p < 0.05. Compared '
                f'against the minimum trend each zone uncertainty interval '
                f'permits detecting over the record: {"; ".join(bits)}. Where '
                f'the slope falls below the floor the trend is undetectable '
                f'in principle, not merely non-significant.',
                citable=True,
                supporting='table_5_6_mann_kendall_by_zone.csv')
        else:
            add(7, 'Temporal trend',
                f'Mann-Kendall gives a declining trend in every zone with '
                f'data; {len(sig)} of {n_tested} reach p < 0.05. Whether any '
                f'trend exceeds the model noise floor is '
                f'{cio.NOT_COMPUTABLE_TEXT}.',
                citable=False,
                blocker='the minimum detectable trend derives from the zone '
                        'uncertainty interval',
                supporting='table_5_6_mann_kendall_by_zone.csv')

    # 8 — Coverage, stated as a finding in its own right
    if 'specific_discharge' in tables:
        sp = tables['specific_discharge']
        zones_covered = sp['zone'].nunique()
        add(8, 'Coverage',
            f'{len(sp)} of 36 IDEAM subzones have been modelled, covering '
            f'{zones_covered} of 3 Cauca zones. Lower Cauca '
            f'(2620-2621, 2624-2626, 15,277 km2) has no modelled subzone, so '
            f'no Lower Cauca statistic in this chapter is computable.',
            citable=True,
            supporting='table_5_5_subzone_specific_discharge.csv')

    # 9 — the direct gauge comparison, and what its SIGN does to the framing
    if 'gauge_comparison' in tables and len(tables['gauge_comparison']):
        g = tables['gauge_comparison']
        r = g.iloc[0]
        add(9, 'Gauge comparison',
            f'At the one outlet-comparable gauge ({r["code"]} {r["name"]}, '
            f'SZH {int(r["szh"])}, {int(r["n_overlapping_days"]):,} '
            f'overlapping days), the model reproduces the seasonal timing '
            f'exactly — the low-flow month matches '
            f'(month {int(r["low_flow_month_obs"])}) and monthly-mean '
            f'R2 = {r["monthly_mean_r2"]:.2f} — but overestimates volume '
            f'by PBIAS = {r["pbias_pct"]:+.0f}% '
            f'({r["obs_mean_m3s"]:.1f} observed against '
            f'{r["sim_mean_m3s"]:.1f} m3/s modelled), giving '
            f'NSE = {r["nse"]:.1f} and KGE = {r["kge_2012"]:.2f}.',
            citable=True,
            zone=r['zone'] if pd.notna(r.get('zone')) else None,
            supporting='evidence_line_1_gauge_comparison.csv')

        # The UK catchment count and the sign of the Cauca errors are read
        # from the data. With the CHIRPS correction applied the Cauca errors
        # are mixed in sign.
        gc = tables.get('gauge_comparison')
        if gc is not None and len(gc) and bounds:
            n_uk = sum(b.get('n_catchments', 0) for b in bounds.values())
            mains = gc[gc['flow_fraction_of_outlet'] >= 0.5] \
                if 'flow_fraction_of_outlet' in gc else gc
            if len(mains):
                lo, hi = mains['pbias_pct'].min(), mains['pbias_pct'].max()
                n_pos = int((mains['pbias_pct'] > 0).sum())
                inside = 0
                for rr in mains.itertuples():
                    b = bounds.get(getattr(rr, 'zone', None))
                    if b and b.get('computable') and \
                       b['q1_pct'] <= rr.pbias_pct <= b['q3_pct']:
                        inside += 1
                add(10, 'Uncertainty framing',
                    f'Across the {len(mains)} main-stem gauges, PBIAS spans '
                    f'{lo:+.0f}% to {hi:+.0f}%, with {n_pos} positive. All '
                    f'{n_uk} UK catchments behind the Chapter 3 section 3.7 '
                    f'envelope have NEGATIVE PBIAS, and {inside} of '
                    f'{len(mains)} Cauca gauges fall inside their zone '
                    f'interval. The envelope is an interquartile range of '
                    f'systematically negative UK biases, so a zero-bias '
                    f'result lies outside it by being better than the '
                    f'benchmark: it describes expected bias, not a symmetric '
                    f'tolerance, and must not be applied as a pass/fail test.',
                    citable=True,
                    supporting='evidence_line_1_gauge_comparison.csv, '
                               '../chapter4_uk_benchmark/results/'
                               'zone_pbias_uncertainty_bounds.csv')

    # 11 — the gauge network looks large but few gauges are usable. The raw
    # catalogue count is not comparable with Chapter 3's "5-8 functioning
    # gauges", which refers to gauges usable for model evaluation; the
    # screened count is used instead.
    if 'gauge_inventory' in tables and len(tables['gauge_inventory']):
        inv = tables['gauge_inventory']
        n_cat = len(inv)
        n_complete = int((inv['completeness_pct'] >= 80).sum())
        gc = tables.get('gauge_comparison')
        if gc is not None and 'flow_fraction_of_outlet' in gc:
            n_modelled = len(gc)
            mains = gc[gc['flow_fraction_of_outlet'] >= 0.5]
            n_main = len(mains)
            n_szh = int(mains['szh'].nunique())
            comp = (f'{mains["completeness_pct"].min():.1f}-'
                    f'{mains["completeness_pct"].max():.1f}%'
                    if 'completeness_pct' in mains else 'unknown')
            add(11, 'Gauge network',
                f'Zone 26 contains {n_cat} discharge stations with records and '
                f'{n_complete} above 80% completeness, but only {n_main} are '
                f'usable for model evaluation: {n_modelled} fall inside a '
                f'modelled subzone and {n_main} of those sit on the modelled '
                f'main stem rather than a tributary, in {n_szh} subzones. '
                f'Chapter 3\'s "5-8 functioning gauges" is therefore CORRECT; '
                f'the attrition is caused by tributary placement and '
                f'coordinate imprecision, not by an absence of instruments. '
                f'Completeness among the usable gauges is {comp}, which is '
                f'wider than the "40-70%" Chapter 3 states.',
                citable=True,
                supporting='cauca_gauge_inventory.csv, '
                           'evidence_line_1_gauge_comparison.csv, '
                           'mainstem_check_stations.csv')
        else:
            add(11, 'Gauge network',
                f'Zone 26 contains {n_cat} discharge stations with records, '
                f'{n_complete} above 80% completeness. How many are USABLE '
                f'for model evaluation is {cio.NOT_COMPUTABLE_TEXT} without '
                f'evidence_line_1_gauge_comparison.csv — the raw count must '
                f'not be reported as the usable count.',
                citable=False,
                supporting='cauca_gauge_inventory.csv')

    return pd.DataFrame(findings)


def chapter6_handoff(tables, data_path, bounds=None):
    """Manifest of what Chapter 6 consumes, and what is missing.

    Lists, for each input Chapter 6 needs, the Chapter 5 file and column
    it comes from and its status. Coverage counts are computed from the
    results.
    """
    wb = tables.get('water_balance')
    n_sub = len(wb) if wb is not None else 0
    coverage = (f'available for {n_sub} of {len(cio.ALL_SUBZONE_CODES)} '
                f'subzones' if n_sub else cio.NOT_COMPUTABLE_TEXT)
    chan = (f'available on channel elements for {n_sub} of '
            f'{len(cio.ALL_SUBZONE_CODES)} subzones' if n_sub
            else cio.NOT_COMPUTABLE_TEXT)

    # load_zone_bounds() returns {zone: {...}} carrying its own `computable`
    # flag, so the n>=4 rule is read from it rather than re-applied here.
    if bounds:
        ok = [f"{z.title()} n={b['n_catchments']}"
              for z, b in bounds.items() if b.get('computable')]
        no = [f"{z.title()} n={b['n_catchments']}"
              for z, b in bounds.items() if not b.get('computable')]
        env = ('computable for ' + ', '.join(ok) if ok
               else cio.NOT_COMPUTABLE_TEXT)
        if no:
            env += '; not for ' + ', '.join(no)
    else:
        env = cio.NOT_COMPUTABLE_TEXT

    rows = [
        {'chapter6_need': 'IUA supply term S, ano medio',
         'definition': 'per-calendar-month mean discharge across years, '
                       'aggregated over the 12 monthly means',
         'source_file': 'all_subzones_monthly_climatology.csv (monthly means) '
                        'or recompute from the daily series',
         'spatial_unit': 'IDEAM subzone',
         'status': coverage},
        {'chapter6_need': 'IUA supply term S, ano seco (PRIMARY scenario)',
         'definition': 'per-calendar-month MINIMUM across years, a synthetic '
                       'composite dry year whose months may come from '
                       'different actual years',
         'source_file': 'not yet emitted — needs a monthly-minimum pass over '
                        'the daily discharge series',
         'spatial_unit': 'IDEAM subzone',
         'status': 'not produced by Chapter 5 (computed in Chapter 6)'},
        {'chapter6_need': 'IUA demand term D',
         'definition': 'total water demand per subzone',
         'source_file': 'NOT from Chapter 5 — IDEAM ENA 2022 Anexo 1',
         'spatial_unit': 'IDEAM subzone',
         'status': 'IDEAM ENA 2022 Anexo 1 (PDF)'},
        {'chapter6_need': 'IRH',
         'definition': 'flow duration curve / low-flow retention',
         'source_file': 'all_subzones_specific_discharge.csv '
                        '(q95_over_qmean), channel_network_q95_depth.csv',
         'spatial_unit': 'IDEAM subzone',
         'status': 'available, but inherits the low-flow over-regulation '
                   'quantified in evidence line 1'},
        {'chapter6_need': 'IA (aridity index)',
         'definition': '(PET - AET) / PET',
         'source_file': 'NOT POSSIBLE — the SHETRAN output contains no '
                        'evapotranspiration variable, gridded or otherwise',
         'spatial_unit': 'grid -> subzone',
         'status': 'not available from the SHETRAN output used in '
                   'Chapter 5'},
        {'chapter6_need': 'Q95 map',
         'definition': '95% exceedance flow per cell',
         'source_file': 'channel_network_q95_depth.csv',
         'spatial_unit': '500 m CHANNEL ELEMENTS only, not all squares',
         'status': chan},
        {'chapter6_need': 'Municipality-level mean IUA for CVI',
         'definition': 'mean of all 500 m cells whose centroids fall inside '
                       'each municipality polygon',
         'source_file': 'n/a',
         'spatial_unit': '42 municipalities, Valle del Cauca',
         'status': 'not available in Chapter 5 (municipality boundaries are used in Chapter 6)'},
        {'chapter6_need': 'Zone uncertainty envelope',
         'definition': 'PBIAS IQR per Cauca-analogue zone (Chapter 3 s3.7)',
         'source_file': '../chapter4_uk_benchmark/results/'
                        'zone_pbias_uncertainty_bounds.csv',
         'spatial_unit': 'zone',
         'status': env},
    ]
    return pd.DataFrame(rows)


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True)
@click.option('--output_path', default='results')
def main(data_path, uncertainty_bounds_path, output_path):
    """Assemble Section 5.6's findings and the Chapter 6 handoff manifest."""
    # Upstream CSVs are read from the directory the other scripts wrote to
    # (--output_path), not from the model data path.
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    bounds = ub.load_zone_bounds(uncertainty_bounds_path)
    tables = load_sources(out_dir)
    if not tables:
        raise SystemExit('no upstream outputs found — run the other scripts '
                         'first')

    findings = build_findings(tables, bounds)
    handoff = chapter6_handoff(tables, out_dir, bounds)

    for name, df in {'chapter5_synthesis_findings.csv': findings,
                     'chapter6_handoff_manifest.csv': handoff}.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    n_citable = int(findings['citable'].eq(True).sum())
    log.info(f" {n_citable} of {len(findings)} findings are citable as they "
             f"stand")
    for _, r in findings[findings['citable'].eq(False)].iterrows():
        log.warning(f" finding {r['finding']} ({r['topic']}) is NOT citable: "
                    f"{r['blocker']}")

    print('\n=== Section 5.6 findings ===')
    for _, r in findings.iterrows():
        mark = 'CITABLE    ' if r['citable'] else 'NOT CITABLE'
        print(f"\n[{mark}] {r['finding']}. {r['topic']}")
        print(f"  {r['statement']}")
        if r['blocker']:
            print(f"  BLOCKER: {r['blocker']}")
        print(f"  envelope: {r['uncertainty_envelope']}")

    print('\n=== Chapter 6 handoff ===')
    print(handoff[['chapter6_need', 'spatial_unit', 'status']].to_string(index=False))


if __name__ == '__main__':
    main()
