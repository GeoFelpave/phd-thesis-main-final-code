"""==============================================================================
Title          :precip_correction_audit.py
Description    :Measures the precipitation correction factors that were
               actually applied to the ERA5-Land forcing, by comparing each
               subzone's corrected precipitation input with its
               pre-correction backup (*.premanz.bak). Sections 3.5 and 5.1.
Author         :Luis FP Velasquez
Outputs        :precip_correction_measured.csv,
               precip_correction_cap_sensitivity.csv
Usage          :python precip_correction_audit.py
                --data_path=/path/to/cauca_runs --output_path=results
==============================================================================

The Manz (2017) upward correction (x1.12 / x1.15 / x1.18 by elevation band)
was withdrawn and replaced by a downward, CHIRPS-anchored linear scaling per
elevation band and calendar month. The factors are measured from the files:

    factor = premanz / corrected        (a value > 1 is a reduction)

The input CSVs are 1.2-2.5 GB each, but the factor is constant within a
band-month, so only three days per calendar month from 1980 are read (up to
about row 357 of 14,976).

The elevation bands are recovered from the data rather than assumed. On any
one day the ratio takes only 5-6 distinct values across thousands of cells,
so it is a per-band lookup, but the band edges differ from the 1000 / 2000 /
3500 m edges given in Chapter 3. Each distinct ratio is therefore reported
with the elevation range of the cells that carry it.

Two alternatives were checked: that the backup is north-south mirrored
relative to the live file (flipping it gives 56 distinct ratios instead of
6 for SZH_2607, so the files are aligned), and that the factor changes
between years (it does not; see --drift_year).
"""
from itertools import islice
from pathlib import Path

import click
import numpy as np
import pandas as pd

import cauca_io as cio

log = cio.setup_logging()

# Day-of-year (0-based) of the 1st, 11th and 21st of each month in 1980, a
# leap year. Row in the CSV = 2 + day_index (row 1 is the cell-index header).
_MONTH_START_1980 = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
SAMPLE_DAYS = {m + 1: [_MONTH_START_1980[m] + off for off in (0, 10, 20)]
               for m in range(12)}

# Bands as chapter3.tex defines them, kept so the measured factors can be
# reported against the structure the thesis already describes.
BAND_EDGES = [(0, 1000), (1000, 2000), (2000, 3500), (3500, None)]


def _band_label(lo, hi):
    return f'{lo}-{hi} m' if hi else f'>{lo} m'


def _read_rows(path, wanted_rows):
    """Specific 0-based data rows of a huge CSV, stopping at the last one."""
    out, last = {}, max(wanted_rows)
    with open(path) as fh:
        next(fh)                                   # cell-index header
        for i, line in enumerate(islice(fh, last + 1)):
            if i in wanted_rows:
                out[i] = np.fromstring(line, sep=',')
    return out


def cell_bands(subzone_dir):
    """(band label per CSV column, active-column mask) for one subzone."""
    files = cio.shetran_output_files(Path(subzone_dir) / 'model_input')
    mh, ma = cio.read_esri_ascii(cio.file_to_read('_mask.txt', files))
    ph, pa = cio.read_esri_ascii(
        cio.file_to_read('_total_precipitation_map.txt', files))
    gh, dem = cio.read_esri_ascii(cio.file_to_read('_dem_mean.txt', files))
    active = cio.active_mask(mh, ma)

    n_cols = int(pa.max())
    band = np.full(n_cols + 1, '', dtype=object)
    elev = np.full(n_cols + 1, np.nan)
    idx = pa.astype(int)
    for r in range(idx.shape[0]):
        for c in range(idx.shape[1]):
            if not active[r, c]:
                continue
            k = idx[r, c]
            if k < 1:
                continue
            e = float(dem[r, c])
            elev[k] = e
            for lo, hi in BAND_EDGES:
                if e >= lo and (hi is None or e < hi):
                    band[k] = _band_label(lo, hi)
                    break
    return band, elev


def audit_subzone(subzone_dir, decimals=3):
    """Discovered correction bands for one subzone.

    One row per (month, distinct ratio), carrying the elevation range of the
    cells that share that ratio. Sampling one day per month is enough because
    the ratio is a lookup within a day; the other two sampled days are used
    only to confirm that.
    """
    d = Path(subzone_dir)
    files = cio.shetran_output_files(d / 'model_input')
    live = cio.file_to_read('_total_precipitation_198001_202012.csv', files)
    bak = Path(str(live) + '.premanz.bak')
    if not bak.exists():
        log.warning(f" {d.name}: no .premanz.bak - correction "
                    f"{cio.NOT_COMPUTABLE_TEXT} for this subzone")
        return pd.DataFrame()

    _, elev = cell_bands(d)
    wanted = {r for days in SAMPLE_DAYS.values() for r in days}
    new = _read_rows(live, wanted)
    old = _read_rows(bak, wanted)

    rows = []
    for month, days in SAMPLE_DAYS.items():
        per_day_groups = []
        for r in days:
            if r not in new or r not in old:
                continue
            a, b = old[r], new[r]
            n = min(len(a), len(b), len(elev) - 1)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(b[:n] > 0, a[:n] / b[:n], np.nan)
            ok = np.isfinite(ratio) & np.isfinite(elev[1:n + 1])
            if not ok.any():
                continue
            per_day_groups.append((np.round(ratio[ok], decimals),
                                   elev[1:n + 1][ok]))
        if not per_day_groups:
            continue
        # The first sampled day defines the bands; the rest only test them.
        rr, ee = per_day_groups[0]
        n_distinct_other = [len(np.unique(g[0])) for g in per_day_groups[1:]]
        for val in np.unique(rr):
            sel = rr == val
            rows.append({
                'szh': cio.subzone_code(d), 'month': month,
                'factor_premanz_over_corrected': float(val),
                'n_cells': int(sel.sum()),
                'elev_min_m': round(float(ee[sel].min()), 0),
                'elev_max_m': round(float(ee[sel].max()), 0),
                'n_distinct_ratios_this_day': int(len(np.unique(rr))),
                'n_distinct_ratios_other_days': ','.join(
                    str(x) for x in n_distinct_other),
            })
    return pd.DataFrame(rows)


def check_year_drift(subzone_dir, month=1, later_year=2000):
    """Is the factor the same in a later year as in 1980?"""
    d = Path(subzone_dir)
    files = cio.shetran_output_files(d / 'model_input')
    live = cio.file_to_read('_total_precipitation_198001_202012.csv', files)
    bak = Path(str(live) + '.premanz.bak')
    if not bak.exists():
        return None
    row_1980 = SAMPLE_DAYS[month][0]
    row_later = (pd.Timestamp(f'{later_year}-{month:02d}-01')
                 - cio.MODEL_ORIGIN).days
    band, _ = cell_bands(d)
    new = _read_rows(live, {row_1980, row_later})
    old = _read_rows(bak, {row_1980, row_later})
    out = {}
    for lab, r in (('1980', row_1980), (str(later_year), row_later)):
        a, b = old[r], new[r]
        with np.errstate(divide='ignore', invalid='ignore'):
            rr = np.where(b > 0, a / b, np.nan)
        out[lab] = round(float(np.nanmedian(rr)), 4)
    return out


# Caps to test. Multiplicative linear scaling is numerically unstable when the
# reference and model monthly totals are both small, and capping the factor is
# the conventional remedy (Teutschbein & Seibert 2012). Here the instability
# produces LARGE DIVISORS -- i.e. very small multipliers -- so a cap is a floor
# on the multiplier, not the usual ceiling. These are the divisor ceilings.
DEFAULT_CAPS = (10.0, 5.0, 3.0)


def cap_sensitivity(df, monthly_climatology_path, caps=DEFAULT_CAPS):
    """What a cap on the correction factor would have changed, annually.

    The point of the test is that a cap is a DRY-MONTH fix: the extreme factors
    fall in June-August, which carry little precipitation, so their effect on an
    annual total need not be large. Whether it is large is an empirical question
    and this answers it without re-running the model.

    For a band-month whose applied divisor is d, capping at C would have left
    precipitation at  P_corrected * max(1, d / C)  -- unchanged where d <= C.
    Weighting by each month's corrected precipitation converts that into the
    annual total the capped correction would have produced.

    Returns None if the monthly climatology is absent, since the weights come
    from it; the caller logs that rather than guessing uniform weights.
    """
    path = Path(monthly_climatology_path)
    if not path.exists():
        return None

    clim = pd.read_csv(path)
    missing = {'szh', 'month', 'p_mm'} - set(clim.columns)
    if missing:
        log.warning(f' {path.name} lacks {sorted(missing)}; cap test skipped')
        return None
    clim['szh'] = clim['szh'].astype(str)

    # Cell-weighted divisor per subzone-month: a subzone-month holds one row
    # per elevation band, and the bands carry very different cell counts.
    w = df.assign(_w=df['factor_premanz_over_corrected'] * df['n_cells'])
    div = (w.groupby([w['szh'].astype(str), 'month'])
            .apply(lambda g: g['_w'].sum() / g['n_cells'].sum(),
                   include_groups=False)
            .rename('divisor').reset_index())

    m = clim.merge(div, on=['szh', 'month'], how='inner')
    if m.empty:
        log.warning(' no subzone-months shared between the correction audit '
                    'and the monthly climatology; cap test skipped')
        return None

    rows = []
    for szh, g in m.groupby('szh'):
        base = g['p_mm'].sum()
        # The annual multiplier is the ratio of the corrected annual total to
        # the pre-correction one, not the mean of the monthly multipliers: the
        # two differ because the months carry very different precipitation.
        pre = float((g['p_mm'] * g['divisor']).sum())
        rec = {'szh': szh, 'n_months': len(g),
               'p_uncapped_mm_yr': round(base, 1),
               'p_precorrection_mm_yr': round(pre, 1),
               'annual_multiplier': round(base / pre, 3) if pre else float('nan'),
               'max_divisor': round(g['divisor'].max(), 2),
               'month_of_max_divisor': int(g.loc[g['divisor'].idxmax(), 'month'])}
        for c in caps:
            capped = (g['p_mm'] * np.maximum(1.0, g['divisor'] / c)).sum()
            rec[f'p_cap_{c:g}x_mm_yr'] = round(capped, 1)
            rec[f'change_cap_{c:g}x_pct'] = round(100 * (capped - base) / base, 2)
        rows.append(rec)

    out = pd.DataFrame(rows).sort_values('szh').reset_index(drop=True)

    total = out['p_uncapped_mm_yr'].sum()
    pre_total = out['p_precorrection_mm_yr'].sum()
    basin = {'szh': 'ALL', 'n_months': int(out['n_months'].sum()),
             'p_uncapped_mm_yr': round(total / len(out), 1),
             'p_precorrection_mm_yr': round(pre_total / len(out), 1),
             'annual_multiplier': round(total / pre_total, 3),
             'max_divisor': out['max_divisor'].max(),
             'month_of_max_divisor': int(
                 out.loc[out['max_divisor'].idxmax(), 'month_of_max_divisor'])}
    for c in caps:
        tc = out[f'p_cap_{c:g}x_mm_yr'].sum()
        basin[f'p_cap_{c:g}x_mm_yr'] = round(tc / len(out), 1)
        basin[f'change_cap_{c:g}x_pct'] = round(100 * (tc - total) / total, 2)
    return pd.concat([out, pd.DataFrame([basin])], ignore_index=True)


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--drift_year', default=2000, show_default=True)
@click.option('--output_path', default='results')
@click.option('--monthly_climatology', default=None,
              help='all_subzones_monthly_climatology.csv; defaults to the one in output_path. Supplies the precipitation weights for the cap test.')
def main(data_path, unique_field, drift_year, output_path,
         monthly_climatology):
    """Measure the precipitation correction actually applied to each subzone."""
    out_dir = Path(output_path or data_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = cio.find_subzone_dirs(data_path, unique_field)
    frames = []
    for d in dirs:
        log.info(f" {d.name}: sampling 36 days from the 1.2-2.5 GB inputs")
        f = audit_subzone(d)
        if not f.empty:
            frames.append(f)
    if not frames:
        raise SystemExit('no .premanz.bak backups found — nothing to compare')

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / 'precip_correction_measured.csv', index=False)
    log.info(f" wrote precip_correction_measured.csv ({len(df)} rows)")

    # A lookup shows up as a handful of distinct ratios over thousands of
    # cells. Many distinct values would mean it is not banded at all.
    worst = int(df['n_distinct_ratios_this_day'].max())
    log.info(f" distinct correction factors on a given day: "
             f"{int(df['n_distinct_ratios_this_day'].min())}-{worst} across "
             f"thousands of cells - the correction is a per-band lookup")
    if worst > 12:
        log.warning(f" up to {worst} distinct factors in one subzone-day; "
                    f"more bands than chapter3.tex describes")

    drift = check_year_drift(dirs[0], later_year=drift_year)
    if drift:
        same = abs(drift['1980'] - drift[str(drift_year)]) < 1e-3
        log.info(f" {Path(dirs[0]).name} January factor: 1980 "
                 f"{drift['1980']}, {drift_year} {drift[str(drift_year)]} — "
                 f"{'no drift between years' if same else 'DIFFERS between years'}")

    print()
    print('=' * 78)
    print('MEASURED PRECIPITATION CORRECTION  (premanz / corrected)')
    print('a value > 1 is a REDUCTION. The withdrawn Manz factors were')
    print('x1.12-x1.18 UPWARD, i.e. 0.89-0.85 on this scale.')
    print('Bands are discovered from the data, not taken from chapter3.tex.')
    print('=' * 78)
    print()
    print('bands found in SZH_%s (January), with the elevations carrying them:'
          % df['szh'].iloc[0])
    one = df[(df['szh'] == df['szh'].iloc[0]) & (df['month'] == 1)]
    print(one[['factor_premanz_over_corrected', 'n_cells',
               'elev_min_m', 'elev_max_m']].to_string(index=False))
    print()
    print('cell-weighted mean factor per subzone per month:')
    df['_w'] = df['factor_premanz_over_corrected'] * df['n_cells']
    piv = (df.groupby(['szh', 'month'])
             .apply(lambda g: g['_w'].sum() / g['n_cells'].sum(),
                    include_groups=False)
             .unstack())
    print(piv.round(2).to_string())
    print()
    print('range of factors across all subzones and months: '
          f"{df['factor_premanz_over_corrected'].min():.2f} to "
          f"{df['factor_premanz_over_corrected'].max():.2f}")
    print()

    clim_path = monthly_climatology or (out_dir / 'all_subzones_monthly_climatology.csv')
    caps = cap_sensitivity(df, clim_path)
    if caps is None:
        log.warning(f' {Path(clim_path).name} not found - cap sensitivity NOT '
                    f'computed. Run water_balance.py first.')
    else:
        caps.to_csv(out_dir / 'precip_correction_cap_sensitivity.csv', index=False)
        log.info(' wrote precip_correction_cap_sensitivity.csv')
        print('=' * 78)
        print('CAP SENSITIVITY: what capping the divisor would have changed')
        print('The extreme factors sit in the dry season, which carries little')
        print('precipitation, so the annual effect is the question - not the')
        print('size of the largest factor.')
        print('=' * 78)
        cols = ['szh', 'p_uncapped_mm_yr', 'max_divisor'] + [
            c for c in caps.columns if c.startswith(('p_cap_', 'change_cap_'))]
        print(caps[cols].to_string(index=False))
        print()
        row = caps[caps['szh'] == 'ALL'].iloc[0]
        for c in DEFAULT_CAPS:
            log.info(f" cap at {c:g}x: basin mean annual P "
                     f"{row['p_uncapped_mm_yr']:.0f} -> "
                     f"{row[f'p_cap_{c:g}x_mm_yr']:.0f} mm/yr "
                     f"({row[f'change_cap_{c:g}x_pct']:+.1f}%)")
        unchanged = int((caps[caps['szh'] != 'ALL']['change_cap_10x_pct'] == 0).sum())
        n = len(caps) - 1
        log.info(f" a 10x cap leaves {unchanged} of {n} subzones unchanged")

        per = caps[caps['szh'] != 'ALL']
        lo = per.loc[per['annual_multiplier'].idxmin()]
        hi = per.loc[per['annual_multiplier'].idxmax()]
        log.info(f" annual multiplier spans {lo['annual_multiplier']:.3f} "
                 f"(SZH_{lo['szh']}) to {hi['annual_multiplier']:.3f} "
                 f"(SZH_{hi['szh']}), a factor of "
                 f"{hi['annual_multiplier'] / lo['annual_multiplier']:.1f} "
                 f"between subzones - the correction is NOT spatially neutral")


if __name__ == '__main__':
    main()
