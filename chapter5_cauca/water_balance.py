# -*- coding: utf-8 -*-
"""==============================================================================
Title          :water_balance.py
Description    :Mean annual and mean monthly water balance (P, ET, Q,
               storage change) for each modelled subzone and each zone,
               from the SHETRAN mass-balance output. Section 5.2.
Author         :Luis FP Velasquez
Outputs        :table_5_3_water_balance_by_zone.csv, all_subzones_water_balance.csv,
               all_subzones_monthly_climatology.csv, all_subzones_dry_season_months.csv,
               figure_5_2_representative_subzones.csv,
               plots/figure_5_1_water_balance_partition.png,
               plots/figure_5_2_monthly_water_balance.png,
               plots/figure_A3_monthly_water_balance_all[_pN].png
Usage          :python water_balance.py --data_path=/path/to/cauca_runs --output_path=results

Each subzone's modelled precipitation is compared with the documented zone
climatology (Chapter 3) and flagged in the climatology_consistent column.
The Cumulative_* columns in the mass-balance file are running totals in mm
and are differenced, not summed.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd
from bokeh.io import export_png
from bokeh.models import ColumnDataSource, FactorRange, Legend, LegendItem
from bokeh.plotting import figure

import cauca_io as cio
import plot_style
import uncertainty_bounds as ub

log = cio.setup_logging()
logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)

MONTH_LABELS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Relative tolerance for the mass-balance vs discharge-series cross-check.
# The observed residual is a uniform 0.02-0.03% across all four subzones
# (a window-definition offset, see main()); 0.1% leaves room for that while
# still catching a real area or differencing error, which would be percent-scale.
CROSS_CHECK_TOLERANCE_PCT = 0.1


def subzone_water_balance(subzone_dirs, areas, bounds,
                          analysis_start, analysis_end):
    """Per-subzone mean annual water balance with climatology flags."""
    rows = []
    for d in subzone_dirs:
        code = cio.subzone_code(d)
        zone = cio.zone_for_subzone(code)
        log.info(f" {d.name}: differencing the mass balance")

        mb = cio.mass_balance(d)
        wb = cio.water_balance_totals(mb, analysis_start, analysis_end)
        if not wb:
            log.warning(f" {d.name}: no water balance in window, skipped")
            continue

        # Two areas, deliberately kept distinct:
        #  - area_km2 is IDEAM's authoritative polygon area (AREA_HA), which
        #    is what the thesis reports and what specific discharge is quoted
        #    against.
        #  - area_km2_mask is the actual simulated domain (active mask cells
        #    x cellsize^2). The mass balance is spatially averaged over THESE
        #    cells, so converting its mm/yr to the discharge series' m3/s must
        #    use the mask area. The two differ by up to 0.3% here, which is
        #    immaterial for reporting but is exactly the size of the residual
        #    the cross-check below would otherwise flag.
        area = areas.get(code, np.nan)
        grids = cio.read_subzone_grids(d, grids=('mask',))
        mask_header, mask_array = grids['mask']
        area_mask = cio.subzone_area_km2_from_mask(mask_header, mask_array)

        # SHETRAN does not always simulate every mask cell: SZH_2611 has one
        # active mask cell carrying -1 in CONSTANTS/number, so 1,932 of 1,933
        # were simulated. Recorded because it is a real 0.05% discrepancy,
        # though it is not what drives the cross-check residual below.
        _, n_simulated = cio.shegraph_square_numbering(d)

        _, _, dq = cio.load_subzone_discharge(d, cio.MODEL_ORIGIN,
                                              analysis_end, analysis_start)
        q_mean_m3s = float(dq['Discharge'].mean())
        q_spec = q_mean_m3s * 1000.0 / area if np.isfinite(area) else np.nan
        q_from_series_mm_yr = q_mean_m3s * 31_557_600 * 1000.0 / (area_mask * 1e6)

        row = {'szh': code, 'zone': zone, 'area_km2': area,
               'area_km2_mask': round(area_mask, 2),
               'n_cells_dropped_vs_mask': int(
                   cio.active_mask(mask_header, mask_array).sum() - n_simulated),
               'area_mask_minus_polygon_pct': round(
                   100.0 * (area_mask - area) / area, 3)
               if np.isfinite(area) else np.nan,
               'q_mean_m3s': round(q_mean_m3s, 3),
               'q_spec_l_s_km2': round(q_spec, 2) if np.isfinite(q_spec) else np.nan,
               **{k: (round(v, 3) if isinstance(v, float) else v)
                  for k, v in wb.items()}}

        row['q_from_series_mm_yr'] = round(q_from_series_mm_yr, 2)
        row['q_massbal_minus_series_mm_yr'] = round(
            wb['q_mm_yr'] - q_from_series_mm_yr, 3)
        row['q_massbal_minus_series_pct'] = round(
            100.0 * (wb['q_mm_yr'] - q_from_series_mm_yr) / wb['q_mm_yr'], 4)

        row.update(cio.climatology_check(zone, p_mm_yr=wb['p_mm_yr'],
                                         q_spec_l_s_km2=q_spec,
                                         runoff_coef=wb['runoff_coef']))
        row.update(ub.bound_columns(bounds, zone))
        rows.append(row)

    return pd.DataFrame(rows).sort_values('szh').reset_index(drop=True)


def build_table_5_3(df_sub, bounds):
    """Table 5.3 — mean annual water balance by zone.

    Area-weighted across the modelled subzones in each zone. A zone with no
    modelled subzone gets a row stating that, rather than being omitted (so
    the reader sees Lower Cauca is missing, not that it was forgotten).
    """
    rows = []
    for zone in cio.ZONE_ORDER:
        z = df_sub[df_sub['zone'] == zone]
        doc = cio.DOCUMENTED_CLIMATOLOGY[zone]
        base = {
            'zone': f'{zone.capitalize()} Cauca',
            'n_subzones_modelled': len(z),
            'documented_p_mm_yr': f"{doc['p_mm_yr'][0]}-{doc['p_mm_yr'][1]}",
            'documented_runoff_coef': doc['runoff_coef'],
            **ub.bound_columns(bounds, zone),
        }
        if not len(z):
            log.warning(f" Table 5.3: {zone} Cauca has no modelled subzone — "
                        f"its water balance is not computable")
            rows.append({**base, 'p_mm_yr': np.nan, 'et_mm_yr': np.nan,
                         'q_mm_yr': np.nan, 'storage_change_mm_yr': np.nan,
                         'runoff_coef': np.nan, 'et_over_p': np.nan,
                         'note': cio.NOT_COMPUTABLE_TEXT})
            continue

        w = z['area_km2']
        avg = lambda c: float(np.average(z[c], weights=w))  # noqa: E731
        p, et, q = avg('p_mm_yr'), avg('et_mm_yr'), avg('q_mm_yr')
        rows.append({
            **base,
            'p_mm_yr': round(p, 0),
            'et_mm_yr': round(et, 0),
            'q_mm_yr': round(q, 0),
            'storage_change_mm_yr': round(avg('storage_change_mm_yr'), 1),
            'runoff_coef': round(q / p, 3) if p else np.nan,
            'et_over_p': round(et / p, 3) if p else np.nan,
            'q_spec_l_s_km2': round(avg('q_spec_l_s_km2'), 1),
            'p_ratio_to_documented': round(
                p / np.mean(doc['p_mm_yr']), 3),
            'climatology_consistent': bool(z['climatology_consistent'].all()),
            'note': ('area-weighted over '
                     f"{len(z)} of {len(cio.ZONE_CODES[zone])} subzones"),
        })
    return pd.DataFrame(rows)


def monthly_climatology(subzone_dirs, analysis_start, analysis_end,
                        climate_sample_days):
    """Mean monthly P, ET and Q per subzone, in mm/month.

    P and ET come from differencing the cumulative mass-balance columns
    month by month; Q likewise. Climate CSVs are not needed here — the mass
    balance already carries spatially-averaged P and ET, and using it keeps
    the three components mutually consistent.
    """
    frames = []
    for d in subzone_dirs:
        code = cio.subzone_code(d)
        zone = cio.zone_for_subzone(code)
        mb = cio.mass_balance(d)
        mb = mb[(mb['date'] >= pd.Timestamp(analysis_start)) &
                (mb['date'] < pd.Timestamp(analysis_end))]
        if mb.empty:
            continue

        m = mb.set_index('date')[['Cumulative_Precipitation', 'ET_cumulative',
                                  'Cumulative_Discharge']]
        # Monthly increment = last cumulative value of the month minus the
        # previous month's last value.
        monthly = m.resample('ME').last().diff().dropna()
        monthly.columns = ['p_mm', 'et_mm', 'q_mm']
        monthly['month'] = monthly.index.month
        clim = monthly.groupby('month')[['p_mm', 'et_mm', 'q_mm']].mean()
        clim = clim.reindex(range(1, 13))
        clim['szh'] = code
        clim['zone'] = zone
        frames.append(clim.reset_index())

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def figure_5_1_partition(df_sub, output_path):
    """Figure 5.1 — water balance partition per modelled subzone.

    A stacked bar of where each subzone's precipitation goes (ET split into
    its three components, plus discharge and storage change), normalised to
    % of P so the partition is comparable despite the precipitation problem.
    Percentages are the honest framing here: the absolute magnitudes are not
    citable, but the partition between fluxes still is.
    """
    if df_sub.empty:
        log.warning(" Figure 5.1: no data")
        return None

    d = df_sub.copy()
    components = [('canopy_evap_mm_yr', 'Canopy evaporation'),
                  ('transpiration_mm_yr', 'Transpiration'),
                  ('soil_evap_mm_yr', 'Soil evaporation'),
                  ('q_mm_yr', 'Discharge')]
    for col, _ in components:
        d[f'{col}_pct'] = 100.0 * d[col] / d['p_mm_yr']

    labels = [f"{int(r.szh)}\n{r.zone.capitalize()}" for r in d.itertuples()]
    colours = [plot_style.SEQUENTIAL_BLUES[1], plot_style.SEQUENTIAL_BLUES[2],
               plot_style.SEQUENTIAL_BLUES[3], plot_style.PALETTE_ORANGE]

    source = ColumnDataSource({
        'label': labels,
        **{col: d[f'{col}_pct'].tolist() for col, _ in components},
    })

    fig = figure(x_range=labels, width=900, height=520,
                 toolbar_location=None,
                 y_axis_label='Share of precipitation (%)',
                 title='Figure 5.1  Water balance partition by subzone')
    renderers = fig.vbar_stack([c for c, _ in components], x='label',
                               width=0.6, color=colours, source=source,
                               line_color='white', line_width=2)
    # Legend placed OUTSIDE the plot area: the bars reach 100% by
    # construction, so an in-plot legend occludes the tallest one.
    legend = Legend(items=[
        LegendItem(label=name, renderers=[r])
        for r, (_, name) in zip(renderers, components)
    ], location='center', orientation='vertical')
    legend.label_text_font_size = '10pt'
    fig.add_layout(legend, 'right')
    fig.y_range.start = 0
    plot_style.style_figure(fig)

    # Reported as a range across subzones, not pooled: SZH_2611's very high
    # precipitation would otherwise dominate a P-weighted mean and hide that
    # ET/P falls from 0.33 to 0.12 as modelled P rises.
    et_over_p = 100.0 * d['et_mm_yr'] / d['p_mm_yr']
    canopy_share = 100.0 * d['canopy_evap_mm_yr'] / d['et_mm_yr']
    stats = [('ET/P', f'{et_over_p.min():.0f}–{et_over_p.max():.0f}%'),
             ('Canopy share of ET',
              f'{canopy_share.min():.0f}–{canopy_share.max():.0f}%'),
             ('Subzones', f'{len(d)} of 36')]
    # The canopy clause is counted from the results.
    _n_canopy = int((canopy_share > 50).sum())
    caveat = ('Shown as shares of precipitation rather than absolute depths: '
              'the partition between fluxes is better constrained than the '
              'magnitudes, which follow the corrected precipitation forcing. '
              f'Canopy interception accounts for over half of evapotranspiration '
              f'in {_n_canopy} of {len(d)} subzones '
              f'({canopy_share.min():.0f}&ndash;{canopy_share.max():.0f}%), '
              'which is unusual for tropical vegetation.')

    layout = plot_style.figure_with_stats(fig, stats, caveat=caveat)
    target = Path(output_path) / 'figure_5_1_water_balance_partition.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


def _monthly_panel(d, code, zone, width=880, height=300, label_size='7pt'):
    """One subzone's mean monthly P, ET and Q as grouped bars."""
    x = [(MONTH_LABELS[m - 1], s)
         for m in range(1, 13) for s in ('P', 'ET', 'Q')]
    palette = {'P': plot_style.SEQUENTIAL_BLUES[3],
               'ET': plot_style.SEQUENTIAL_BLUES[1],
               'Q': plot_style.PALETTE_ORANGE}
    values, colours = [], []
    for m in range(1, 13):
        r = d[d['month'] == m]
        for series, col in (('P', 'p_mm'), ('ET', 'et_mm'), ('Q', 'q_mm')):
            values.append(float(r[col].iloc[0]) if len(r) else np.nan)
            colours.append(palette[series])
    source = ColumnDataSource({'x': x, 'value': values, 'colour': colours})
    fig = figure(x_range=FactorRange(*x), width=width, height=height,
                 toolbar_location=None, y_axis_label='mm month⁻¹',
                 title=f'SZH {code} ({zone.capitalize()} Cauca)')
    fig.vbar(x='x', top='value', width=0.9, source=source,
             fill_color='colour', line_color=None)
    fig.y_range.start = 0
    fig.xaxis.major_label_orientation = 1.0
    fig.xaxis.group_text_font_size = '9pt'
    fig.xaxis.major_label_text_font_size = label_size
    plot_style.style_figure(fig)
    return fig


def representative_subzone(df_monthly, zone):
    """The subzone whose monthly regime is closest to its zone's mean regime.

    Chosen on the SHAPE of the discharge year, not its magnitude: each
    subzone's monthly discharge is normalised by its own annual mean before
    comparison, so the selection is not simply the subzone nearest the zone's
    average yield. Returns (code, rmse) or (None, nan).

    This exists because one panel per subzone does not fit a thesis page at
    13 subzones and will not fit at 36. Rather than choose an illustrative
    subzone by eye, the choice is computed and reported.
    """
    z = df_monthly[df_monthly['zone'] == zone]
    if z.empty:
        return None, np.nan
    prof = {}
    for code in z['szh'].unique():
        d = z[z['szh'] == code].sort_values('month')
        q = d['q_mm'].to_numpy(dtype=float)
        if len(q) != 12 or not np.isfinite(q).all() or q.mean() == 0:
            continue
        prof[code] = q / q.mean()
    if not prof:
        return None, np.nan
    mean_prof = np.mean(list(prof.values()), axis=0)
    rmse = {c: float(np.sqrt(np.mean((v - mean_prof) ** 2)))
            for c, v in prof.items()}
    best = min(rmse, key=rmse.get)
    return best, rmse[best]


def figure_5_2_monthly(df_monthly, output_path):
    """Figure 5.2 — one representative subzone per modelled zone.

    The full per-subzone set is produced separately for the appendix by
    figure_appendix_monthly_all(); stacking all of them here produced a
    2,700 x 11,700 px image at 13 subzones that no page can carry, and the
    problem grows linearly toward 36.
    """
    if df_monthly.empty:
        log.warning(" Figure 5.2: no data")
        return None, []

    panels, chosen = [], []
    for zone in ('upper', 'middle', 'lower'):
        code, rmse = representative_subzone(df_monthly, zone)
        if code is None:
            log.info(f"   Figure 5.2: {zone} Cauca has no modelled subzone — "
                     f"omitted from the panel set")
            continue
        d = df_monthly[df_monthly['szh'] == code].sort_values('month')
        panels.append(_monthly_panel(d, code, zone))
        chosen.append({'zone': zone, 'szh': int(code),
                       'profile_rmse': round(rmse, 4),
                       'n_subzones_in_zone':
                           int(df_monthly[df_monthly['zone'] == zone]['szh'].nunique())})
        log.info(f"   Figure 5.2: {zone} Cauca represented by SZH {code} "
                 f"(closest monthly profile to the zone mean, RMSE {rmse:.3f})")

    if not panels:
        return None, []
    from bokeh.layouts import column as bk_column
    stacked = bk_column(*panels, background=plot_style.COLOUR_BACKGROUND)
    target = Path(output_path) / 'figure_5_2_monthly_water_balance.png'
    export_png(stacked, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target, chosen


# Appendix grids are laid out identically across Appendices C, D and E: a
# fixed number of equal-width columns, paginated so a grid never overruns the
# page. 4 x 6 = 24 panels a sheet, so more than 24 subzones take two sheets.
APPENDIX_COLUMNS = 4
APPENDIX_ROWS_PER_PAGE = 6


def figure_appendix_monthly_all(df_monthly, output_path,
                                n_cols=APPENDIX_COLUMNS,
                                max_rows=APPENDIX_ROWS_PER_PAGE):
    """Every modelled subzone's monthly water balance, paginated.

    Returns the list of files written. A single sheet keeps the original
    filename; several gain a _p1, _p2 suffix, and the appendix includes each
    in turn so no sheet runs off the page.
    """
    if df_monthly.empty:
        log.warning(" appendix monthly figure: no data")
        return []
    panels = []
    for code in sorted(df_monthly['szh'].unique()):
        d = df_monthly[df_monthly['szh'] == code].sort_values('month')
        panels.append(_monthly_panel(d, code, d['zone'].iloc[0],
                                     width=460, height=250, label_size='6pt'))

    from bokeh.layouts import gridplot
    from bokeh.layouts import column as bk_column
    rows = [panels[i:i + n_cols] for i in range(0, len(panels), n_cols)]
    # Pad the final row: an incomplete row lets gridplot size its columns
    # differently from the rows above, which is what made the grids look
    # ragged down the left-hand side.
    if rows and len(rows[-1]) < n_cols:
        rows[-1] = rows[-1] + [None] * (n_cols - len(rows[-1]))

    pages = [rows[i:i + max_rows] for i in range(0, len(rows), max_rows)] \
        if max_rows else [rows]
    stem = 'figure_A3_monthly_water_balance_all'
    written = []
    for i, chunk in enumerate(pages, 1):
        layout = bk_column(gridplot(chunk, toolbar_location=None),
                           background=plot_style.COLOUR_BACKGROUND)
        name = f'{stem}.png' if len(pages) == 1 else f'{stem}_p{i}.png'
        target = Path(output_path) / name
        export_png(layout, filename=str(target),
                   scale_factor=plot_style.EXPORT_SCALE_FACTOR)
        written.append(target)
        log.info(f" wrote {target}")
    log.info(f" {stem}: {len(panels)} subzones over {len(pages)} sheet(s), "
             f"{n_cols} columns, max {max_rows} rows per sheet")
    return written


def dry_season_months(subzone_dirs, analysis_start, analysis_end):
    """Months whose mean Q falls below DRY_SEASON_Q_FRACTION of the annual mean.

    Criterion: Q < 50% of the annual mean. If no month meets it, the empty
    set is reported with a warning; the criterion is not relaxed.
    """
    rows = []
    for d in subzone_dirs:
        code = cio.subzone_code(d)
        zone = cio.zone_for_subzone(code)
        _, _, dq = cio.load_subzone_discharge(d, cio.MODEL_ORIGIN,
                                              analysis_end, analysis_start)
        annual_mean = dq['Discharge'].mean()
        clim = dq.groupby(dq['date'].dt.month)['Discharge'].mean()
        pct = 100.0 * clim / annual_mean
        dry = [MONTH_LABELS[m - 1] for m in clim.index
               if clim[m] < cio.DRY_SEASON_Q_FRACTION * annual_mean]
        row = {'szh': code, 'zone': zone,
               'q_annual_mean_m3s': round(float(annual_mean), 3),
               'dry_season_months': ', '.join(dry) if dry else '(none)',
               'n_dry_season_months': len(dry),
               'min_month': MONTH_LABELS[int(pct.idxmin()) - 1],
               'min_month_pct_of_mean': round(float(pct.min()), 1)}
        row.update({f'pct_of_mean_{MONTH_LABELS[m - 1]}': round(float(pct[m]), 1)
                    for m in clim.index})
        rows.append(row)

    df = pd.DataFrame(rows)
    if (df['n_dry_season_months'] == 0).all():
        log.warning(
            f" dry-season criterion (Q < "
            f"{cio.DRY_SEASON_Q_FRACTION:.0%} of the annual mean) selects NO "
            f"month in any of the {len(df)} subzones. The lowest month "
            f"reaches {df['min_month_pct_of_mean'].min():.0f}% of the mean. "
            f"Section 5.2's 'which months fall below the threshold' is the "
            f"empty set — a consequence of excess precipitation plus "
            f"Chapter 4's excess-baseflow mechanism, not a Cauca finding.")
    return df


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--subzone_boundaries',
              default='../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp',
              show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True,
              help="Chapter 4's zone_pbias_uncertainty_bounds.csv.")
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True,
              help="Warm-up cutoff; '' disables.")
@click.option('--end_date', default='2021-01-01', show_default=True,
              help='Analysis end date (exclusive).')
@click.option('--climate_sample_days', default=30, show_default=True,
              help='Row sampling stride for the multi-GB climate CSVs.')
@click.option('--output_path', default='results',
              help='Where to write CSVs (figures go to plots/ inside it).')
@click.option('--skip_figures', is_flag=True, default=False,
              help='Compute tables only (no geckodriver/Firefox needed).')
def main(data_path, subzone_boundaries, uncertainty_bounds_path, unique_field,
         analysis_start_date, end_date, climate_sample_days, output_path,
         skip_figures):
    """Build Section 5.2's Table 5.3 and Figures 5.1-5.2."""
    out_dir = Path(output_path or data_path)
    plots_dir = out_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    subzone_dirs = cio.find_subzone_dirs(data_path, unique_field)
    boundaries = cio.load_subzone_boundaries(subzone_boundaries)
    areas = dict(zip(boundaries['szh'], boundaries['area_km2']))
    bounds = ub.load_zone_bounds(uncertainty_bounds_path)

    df_sub = subzone_water_balance(subzone_dirs, areas, bounds,
                                   analysis_start_date, end_date)
    table_5_3 = build_table_5_3(df_sub, bounds)
    df_monthly = monthly_climatology(subzone_dirs, analysis_start_date,
                                     end_date, climate_sample_days)
    df_dry = dry_season_months(subzone_dirs, analysis_start_date, end_date)

    for name, df in {
        'table_5_3_water_balance_by_zone.csv': table_5_3,
        'all_subzones_water_balance.csv': df_sub,
        'all_subzones_monthly_climatology.csv': df_monthly,
        'all_subzones_dry_season_months.csv': df_dry,
    }.items():
        target = out_dir / name
        df.round(4).to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    # The mass-balance vs discharge-series cross-check: two independent routes
    # to Q (spatially-averaged cumulative mm, versus outlet m3/s over the mask
    # area) must agree, and their agreeing is what validates the area, the
    # differencing and the discharge series together.
    #
    # The tolerance is RELATIVE, not absolute: Q spans 2,000-5,900 mm/yr
    # across these subzones, so a fixed mm/yr bound is tight on one and loose
    # on another. The residual is a uniform -0.02 to -0.03% on all four,
    # which is the definitional offset between the two windows (the mass
    # balance carries one extra 24 h step, ending 2020-12-31 against the
    # discharge file's 2020-12-30) plus 365.25-day rounding — not an error.
    worst_pct = df_sub['q_massbal_minus_series_pct'].abs().max()
    log.info(f" cross-check: max |mass-balance Q vs series Q/area| = "
             f"{worst_pct:.4f}% across {len(df_sub)} subzones "
             f"(max {df_sub['q_massbal_minus_series_mm_yr'].abs().max():.2f} mm/yr)")
    if worst_pct > CROSS_CHECK_TOLERANCE_PCT:
        log.warning(f" cross-check exceeded {CROSS_CHECK_TOLERANCE_PCT}% "
                    f"({worst_pct:.4f}%) — the mask area, the differencing or "
                    f"the discharge series disagree; investigate before using "
                    f"Table 5.3")

    if not df_sub['climatology_consistent'].all():
        bad = df_sub[~df_sub['climatology_consistent']]['szh'].tolist()
        log.warning(f" subzone(s) {bad} fall outside their documented zone "
                    f"climatology.")

    if not skip_figures:
        figure_5_1_partition(df_sub, plots_dir)
        _, representative = figure_5_2_monthly(df_monthly, plots_dir)
        figure_appendix_monthly_all(df_monthly, plots_dir)
        # Which subzone stands for each zone in Figure 5.2 is a computed
        # choice, so it is written out and cited in the caption rather than
        # left to the figure alone.
        if representative:
            pd.DataFrame(representative).to_csv(
                out_dir / 'figure_5_2_representative_subzones.csv', index=False)
            log.info(" wrote figure_5_2_representative_subzones.csv")

    print('\n--- Table 5.3 ---')
    print(table_5_3[['zone', 'n_subzones_modelled', 'p_mm_yr', 'et_mm_yr',
                     'q_mm_yr', 'storage_change_mm_yr', 'runoff_coef',
                     'et_over_p', 'documented_p_mm_yr',
                     'p_ratio_to_documented', 'climatology_consistent',
                     'uncertainty_label']].to_string(index=False))
    print('\n--- dry-season months (criterion: Q < 50% of annual mean) ---')
    print(df_dry[['szh', 'zone', 'dry_season_months', 'min_month',
                  'min_month_pct_of_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
