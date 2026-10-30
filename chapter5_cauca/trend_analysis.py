# -*- coding: utf-8 -*-
"""==============================================================================
Title          :trend_analysis.py
Description    :Mann-Kendall trend tests with Sen's slope, drought years and
               their frequency, the minimum detectable trend, and Figure
               5.7. Section 5.5.
Author         :Luis FP Velasquez
Outputs        :table_5_6_mann_kendall_by_zone.csv,
               all_subzones_annual_discharge.csv, all_subzones_mann_kendall.csv,
               all_subzones_drought_years.csv, drought_years_by_zone.csv,
               plots/figure_5_7_trends_and_droughts.png
Usage          :python trend_analysis.py --data_path=/path/to/cauca_runs --output_path=results

A drought year is one whose annual mean discharge is below 80% of the
record mean; drought frequency is compared before and after 2005. The
minimum detectable trend is derived from the zone's uncertainty interval
and is reported as not computable where that interval is unavailable.
Flood frequency is not computed, because the uncalibrated model is known to
underestimate peaks.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pymannkendall as mk
from bokeh.io import export_png
from bokeh.layouts import column as bk_column
from bokeh.models import ColumnDataSource, Legend, LegendItem, Span
from bokeh.plotting import figure

import cauca_io as cio
import plot_style
import uncertainty_bounds as ub

log = cio.setup_logging()
logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)


def annual_series(subzone_dirs, analysis_start, analysis_end):
    """Annual mean discharge per subzone. DataFrame ['szh','zone','year','q']."""
    frames = []
    for d in subzone_dirs:
        code, zone, dq = cio.load_subzone_discharge(
            d, cio.MODEL_ORIGIN, analysis_end, analysis_start)
        if dq.empty:
            continue
        annual = (dq.groupby(dq['date'].dt.year)['Discharge']
                    .agg(['mean', 'count']).reset_index())
        annual.columns = ['year', 'q_mean_m3s', 'n_days']
        # A partial year would bias both the trend and the drought test.
        incomplete = annual[annual['n_days'] < 365]
        if len(incomplete):
            log.info(f"   {d.name}: dropping {len(incomplete)} incomplete "
                     f"year(s) {incomplete['year'].tolist()} "
                     f"({incomplete['n_days'].tolist()} days)")
            annual = annual[annual['n_days'] >= 365]
        annual['szh'] = code
        annual['zone'] = zone
        frames.append(annual)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def mann_kendall_table(df_annual, bounds, group_column='zone'):
    """Table 5.6 — Mann-Kendall and Sen's slope per zone (and per subzone).

    Run on the zone's area-unweighted mean annual series across its modelled
    subzones. A zone with no modelled subzone gets an explicit not-computable
    row rather than being dropped.
    """
    rows = []
    groups = (cio.ZONE_ORDER if group_column == 'zone'
              else sorted(df_annual[group_column].unique()))

    for g in groups:
        d = df_annual[df_annual[group_column] == g]
        label = (f'{g.capitalize()} Cauca' if group_column == 'zone' else f'SZH {g}')
        zone = g if group_column == 'zone' else d['zone'].iloc[0] if len(d) else None

        if d.empty:
            log.warning(f" Table 5.6: {label} has no modelled subzone — "
                        f"trend not computable")
            rows.append({'group': label, 'n_subzones': 0, 'n_years': 0,
                         'sens_slope_m3s_per_decade': np.nan,
                         'pct_change_per_decade': np.nan,
                         'z_statistic': np.nan, 'p_value': np.nan,
                         'significance': cio.NOT_COMPUTABLE_TEXT,
                         'trend': cio.NOT_COMPUTABLE_TEXT,
                         'min_detectable_pct_per_decade': np.nan,
                         'exceeds_noise_floor': None,
                         **ub.bound_columns(bounds, zone)})
            continue

        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        n_years = len(series)
        if n_years < 10:
            log.warning(f" {label}: only {n_years} complete year(s) — a "
                        f"Mann-Kendall result would not be meaningful")

        result = mk.original_test(series.to_numpy(), alpha=cio.TREND_SIGNIFICANCE_P)
        # Sen's slope is per time step (here: per year) in the series' units.
        slope_per_decade = result.slope * 10.0
        mean_q = float(series.mean())
        pct_per_decade = 100.0 * slope_per_decade / mean_q if mean_q else np.nan

        floor = ub.noise_floor_pct_per_decade(bounds, zone, n_years)
        exceeds = (bool(abs(pct_per_decade) > floor)
                   if np.isfinite(floor) and np.isfinite(pct_per_decade) else None)

        rows.append({
            'group': label,
            'n_subzones': d['szh'].nunique(),
            'n_years': n_years,
            'year_start': int(series.index.min()),
            'year_end': int(series.index.max()),
            'q_mean_m3s': round(mean_q, 3),
            'sens_slope_m3s_per_decade': round(slope_per_decade, 4),
            'pct_change_per_decade': round(pct_per_decade, 3),
            'z_statistic': round(result.z, 4),
            'p_value': round(result.p, 5),
            'significance': ('significant' if result.p < cio.TREND_SIGNIFICANCE_P
                             else 'not significant'),
            'trend': result.trend,
            'min_detectable_pct_per_decade': (round(floor, 3)
                                              if np.isfinite(floor) else np.nan),
            'exceeds_noise_floor': exceeds,
            **ub.bound_columns(bounds, zone),
        })

        if exceeds is None:
            log.warning(
                f" {label}: trend is {pct_per_decade:+.2f}%/decade "
                f"(p={result.p:.4f}), but the minimum detectable trend is "
                f"{cio.NOT_COMPUTABLE_TEXT} because this zone has no "
                f"uncertainty interval. Whether the trend is distinguishable "
                f"from model uncertainty CANNOT be stated.")
        elif not exceeds:
            log.warning(
                f" {label}: trend {pct_per_decade:+.2f}%/decade does NOT "
                f"exceed the {floor:.2f}%/decade noise floor — must not be "
                f"reported as a finding.")
    return pd.DataFrame(rows)


def drought_years(df_annual, group_column='zone'):
    """Drought years and their frequency, per zone.

    A drought year is one whose annual mean discharge is below
    DROUGHT_YEAR_FRACTION of the record mean.
    """
    rows = []
    for g in (cio.ZONE_ORDER if group_column == 'zone'
              else sorted(df_annual[group_column].unique())):
        d = df_annual[df_annual[group_column] == g]
        label = (f'{g.capitalize()} Cauca' if group_column == 'zone'
                 else f'SZH {g}')
        if d.empty:
            rows.append({'group': label, 'n_years': 0,
                         'n_drought_years': np.nan,
                         'drought_years': cio.NOT_COMPUTABLE_TEXT,
                         'pct_of_record': np.nan,
                         'n_first_half': np.nan, 'n_second_half': np.nan,
                         'direction': cio.NOT_COMPUTABLE_TEXT})
            continue

        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        threshold = cio.DROUGHT_YEAR_FRACTION * series.mean()
        droughts = series[series < threshold]
        first = [y for y in droughts.index if y < cio.DROUGHT_SPLIT_YEAR]
        second = [y for y in droughts.index if y >= cio.DROUGHT_SPLIT_YEAR]

        rows.append({
            'group': label,
            'n_years': len(series),
            'threshold_m3s': round(float(threshold), 3),
            'n_drought_years': len(droughts),
            'drought_years': ', '.join(str(y) for y in droughts.index) or '(none)',
            'pct_of_record': round(100.0 * len(droughts) / len(series), 1),
            'min_year': int(series.idxmin()),
            'min_year_pct_of_mean': round(
                100.0 * float(series.min()) / float(series.mean()), 1),
            'n_first_half': len(first),
            'n_second_half': len(second),
            'first_half_years': f'{series.index.min()}-{cio.DROUGHT_SPLIT_YEAR - 1}',
            'second_half_years': f'{cio.DROUGHT_SPLIT_YEAR}-{series.index.max()}',
            'direction': ('increased' if len(second) > len(first)
                          else 'decreased' if len(second) < len(first)
                          else 'unchanged'),
        })
    return pd.DataFrame(rows)


def figure_5_7(df_annual, df_trend, df_drought, output_path):
    """Figure 5.7 (new) — annual discharge with Sen's slope, plus a drought
    timeline. Two panels, one row per zone that has data.

    Panel A: annual mean discharge per zone, normalised to its own record mean
    so zones with very different magnitudes are comparable on one axis, with
    each zone's Sen's slope drawn over it.
    Panel B: drought years (below 80% of the record mean) as a timeline, with
    the 2005 split marked.
    """
    if df_annual.empty:
        log.warning(" Figure 5.7: no data")
        return None

    zones = [z for z in cio.ZONE_ORDER if z in set(df_annual['zone'])]

    # --- Panel A: normalised annual series + Sen's slope ---
    fig_a = figure(width=1000, height=420, toolbar_location=None,
                   x_axis_label='Year',
                   y_axis_label='Annual mean discharge (% of record mean)',
                   title='Figure 5.7a  Annual discharge and Sen’s slope by zone')
    items = []
    for zone in zones:
        d = df_annual[df_annual['zone'] == zone]
        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        pct = 100.0 * series / series.mean()
        colour = plot_style.GROUP_COLOURS[zone]
        r = fig_a.line(series.index.to_numpy(), pct.to_numpy(),
                       line_width=2, color=colour)
        fig_a.scatter(series.index.to_numpy(), pct.to_numpy(), size=6,
                      color=colour, line_color='white', line_width=1)

        row = df_trend[df_trend['group'] == f'{zone.capitalize()} Cauca']
        if len(row) and np.isfinite(row['pct_change_per_decade'].iloc[0]):
            slope_decade = float(row['pct_change_per_decade'].iloc[0])
            years = series.index.to_numpy()
            mid_y, mid_x = 100.0, years.mean()
            fit = mid_y + slope_decade / 10.0 * (years - mid_x)
            fig_a.line(years, fit, line_width=2, line_dash='dashed',
                       color=colour)
        items.append(LegendItem(label=f'{zone.capitalize()} Cauca',
                                renderers=[r]))

    fig_a.add_layout(Span(location=100, dimension='width',
                          line_color=plot_style.COLOUR_THIRD,
                          line_dash='dotted', line_alpha=0.5, line_width=1))
    legend_a = Legend(items=items, location='center', orientation='vertical')
    legend_a.label_text_font_size = '10pt'
    fig_a.add_layout(legend_a, 'right')
    plot_style.style_figure(fig_a)

    # --- Panel B: drought-year timeline ---
    # Share panel A's x_range so the two panels line up year-for-year; an
    # unlinked categorical/linear pair silently drifts apart.
    fig_b = figure(width=1000, height=260, toolbar_location=None,
                   x_axis_label='Year', x_range=fig_a.x_range,
                   y_range=[f'{z.capitalize()} Cauca' for z in reversed(zones)],
                   title='Figure 5.7b  Drought years '
                         '(annual mean discharge below 80% of the record mean)')
    for zone in zones:
        d = df_annual[df_annual['zone'] == zone]
        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        threshold = cio.DROUGHT_YEAR_FRACTION * series.mean()
        droughts = series[series < threshold]
        label = f'{zone.capitalize()} Cauca'
        # All years as recessive ticks, drought years emphasised.
        fig_b.scatter(series.index.to_numpy(), [label] * len(series),
                      size=7, marker='dash', angle=1.5708,
                      color=plot_style.COLOUR_NOT_RUN_LINE)
        if len(droughts):
            src = ColumnDataSource({'year': droughts.index.to_numpy(),
                                    'zone': [label] * len(droughts)})
            fig_b.scatter(x='year', y='zone', source=src, size=13,
                          marker='circle', fill_color=plot_style.PALETTE_ORANGE,
                          line_color='white', line_width=1.5)
    fig_b.add_layout(Span(location=cio.DROUGHT_SPLIT_YEAR - 0.5,
                          dimension='height',
                          line_color=plot_style.COLOUR_THIRD,
                          line_dash='dashed', line_width=1.5, line_alpha=0.7))
    plot_style.style_figure(fig_b)

    # Stats and caveat computed from the results.
    first = int(df_drought['n_first_half'].sum(skipna=True) or 0)
    second = int(df_drought['n_second_half'].sum(skipna=True) or 0)
    computable = df_trend[df_trend['exceeds_noise_floor'].notna()]
    stats = [
        ('Zones with data', f'{len(zones)} of 3'),
        ('Drought years', f'{first} pre-2005 / {second} post-2005'),
        ('Trends above noise floor',
         # .eq(True) rather than .sum(): the column carries None for
         # not-computable zones, making it object dtype.
         f'{int(computable["exceeds_noise_floor"].eq(True).sum())} of {len(computable)}'
         if len(computable) else cio.NOT_COMPUTABLE_TEXT),
    ]
    # The noise floor is stated from the computed values.
    _floors = []
    for _z in ('Upper Cauca', 'Middle Cauca', 'Lower Cauca'):
        _r = df_trend[df_trend['group'] == _z] if len(df_trend) else df_trend
        if len(_r) and pd.notna(_r.iloc[0].get('min_detectable_pct_per_decade')):
            _floors.append(f"{_z.split()[0]} "
                           f"{float(_r.iloc[0]['min_detectable_pct_per_decade']):.1f}%")
    _floor_txt = ('Minimum detectable trend, from each zone&rsquo;s '
                  'percent-bias interval: ' + ', '.join(_floors) +
                  ' per decade. ') if _floors else ''
    caveat = (
        'Dashed lines are Sen&rsquo;s slopes. ' + _floor_txt +
        'A slope below its zone&rsquo;s floor cannot be distinguished from '
        'model uncertainty, whether or not it reaches statistical '
        'significance. Flood frequency is not reported: the uncalibrated '
        'model underestimates peak flows.')

    layout = bk_column(plot_style.figure_with_stats(fig_a, stats, caveat=caveat),
                       fig_b, background=plot_style.COLOUR_BACKGROUND)
    target = Path(output_path) / 'figure_5_7_trends_and_droughts.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True,
              help="Warm-up cutoff; '' disables.")
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--output_path', default='results')
@click.option('--skip_figures', is_flag=True, default=False)
def main(data_path, uncertainty_bounds_path, unique_field,
         analysis_start_date, end_date, output_path, skip_figures):
    """Build Section 5.5's Table 5.6, drought statistics and Figure 5.7."""
    out_dir = Path(output_path or data_path)
    plots_dir = out_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    subzone_dirs = cio.find_subzone_dirs(data_path, unique_field)
    bounds = ub.load_zone_bounds(uncertainty_bounds_path)

    df_annual = annual_series(subzone_dirs, analysis_start_date, end_date)
    log.info(f" annual series: {df_annual['szh'].nunique()} subzones, "
             f"{df_annual['year'].nunique()} complete years "
             f"({df_annual['year'].min()}-{df_annual['year'].max()})")

    table_5_6 = mann_kendall_table(df_annual, bounds, 'zone')
    per_subzone = mann_kendall_table(df_annual, bounds, 'szh')
    df_drought = drought_years(df_annual, 'zone')
    df_drought_sub = drought_years(df_annual, 'szh')

    for name, df in {
        'table_5_6_mann_kendall_by_zone.csv': table_5_6,
        'all_subzones_mann_kendall.csv': per_subzone,
        'drought_years_by_zone.csv': df_drought,
        'all_subzones_drought_years.csv': df_drought_sub,
        'all_subzones_annual_discharge.csv': df_annual,
    }.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    log.info(" flood frequency not computed: flood statistics from an "
             "uncalibrated model with known peak underestimation would be "
             "misleading")

    if not skip_figures:
        figure_5_7(df_annual, table_5_6, df_drought, plots_dir)

    print('\n--- Table 5.6 (Mann-Kendall by zone) ---')
    print(table_5_6[['group', 'n_subzones', 'n_years',
                     'sens_slope_m3s_per_decade', 'pct_change_per_decade',
                     'z_statistic', 'p_value', 'significance', 'trend',
                     'min_detectable_pct_per_decade',
                     'exceeds_noise_floor']].to_string(index=False))
    print('\n--- Mann-Kendall per subzone ---')
    print(per_subzone[['group', 'n_years', 'pct_change_per_decade', 'p_value',
                       'significance', 'trend']].to_string(index=False))
    print('\n--- drought years by zone ---')
    print(df_drought[['group', 'n_years', 'n_drought_years', 'drought_years',
                      'pct_of_record', 'n_first_half', 'n_second_half',
                      'direction']].to_string(index=False))


if __name__ == '__main__':
    main()
