# -*- coding: utf-8 -*-
"""==============================================================================
Title          :enso_analysis.py
Description    :Discharge anomalies for the four ENSO reference events, and
               annual discharge 1990-2020 with the events marked (Figure
               5.3). Sections 5.2 and 5.5.
Author         :Luis FP Velasquez
Outputs        :all_subzones_enso_anomalies.csv, enso_anomalies_by_zone.csv,
               plots/figure_5_3_annual_discharge_enso.png
Usage          :python enso_analysis.py --data_path=/path/to/cauca_runs --output_path=results
                [--oni_path=<NOAA CPC ONI csv>]

Reference events: 1997-98 and 2015-16 (strong El Nino), 1999-2000 and
2010-11 (La Nina). El Nino is expected to reduce rainfall and discharge and
La Nina to increase them (Chapter 3); the script reports whether the
modelled anomalies have the expected sign. No ONI series was used for the
thesis figure. If one is given with --oni_path (NOAA CPC format: year,
month or season, ONI value) it is drawn as a separate panel.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd
from bokeh.io import export_png
from bokeh.models import Legend, LegendItem, Span
from bokeh.plotting import figure

import cauca_io as cio
import plot_style
import uncertainty_bounds as ub

log = cio.setup_logging()
logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)

# Expected sign of the discharge anomaly, from chapter3.tex's study-area
# section (Poveda 2011): El Nino -> decrease, La Nina -> increase.
EXPECTED_SIGN = {'el_nino': -1, 'la_nina': +1}


def annual_by_zone(subzone_dirs, analysis_start, analysis_end):
    """Annual mean discharge per subzone and per zone."""
    frames = []
    for d in subzone_dirs:
        code, zone, dq = cio.load_subzone_discharge(
            d, cio.MODEL_ORIGIN, analysis_end, analysis_start)
        if dq.empty:
            continue
        a = dq.groupby(dq['date'].dt.year)['Discharge'].agg(['mean', 'count'])
        a = a[a['count'] >= 365]
        frames.append(pd.DataFrame({'szh': code, 'zone': zone,
                                    'year': a.index,
                                    'q_mean_m3s': a['mean'].to_numpy()}))
    return (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=['szh', 'zone', 'year', 'q_mean_m3s']))


def enso_anomalies(df_annual, bounds, group_column='zone'):
    """Discharge anomaly for each ENSO year-pair, as % of the record mean.

    An event spanning two calendar years (e.g. the 1997-98 El Nino) is
    averaged across both. The sign check compares the
    modelled anomaly against the documented expectation.
    """
    rows = []
    groups = (cio.ZONE_ORDER if group_column == 'zone'
              else sorted(df_annual[group_column].unique()))

    for g in groups:
        d = df_annual[df_annual[group_column] == g]
        label = (f'{g.capitalize()} Cauca' if group_column == 'zone'
                 else f'SZH {g}')
        zone = (g if group_column == 'zone'
                else (d['zone'].iloc[0] if len(d) else None))

        if d.empty:
            log.warning(f" ENSO: {label} has no modelled subzone — anomalies "
                        f"not computable")
            for phase, pairs in cio.ENSO_YEARS.items():
                for pair in pairs:
                    rows.append({'group': label, 'phase': phase,
                                 'event': '-'.join(str(y) for y in pair),
                                 'anomaly_pct': np.nan,
                                 'sign_as_expected': None,
                                 'note': cio.NOT_COMPUTABLE_TEXT,
                                 **ub.bound_columns(bounds, zone)})
            continue

        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        record_mean = float(series.mean())

        for phase, pairs in cio.ENSO_YEARS.items():
            for pair in pairs:
                available = [y for y in pair if y in series.index]
                if not available:
                    log.warning(f" {label}: no complete year in "
                                f"{'-'.join(str(y) for y in pair)}")
                    anomaly, note = np.nan, 'no complete year in the event'
                else:
                    event_mean = float(series.loc[available].mean())
                    anomaly = 100.0 * (event_mean - record_mean) / record_mean
                    note = (f"mean of {', '.join(str(y) for y in available)}"
                            if len(available) == len(pair)
                            else f"only {', '.join(str(y) for y in available)} "
                                 f"available")
                expected = EXPECTED_SIGN[phase]
                rows.append({
                    'group': label,
                    'phase': phase,
                    'event': '-'.join(str(y) for y in pair),
                    'expected_direction': ('decrease' if expected < 0
                                           else 'increase'),
                    'anomaly_pct': (round(anomaly, 2)
                                    if np.isfinite(anomaly) else np.nan),
                    'sign_as_expected': (bool(np.sign(anomaly) == expected)
                                         if np.isfinite(anomaly) else None),
                    'record_mean_m3s': round(record_mean, 3),
                    'note': note,
                    **ub.bound_columns(bounds, zone),
                })

    df = pd.DataFrame(rows)
    checked = df[df['sign_as_expected'].notna()]
    if len(checked):
        # sign_as_expected carries None for not-computable rows, so the column
        # is object dtype and `~column` would do bitwise negation on ints
        # rather than logical negation. .eq(False) is correct for both dtypes.
        n_ok = int(checked['sign_as_expected'].eq(True).sum())
        log.info(f" ENSO sign check: {n_ok} of {len(checked)} event-group "
                 f"combinations carry the documented direction")
        wrong = checked[checked['sign_as_expected'].eq(False)]
        for _, r in wrong.iterrows():
            log.warning(f" {r['group']} {r['event']} ({r['phase']}): anomaly "
                        f"{r['anomaly_pct']:+.2f}% does NOT match the expected "
                        f"{r['expected_direction']}")
    return df


def load_oni(oni_path):
    """Load a NOAA CPC ONI series, if supplied.

    Accepts either a long format (columns containing 'year' and a value
    column) or the CPC's wide seasonal table. Returns a DataFrame
    ['year', 'oni'] of annual means, or None.
    """
    if not oni_path:
        log.warning(
            " no ONI series supplied (--oni_path); Figure 5.3 is drawn "
            "without the ENSO index panel. The ONI series can be downloaded "
            "from NOAA CPC.")
        return None

    path = Path(oni_path)
    if not path.exists():
        log.warning(f" --oni_path {path} does not exist; overlay skipped")
        return None

    raw = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in raw.columns}
    year_col = next((cols[c] for c in cols if 'year' in c or c == 'yr'), None)
    if year_col is None:
        log.warning(f" {path}: no year column found; overlay skipped")
        return None

    value_cols = [c for c in raw.columns
                  if c != year_col and pd.api.types.is_numeric_dtype(raw[c])]
    if not value_cols:
        log.warning(f" {path}: no numeric value column found; overlay skipped")
        return None

    df = pd.DataFrame({'year': raw[year_col].astype(int),
                       'oni': raw[value_cols].mean(axis=1)})
    df = df.groupby('year', as_index=False)['oni'].mean()
    log.info(f" ONI loaded from {path}: {len(df)} years "
             f"({df['year'].min()}-{df['year'].max()})")
    return df


def figure_5_3(df_annual, df_oni, output_path):
    """Figure 5.3 — annual discharge 1990-2020 per zone, with the ENSO years
    shaded and an ONI overlay when available.

    Discharge is shown as % of each zone's own record mean. A second y-axis
    is not used for ONI: two measures on two scales in one frame
    is the single most misleading chart convention. Instead the ONI appears as
    its own aligned panel underneath when supplied.
    """
    if df_annual.empty:
        log.warning(" Figure 5.3: no data")
        return None

    zones = [z for z in cio.ZONE_ORDER if z in set(df_annual['zone'])]
    fig = figure(width=1000, height=420, toolbar_location=None,
                 x_axis_label='Year',
                 y_axis_label='Annual mean discharge (% of record mean)',
                 title='Figure 5.3  Annual discharge and ENSO events')

    # ENSO events as shaded spans, drawn first so the lines sit above them.
    for phase, pairs in cio.ENSO_YEARS.items():
        colour = (plot_style.PALETTE_ORANGE if phase == 'el_nino'
                  else plot_style.PALETTE_BLUE_LIGHT)
        for pair in pairs:
            for year in pair:
                fig.add_layout(Span(location=year, dimension='height',
                                    line_color=colour, line_width=14,
                                    line_alpha=0.28))

    items = []
    for zone in zones:
        d = df_annual[df_annual['zone'] == zone]
        series = d.groupby('year')['q_mean_m3s'].mean().sort_index()
        pct = 100.0 * series / series.mean()
        colour = plot_style.GROUP_COLOURS[zone]
        r = fig.line(series.index.to_numpy(), pct.to_numpy(),
                     line_width=2, color=colour)
        fig.scatter(series.index.to_numpy(), pct.to_numpy(), size=6,
                    color=colour, line_color='white', line_width=1)
        items.append(LegendItem(label=f'{zone.capitalize()} Cauca',
                                renderers=[r]))

    fig.add_layout(Span(location=100, dimension='width',
                        line_color=plot_style.COLOUR_THIRD,
                        line_dash='dotted', line_alpha=0.5))
    legend = Legend(items=items, location='center', orientation='vertical')
    legend.label_text_font_size = '10pt'
    fig.add_layout(legend, 'right')
    plot_style.style_figure(fig)

    panels = [fig]
    if df_oni is not None:
        oni = df_oni[(df_oni['year'] >= int(df_annual['year'].min())) &
                     (df_oni['year'] <= int(df_annual['year'].max()))]
        fig_oni = figure(width=1000, height=200, toolbar_location=None,
                         x_axis_label='Year', x_range=fig.x_range,
                         y_axis_label='ONI (°C)',
                         title='Oceanic Niño Index (annual mean)')
        colours = [plot_style.PALETTE_ORANGE if v > 0
                   else plot_style.PALETTE_BLUE_MEDIUM for v in oni['oni']]
        fig_oni.vbar(x=oni['year'].to_numpy(), top=oni['oni'].to_numpy(),
                     width=0.7, fill_color=colours, line_color=None)
        fig_oni.add_layout(Span(location=0, dimension='width',
                                line_color=plot_style.COLOUR_THIRD,
                                line_alpha=0.6))
        plot_style.style_figure(fig_oni)
        panels.append(fig_oni)

    caveat = ('Shaded bands are the four fixed ENSO reference events '
              '(orange = El Ni&ntilde;o, blue = La Ni&ntilde;a). Discharge is '
              'normalised to each zone&rsquo;s own record mean, so the panel '
              'shows relative variability, not magnitude.')
    if df_oni is None:
        caveat += (' No Oceanic Ni&ntilde;o Index series is overlaid; the '
                   'events are marked from their published dates.')

    stats = [('Zones with data', f'{len(zones)} of 3'),
             ('Years', f"{df_annual['year'].min()}–{df_annual['year'].max()}"),
             ('ONI overlay', 'present' if df_oni is not None else 'absent')]

    from bokeh.layouts import column as bk_column
    layout = bk_column(plot_style.figure_with_stats(fig, stats, caveat=caveat),
                       *panels[1:], background=plot_style.COLOUR_BACKGROUND)
    target = Path(output_path) / 'figure_5_3_annual_discharge_enso.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True)
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--oni_path', default=None,
              help='NOAA CPC ONI series CSV. Omitted -> Figure 5.3 is drawn '
                   'without the overlay and says so.')
@click.option('--output_path', default='results')
@click.option('--skip_figures', is_flag=True, default=False)
def main(data_path, uncertainty_bounds_path, unique_field, analysis_start_date,
         end_date, oni_path, output_path, skip_figures):
    """Build the ENSO-year anomalies and Figure 5.3."""
    out_dir = Path(output_path or data_path)
    plots_dir = out_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    subzone_dirs = cio.find_subzone_dirs(data_path, unique_field)
    bounds = ub.load_zone_bounds(uncertainty_bounds_path)

    df_annual = annual_by_zone(subzone_dirs, analysis_start_date, end_date)
    df_zone = enso_anomalies(df_annual, bounds, 'zone')
    df_sub = enso_anomalies(df_annual, bounds, 'szh')
    df_oni = load_oni(oni_path)

    for name, df in {
        'enso_anomalies_by_zone.csv': df_zone,
        'all_subzones_enso_anomalies.csv': df_sub,
    }.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    if not skip_figures:
        figure_5_3(df_annual, df_oni, plots_dir)

    print('\n--- ENSO anomalies by zone (% of record mean) ---')
    print(df_zone[['group', 'phase', 'event', 'expected_direction',
                   'anomaly_pct', 'sign_as_expected',
                   'note']].to_string(index=False))
    print('\n--- per subzone ---')
    print(df_sub[['group', 'phase', 'event', 'anomaly_pct',
                  'sign_as_expected']].to_string(index=False))


if __name__ == '__main__':
    main()
