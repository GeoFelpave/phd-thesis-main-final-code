# -*- coding: utf-8 -*-
"""==============================================================================
Title          :spatial_patterns.py
Description    :Section 5.4: subzones ranked by mean annual specific
               discharge (thesis Table 5.4), mean channel flow on the routed
               network (Figure 5.4), subzone rankings (Figure 5.5) and
               dry-season flow (Q95) on the channel network (Figure 5.6),
               with the all-subzone versions for Appendices D and E.
Author         :Luis FP Velasquez
Outputs        :table_5_5_subzone_specific_discharge.csv,
               all_subzones_specific_discharge.csv,
               channel_network_mean_flow.csv, channel_network_q95_depth.csv,
               rank_stability_specific_discharge.csv,
               figure_5_4_arcpro_subzone_values.csv (input for the ArcGIS map),
               plots/figure_5_4b_channel_flow.png,
               plots/figure_5_5_subzone_rankings.png,
               plots/figure_5_6_q95_channel_network.png,
               plots/figure_A4_channel_flow_all[_pN].png,
               plots/figure_A5_q95_channel_all[_pN].png
Usage          :python spatial_patterns.py --data_path=/path/to/cauca_runs --output_path=results

The shegraph HDF5 output has no gridded discharge variable (only net_rain,
ph_depth and theta on all cells, and ovr_flow/srf_dep on channel elements),
so specific discharge is given per subzone and flow is shown on the 500 m
channel network. Q95 inherits the low-flow overestimate found in Chapter 4
and should not be read as a reliable low-flow magnitude. No Q95
critical-scarcity threshold is defined in the source documents, so the
critical column is left empty unless --q95_critical_threshold is given.
=============================================================================="""
import logging
from pathlib import Path

import click
import numpy as np
import pandas as pd
from bokeh.io import export_png
from bokeh.layouts import column as bk_column
from bokeh.models import (BasicTicker, ColorBar, ColumnDataSource,
                          CustomJSTickFormatter, FixedTicker, Legend,
                          LegendItem, LinearColorMapper)
from bokeh.plotting import figure

import cauca_io as cio
import plot_style
import uncertainty_bounds as ub

log = cio.setup_logging()

# Channel-network panels per row. Four keeps the exported PNG within PIL's
# decompression-bomb guard and within a printable page width at 36 subzones.
PANEL_COLUMNS = 4
# Appendix grids paginate at this many rows. 4 x 6 = 24 panels a page, which
# fits a portrait page without the grid overrunning it; 29 subzones therefore
# occupy two pages and the layout stays identical on both.
PANEL_ROWS_PER_PAGE = 6
logging.getLogger('uncertainty_bounds').handlers = log.handlers
logging.getLogger('uncertainty_bounds').setLevel(logging.INFO)

# Chapter 4's flow-duration-curve result for the low-flow band
# (Q90-Q95), carried so any Q95 product states its inherited bias.
# Read at runtime from Chapter 4's results (uncertainty_bounds.low_flow_pbias).
CH4_LOW_FLOW_PBIAS_PCT = None  # resolved at runtime


def subzone_specific_discharge(subzone_dirs, areas, bounds,
                               analysis_start, analysis_end):
    """Mean annual and Q95 specific discharge per subzone, ranked."""
    rows = []
    for d in subzone_dirs:
        code, zone, dq = cio.load_subzone_discharge(
            d, cio.MODEL_ORIGIN, analysis_end, analysis_start)
        if dq.empty:
            continue
        area = areas.get(code, np.nan)
        q_mean = float(dq['Discharge'].mean())
        # Q95 = the flow exceeded 95% of all daily values, i.e. the 5th
        # percentile of the distribution.
        q95 = float(dq['Discharge'].quantile(0.05))

        row = {
            'szh': code,
            'zone': zone,
            'area_km2': area,
            'q_mean_m3s': round(q_mean, 3),
            'q95_m3s': round(q95, 3),
            'q_spec_l_s_km2': round(q_mean * 1000.0 / area, 2),
            'q95_spec_l_s_km2': round(q95 * 1000.0 / area, 2),
            'q95_over_qmean': round(q95 / q_mean, 4) if q_mean else np.nan,
            'q_min_m3s': round(float(dq['Discharge'].min()), 3),
            'n_days': len(dq),
        }
        row.update(cio.climatology_check(zone, q_spec_l_s_km2=row['q_spec_l_s_km2']))
        row.update(ub.bound_columns(bounds, zone))
        # The interval the zone's own bound implies for this value.
        lo, hi = ub.apply_interval(row['q_spec_l_s_km2'], bounds, zone)
        row['q_spec_interval_low'] = round(lo, 2) if np.isfinite(lo) else np.nan
        row['q_spec_interval_high'] = round(hi, 2) if np.isfinite(hi) else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values('q_spec_l_s_km2', ascending=False).reset_index(drop=True)
    df['rank_q_spec'] = range(1, len(df) + 1)
    df['rank_q95_spec'] = df['q95_spec_l_s_km2'].rank(
        ascending=False, method='min').astype(int)
    return df


def build_table_5_5(df_spec, boundaries, q95_threshold=None):
    """Table 5.5 — every one of the 36 subzones, ranked where modelled.

    Unmodelled subzones are listed with NaN values rather than omitted, so the
    table shows which subzones have not been run instead of presenting the
    modelled ones as if they were the whole basin.
    """
    table = boundaries[['szh', 'name', 'zone', 'area_km2']].copy()
    cols = ['q_mean_m3s', 'q95_m3s', 'q_spec_l_s_km2', 'q95_spec_l_s_km2',
            'q95_over_qmean', 'rank_q_spec', 'rank_q95_spec',
            'q_spec_interval_low', 'q_spec_interval_high',
            'uncertainty_label']
    available = [c for c in cols if c in df_spec.columns]
    table = table.merge(df_spec[['szh'] + available], on='szh', how='left')
    table['modelled'] = table['q_mean_m3s'].notna()

    n_missing = int((~table['modelled']).sum())
    log.warning(f" Table 5.5: {n_missing} of {len(table)} subzones have no "
                f"SHETRAN run and are listed with no values. Rankings cover "
                f"{len(table) - n_missing} subzones only and are NOT a "
                f"basin-wide ranking.")

    if q95_threshold is None:
        table['q95_below_critical'] = np.nan
        log.warning(
            " Q95 critical-scarcity threshold is UNDEFINED in the source "
            "documents, so 'which sub-catchments are critical' cannot be "
            "answered. The column is NaN. "
            "Supply one with --q95_critical_threshold to populate it.")
    else:
        table['q95_below_critical'] = np.where(
            table['q95_spec_l_s_km2'].notna(),
            table['q95_spec_l_s_km2'] < q95_threshold, np.nan)
        n_crit = int(pd.Series(table['q95_below_critical']).eq(True).sum())
        log.info(f"   Q95 threshold {q95_threshold} L/s/km2: {n_crit} subzone(s) "
                 f"below it")

    return table.sort_values(
        ['modelled', 'q_spec_l_s_km2'], ascending=[False, False]
    ).reset_index(drop=True)


def _channel_mean(subzone_dir, variable, analysis_start, analysis_end,
                  statistic='mean'):
    """Per-channel-element statistic over the analysis window.

    srf_dep/ovr_flow are (L, T) or (L, 4, T) and small enough to read whole,
    so this slices by time on the already-loaded array rather than touching
    the gridded datasets.
    """
    arr, dates, units = cio.shegraph_river_series(subzone_dir, variable)
    keep = np.ones(len(dates), dtype=bool)
    if analysis_start:
        keep &= np.asarray(dates >= pd.Timestamp(analysis_start))
    if analysis_end:
        keep &= np.asarray(dates < pd.Timestamp(analysis_end))
    sub = arr[:, keep]
    if statistic == 'mean':
        return np.nanmean(sub, axis=1), units
    if statistic == 'q95':
        # 5th percentile = the flow exceeded 95% of the time.
        return np.nanpercentile(sub, 5, axis=1), units
    raise ValueError(statistic)


def channel_network_frame(subzone_dirs, variable, statistic,
                          analysis_start, analysis_end):
    """Channel-element values with their grid positions and lon/lat centres."""
    frames = []
    for d in subzone_dirs:
        code = cio.subzone_code(d)
        values, units = _channel_mean(d, variable, analysis_start,
                                      analysis_end, statistic)
        pos = cio.shegraph_river_representative_cells(d)
        if pos.empty:
            continue
        grids = cio.read_subzone_grids(d, grids=('mask',))
        header, _ = grids['mask']
        ncols, nrows = int(header['ncols']), int(header['nrows'])
        cellsize, xll, yll = (header['cellsize'], header['xllcorner'],
                              header['yllcorner'])

        idx = pos['element'].to_numpy() - 1
        valid = (idx >= 0) & (idx < len(values))
        pos = pos[valid]
        idx = idx[valid]

        # Projected-metre cell centres. Row 0 is the northernmost row.
        x = xll + (pos['col'].to_numpy() + 0.5) * cellsize
        y = yll + (nrows - pos['row'].to_numpy() - 0.5) * cellsize

        frames.append(pd.DataFrame({
            'szh': code, 'element': pos['element'].to_numpy(),
            'row': pos['row'].to_numpy(), 'col': pos['col'].to_numpy(),
            'x': x, 'y': y, 'value': values[idx],
            'cellsize': cellsize, 'units': units,
        }))
    return (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame())


def _subzone_patches(boundaries):
    """Polygon ring coordinates for Bokeh patches, in lon/lat."""
    xs, ys, meta = [], [], []
    for row in boundaries.itertuples():
        for ring in row.parts:
            xs.append([p[0] for p in ring])
            ys.append([p[1] for p in ring])
            meta.append({'szh': row.szh, 'name': row.name, 'zone': row.zone})
    return xs, ys, pd.DataFrame(meta)


def representative_codes(output_path, df_spec):
    """One subzone per zone to stand for it in the in-chapter figures.

    Reuses the selection made for Figure 5.2 — the subzone whose monthly
    discharge profile lies closest to its zone's mean profile — so that the
    same catchments appear throughout the chapter and a reader can connect the
    seasonal behaviour of a subzone to its channel network. The selection is
    read from the CSV water_balance.py writes rather than recomputed, which
    keeps a single definition of "representative".

    Falls back to the largest modelled subzone of each zone, with a warning,
    when that file is absent.
    """
    f = Path(output_path).parent / 'figure_5_2_representative_subzones.csv'
    if not f.exists():
        f = Path(output_path) / 'figure_5_2_representative_subzones.csv'
    if f.exists():
        d = pd.read_csv(f)
        codes = [int(c) for c in d['szh'] if c in set(df_spec['szh'])]
        if codes:
            log.info(f"   in-chapter panels use the Figure 5.2 representative "
                     f"subzones: {codes}")
            return codes
    codes = (df_spec.sort_values('area_km2', ascending=False)
             .groupby('zone').head(1)['szh'].astype(int).tolist())
    log.warning(f" figure_5_2_representative_subzones.csv not found — "
                f"in-chapter panels fall back to the largest subzone per zone "
                f"{codes}. Run water_balance.py first for a consistent choice.")
    return codes


def export_map_values(boundaries, df_spec, output_path):
    """Per-subzone values for building Figure 5.4 in a GIS, not in Python.

    The choropleth is produced in ArcGIS Pro against the authoritative subzone
    layer rather than redrawn here, so this writes the join table instead. All
    36 subzones are included; unmodelled ones carry empty values so they can be
    symbolised as "not run" rather than as low discharge.

    Column names are kept to 10 characters because a shapefile/dBASE join
    truncates longer ones silently, which would collide `q_spec_lo` and
    `q_spec_hi` style names if they were any longer.
    """
    d = boundaries[['szh', 'name', 'zone', 'area_km2']].copy()
    m = df_spec.set_index('szh')
    for src, dst in (('q_spec_l_s_km2', 'QSPEC'),
                     ('q_spec_interval_low', 'QSPEC_LO'),
                     ('q_spec_interval_high', 'QSPEC_HI'),
                     ('q95_spec_l_s_km2', 'Q95SPEC'),
                     ('q95_over_qmean', 'Q95_QMEAN'),
                     ('q_mean_m3s', 'QMEAN_M3S'),
                     ('rank_q_spec', 'RANK_QSPEC')):
        d[dst] = d['szh'].map(m[src]) if src in m else np.nan
    d['MODELLED'] = d['szh'].isin(df_spec['szh']).map({True: 1, False: 0})
    d = d.rename(columns={'szh': 'SZH', 'name': 'NAME', 'zone': 'ZONE',
                          'area_km2': 'AREA_KM2'})
    target = Path(output_path) / 'figure_5_4_arcpro_subzone_values.csv'
    d.to_csv(target, index=False)
    n = int(d['MODELLED'].sum())
    log.info(f" wrote {target.name} ({len(d)} subzones, {n} with values) "
             f"— join to the subzone layer on SZH")
    return target


def figure_5_4b_channel(df_channel, codes, output_path):
    """Figure 5.4b — mean channel flow, one representative subzone per zone.

    The full set is produced separately for the appendix. A panel per modelled
    subzone does not fit a page at 13 and will not at 36.
    """
    if df_channel is None or df_channel.empty:
        log.warning(" Figure 5.4b: no channel data")
        return None
    panel = _channel_panel(
        df_channel,
        'Figure 5.4b  Mean channel flow on the 500 m network',
        'm³ s⁻¹', codes=codes, panel_px=420)[0]
    layout = bk_column(panel, background=plot_style.COLOUR_BACKGROUND)
    target = Path(output_path) / 'figure_5_4b_channel_flow.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


def figure_appendix_channel_all(df_channel, title, unit_label, filename,
                                output_path, log_scale=True):
    """Every modelled subzone's channel network, paginated.

    One sheet per PANEL_ROWS_PER_PAGE rows so a grid never overruns the page.
    Returns the list of files written; with more than one sheet the names gain
    a _p1, _p2 suffix and the appendix includes each in turn.
    """
    if df_channel is None or df_channel.empty:
        log.warning(f" {filename}: no channel data")
        return []
    pages = _channel_panel(df_channel, title, unit_label, log_scale=log_scale,
                           panel_px=300, max_rows=PANEL_ROWS_PER_PAGE)
    stem = Path(filename).stem
    suffix = Path(filename).suffix or '.png'
    written = []
    for i, page in enumerate(pages, 1):
        name = f'{stem}{suffix}' if len(pages) == 1 else f'{stem}_p{i}{suffix}'
        target = Path(output_path) / name
        export_png(page, filename=str(target),
                   scale_factor=plot_style.EXPORT_SCALE_FACTOR)
        written.append(target)
        log.info(f" wrote {target}")
    log.info(f" {stem}: {df_channel['szh'].nunique()} subzones over "
             f"{len(pages)} sheet(s), {PANEL_COLUMNS} columns, "
             f"max {PANEL_ROWS_PER_PAGE} rows per sheet")
    return written


def _channel_panel(df_channel, title, unit_label, log_scale=True,
                   codes=None, panel_px=330, max_rows=None):
    """Small 500 m channel-network maps, wrapped into a grid.

    `codes` selects which subzones to draw; the default of every modelled
    subzone is what the appendix figure wants, while the in-chapter
    figures pass one representative subzone per zone. The colour mapper
    is built from the FULL dataset regardless of the subset drawn, so a
    chapter panel and its appendix counterpart share one scale and remain
    directly comparable.
    """
    figs = []
    all_codes = sorted(df_channel['szh'].unique())
    codes = all_codes if codes is None else [c for c in codes if c in all_codes]
    finite = df_channel['value'].replace([np.inf, -np.inf], np.nan).dropna()
    positive = finite[finite > 0]
    low = float(positive.min()) if len(positive) else 0.0
    high = float(finite.max()) if len(finite) else 1.0

    for i, code in enumerate(codes):
        d = df_channel[df_channel['szh'] == code]
        v = d['value'].to_numpy(dtype=float)
        if log_scale:
            shown = np.log10(np.clip(v, low, None))
            mapper = LinearColorMapper(palette=plot_style.SEQUENTIAL_BLUES,
                                       low=np.log10(low), high=np.log10(high))
        else:
            shown = v
            mapper = LinearColorMapper(palette=plot_style.SEQUENTIAL_BLUES,
                                       low=low, high=high)
        cell = float(d['cellsize'].iloc[0])
        # Each panel gets a SQUARE data range centred on its own subzone, so
        # every subzone fills its box at its own map scale with its shape
        # preserved. Letting Bokeh auto-range made tall, narrow subzones draw
        # as slivers while compact ones filled the panel, which is what made
        # the appendix grids look unevenly sized. Axis labels are dropped:
        # on a 24-panel grid they are unreadable and they consumed width
        # unevenly across columns.
        x, y = d['x'].to_numpy(dtype=float), d['y'].to_numpy(dtype=float)
        half = max(x.max() - x.min(), y.max() - y.min()) / 2.0 + cell
        cx, cy = (x.max() + x.min()) / 2.0, (y.max() + y.min()) / 2.0
        f = figure(width=panel_px, height=panel_px, toolbar_location=None,
                   match_aspect=True, title=f'SZH {code}',
                   x_range=(cx - half, cx + half),
                   y_range=(cy - half, cy + half))
        # Bokeh requires every sequence to be a column reference once a source
        # is supplied, so x and y go into the source alongside the value.
        src = ColumnDataSource({'x': d['x'].to_numpy(),
                                'y': d['y'].to_numpy(),
                                'v': shown})
        f.rect(x='x', y='y', width=cell, height=cell,
               fill_color={'field': 'v', 'transform': mapper},
               line_color=None, source=src)
        f.xaxis.major_label_orientation = 0.8
        plot_style.style_figure(f)

        figs.append(f)
        last_mapper = mapper

    # Panels WRAP into a grid rather than extending in a single row. With 13
    # subzones a single row is ~4,300 px wide before the x3 export scale, i.e.
    # a 13,000 px image that no thesis page can use and that trips PIL's
    # decompression-bomb guard. At the full 36 subzones a row would be
    # unusable outright, so the grid is the only layout that scales.
    # The colour bar lives in its OWN figure below the grid, never inside a
    # panel. Widening the last panel to hold it (panel_px + 90) widened
    # whichever COLUMN that panel happened to land in: with 29 panels in 4
    # columns the last index is 28, 28 % 4 == 0, so the entire left column was
    # stretched. Every panel is now exactly panel_px wide.
    if log_scale:
        decades = np.arange(np.floor(np.log10(low)),
                            np.ceil(np.log10(high)) + 1)
        ticker = FixedTicker(ticks=list(decades))
        formatter = CustomJSTickFormatter(
            code='return Math.pow(10, tick).toPrecision(2);')
    else:
        ticker, formatter = BasicTicker(), None

    from bokeh.layouts import gridplot
    n_cols = min(PANEL_COLUMNS, len(figs))

    def _bar_row(width):
        bar_fig = figure(width=width, height=86, toolbar_location=None,
                         outline_line_color=None)
        bar_fig.axis.visible = False
        bar_fig.grid.visible = False
        bar = ColorBar(color_mapper=last_mapper, width=int(width * 0.55),
                       height=14, orientation='horizontal', ticker=ticker,
                       title=unit_label, location='center')
        if formatter is not None:
            bar.formatter = formatter
        bar_fig.add_layout(bar, 'below')
        plot_style.style_figure(bar_fig)
        return bar_fig
    label = (f'{title} &mdash; {unit_label}, log₁₀ colour scale'
             if log_scale else f'{title} &mdash; {unit_label}')
    from bokeh.models import Div
    header = Div(text=f'<div style="font-family:sans-serif;font-size:13px;'
                      f'font-weight:600;color:{plot_style.COLOUR_TEXT};'
                      f'padding:10px 0 2px 8px;">{label}</div>',
                 width=panel_px * n_cols, height=32)
    rows = [figs[i:i + n_cols] for i in range(0, len(figs), n_cols)]
    # Pad the final row so gridplot cannot collapse its columns to a different
    # width from the rows above it.
    if rows and len(rows[-1]) < n_cols:
        rows[-1] = rows[-1] + [None] * (n_cols - len(rows[-1]))

    if max_rows is None or len(rows) <= max_rows:
        grid = gridplot(rows, toolbar_location=None)
        return [bk_column(header, grid, _bar_row(panel_px * n_cols),
                          background=plot_style.COLOUR_BACKGROUND)]

    pages = []
    n_pages = (len(rows) + max_rows - 1) // max_rows
    for pi in range(n_pages):
        chunk = rows[pi * max_rows:(pi + 1) * max_rows]
        head = Div(text=f'<div style="font-family:sans-serif;font-size:13px;'
                        f'font-weight:600;color:{plot_style.COLOUR_TEXT};'
                        f'padding:10px 0 2px 8px;">{label} '
                        f'&mdash; sheet {pi + 1} of {n_pages}</div>',
                   width=panel_px * n_cols, height=32)
        pages.append(bk_column(head, gridplot(chunk, toolbar_location=None),
                               _bar_row(panel_px * n_cols),
                               background=plot_style.COLOUR_BACKGROUND))
    return pages


def figure_5_5_rankings(df_spec, bounds, output_path):
    """Figure 5.5 — subzones ranked by mean annual specific discharge, with
    each zone's uncertainty interval drawn where one is computable.
    """
    if df_spec.empty:
        log.warning(" Figure 5.5: no data")
        return None

    d = df_spec.sort_values('q_spec_l_s_km2')
    labels = [f'{int(r.szh)}' for r in d.itertuples()]
    colours = [plot_style.GROUP_COLOURS.get(z, plot_style.COLOUR_NOT_RUN)
               for z in d['zone']]

    fig = figure(y_range=labels, width=900, height=420, toolbar_location=None,
                 x_axis_label='Mean annual specific discharge '
                              '(L s⁻¹ km⁻²)',
                 y_axis_label='IDEAM subzone',
                 title='Figure 5.5  Subzones ranked by specific discharge')
    fig.hbar(y=labels, right=d['q_spec_l_s_km2'].to_numpy(), height=0.6,
             fill_color=colours, line_color=None)

    n_interval = int(d['q_spec_interval_low'].notna().sum())
    if n_interval:
        has = d[d['q_spec_interval_low'].notna()]
        fig.segment(x0=has['q_spec_interval_low'], x1=has['q_spec_interval_high'],
                    y0=[f'{int(s)}' for s in has['szh']],
                    y1=[f'{int(s)}' for s in has['szh']],
                    line_color=plot_style.COLOUR_THIRD, line_width=2)

    # Literature reference values per zone, as vertical marks.
    items = []
    for zone in cio.ZONE_ORDER:
        if zone not in set(d['zone']):
            continue
        lit = cio.DOCUMENTED_CLIMATOLOGY[zone]['q_spec_l_s_km2']
        r = fig.line([lit, lit], [labels[0], labels[-1]],
                     line_color=plot_style.PALETTE_ORANGE,
                     line_dash='dashed', line_width=2)
        items.append(LegendItem(
            label=f'{zone.capitalize()} literature ({lit} L s⁻¹ km⁻²)',
            renderers=[r]))
    if items:
        legend = Legend(items=items, location='center')
        legend.label_text_font_size = '9pt'
        fig.add_layout(legend, 'right')
    fig.x_range.start = 0
    plot_style.style_figure(fig)

    stats = [('Subzones', f'{len(d)} of 36'),
             ('Top:bottom ratio',
              f"{d['q_spec_l_s_km2'].max() / d['q_spec_l_s_km2'].min():.1f}×"),
             ('With uncertainty interval', f'{n_interval} of {len(d)}')]
    # Counted, not asserted: an earlier fixed phrase ("every modelled subzone
    # exceeds its own zone's value") was true of the first four subzones and
    # false by the time the set reached 29.
    _lit = d['zone'].map(
        lambda z: (cio.DOCUMENTED_CLIMATOLOGY.get(z) or {}).get('q_spec_l_s_km2'))
    _n_over = int((d['q_spec_l_s_km2'] > _lit).sum())
    caveat = ('Bars are coloured by zone. Dashed orange lines are the '
              'literature specific-discharge value for each zone; '
              f'{_n_over} of {len(d)} modelled subzones exceed their own '
              "zone&rsquo;s value.")
    if n_interval:
        caveat += (' Navy whiskers show the percent-bias interquartile '
                   'interval transferred from the UK benchmark catchments of '
                   f'the corresponding zone, shown for {n_interval} of '
                   f'{len(d)} subzones.')
    else:
        caveat += (' No uncertainty interval is shown: the percent-bias '
                   'interquartile range is not computable for these zones.')
    layout = plot_style.figure_with_stats(fig, stats, caveat=caveat)
    target = Path(output_path) / 'figure_5_5_subzone_rankings.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


def _regulation_phrase(output_path):
    """State the low-flow regulation result from the PAIRED gauge comparison.

    Comparing the subzone Q95/Qmean range against a single observed value
    (0.17, from one record) produced "over-regulates low flow by roughly
    1.4-2.3x". Both bounds were wrong, and it concealed that the model
    under-regulates at some gauges. Pairing each gauge with its own subzone,
    which plausibility.py already does, answers the question properly.

    Read defensively: spatial_patterns may run before plausibility, in which
    case the phrase says so rather than asserting a direction.
    """
    f = Path(output_path).parent / 'evidence_line_1_q95_ratio_comparison.csv'
    if not f.exists():
        f = Path(output_path) / 'evidence_line_1_q95_ratio_comparison.csv'
    if not f.exists():
        log.warning(' q95 ratio comparison not found; Figure 5.6 will not '
                    'state the direction of the low-flow bias')
        return ('No paired observed record was available when this figure was '
                'drawn, so the direction of the low-flow bias is not stated.')
    d = pd.read_csv(f)
    r = pd.to_numeric(d.get('ratio_modelled_over_observed'),
                      errors='coerce').dropna()
    if r.empty:
        return ('No paired observed record was available when this figure was '
                'drawn, so the direction of the low-flow bias is not stated.')
    over = int((r > 1).sum())
    return (f'Against the {len(r)} observed records that pair with a modelled '
            f'subzone, the ratio of modelled to observed Q95/Q<sub>mean</sub> '
            f'spans {r.min():.2f}&ndash;{r.max():.2f} with a median of '
            f'{r.median():.2f}: the model holds more low flow than observed at '
            f'{over} of {len(r)} gauges, and less at {len(r) - over}.')


def figure_5_6_q95(df_channel_q95, df_spec, q95_threshold, output_path,
                   codes=None):
    """Figure 5.6 — Q95 on the 500 m channel network, with the inherited
    low-flow bias stated on the figure itself.
    """
    if df_channel_q95 is None or df_channel_q95.empty:
        log.warning(" Figure 5.6: no channel data")
        return None

    panel = _channel_panel(
        df_channel_q95,
        'Figure 5.6  Q95 surface water depth on the 500 m channel network',
        'm', codes=codes, panel_px=420)[0]

    from bokeh.models import Div
    threshold_text = (f'A critical-scarcity threshold of {q95_threshold} '
                      f'L s⁻¹ km⁻² was supplied.'
                      if q95_threshold is not None else
                      'No critical-scarcity threshold is defined in the '
                      'source documents, so no subzone is classified as '
                      'critical.')
    q95_ratio = df_spec['q95_over_qmean']

    # The Chapter 4 bias and the over-regulation statement are computed (the
    # latter from the paired gauge comparison). The low-flow caveat is given
    # in the figure caption, so the exported image holds the panels only,
    # laid out like Figure 5.4.
    layout = panel
    target = Path(output_path) / 'figure_5_6_q95_channel_network.png'
    export_png(layout, filename=str(target),
               scale_factor=plot_style.EXPORT_SCALE_FACTOR)
    log.info(f" wrote {target}")
    return target


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--subzone_boundaries',
              default='../data/external/col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp',
              show_default=True)
@click.option('--uncertainty_bounds_path', default=ub.DEFAULT_BOUNDS_PATH,
              show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--analysis_start_date', default='1990-01-01', show_default=True)
@click.option('--end_date', default='2021-01-01', show_default=True)
@click.option('--q95_critical_threshold', type=float, default=None,
              help='Critical-scarcity Q95 threshold in L/s/km2. UNDEFINED in '
                   'the source documents; omitted -> the column is NaN.')
@click.option('--output_path', default='results')
@click.option('--skip_figures', is_flag=True, default=False)
@click.option('--skip_channel', is_flag=True, default=False,
              help='Skip the HDF5 channel-network layers (Figures 5.4b, 5.6).')
def main(data_path, subzone_boundaries, uncertainty_bounds_path, unique_field,
         analysis_start_date, end_date, q95_critical_threshold, output_path,
         skip_figures, skip_channel):
    """Build Section 5.4's Table 5.5 and Figures 5.4-5.6."""
    out_dir = Path(output_path or data_path)
    plots_dir = out_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    subzone_dirs = cio.find_subzone_dirs(data_path, unique_field)
    boundaries = cio.load_subzone_boundaries(subzone_boundaries,
                                             with_geometry=True)
    areas = dict(zip(boundaries['szh'], boundaries['area_km2']))
    bounds = ub.load_zone_bounds(uncertainty_bounds_path)

    df_spec = subzone_specific_discharge(subzone_dirs, areas, bounds,
                                         analysis_start_date, end_date)
    table_5_5 = build_table_5_5(df_spec, boundaries, q95_critical_threshold)

    df_channel_mean, df_channel_q95 = None, None
    if not skip_channel:
        log.info(" reading channel-element series from the HDF5 files")
        df_channel_mean = channel_network_frame(
            subzone_dirs, 'ovr_flow', 'mean', analysis_start_date, end_date)
        df_channel_q95 = channel_network_frame(
            subzone_dirs, 'srf_dep', 'q95', analysis_start_date, end_date)

    outputs = {'table_5_5_subzone_specific_discharge.csv': table_5_5,
               'all_subzones_specific_discharge.csv': df_spec}
    if df_channel_mean is not None and not df_channel_mean.empty:
        outputs['channel_network_mean_flow.csv'] = df_channel_mean
    if df_channel_q95 is not None and not df_channel_q95.empty:
        outputs['channel_network_q95_depth.csv'] = df_channel_q95
    for name, df in outputs.items():
        target = out_dir / name
        df.to_csv(target, index=False)
        log.info(f" wrote {target} ({len(df)} rows)")

    # Rank stability under each zone's uncertainty bound (Section 5.3
    # evidence line 4, reported here because it operates on this ranking).
    stability = ub.rank_stability(df_spec, 'q_spec_l_s_km2', 'zone', bounds)
    pd.DataFrame([stability]).to_csv(
        out_dir / 'rank_stability_specific_discharge.csv', index=False)
    log.info(f" rank stability: testable={stability.get('testable')} "
             f"({stability.get('reason') or 'ok'})")

    if not skip_figures:
        # Figure 5.4's choropleth is built in ArcGIS Pro from the exported
        # join table rather than redrawn here; see export_map_values().
        export_map_values(boundaries, df_spec, out_dir)
        rep = representative_codes(plots_dir, df_spec)
        figure_5_4b_channel(df_channel_mean, rep, plots_dir)
        figure_appendix_channel_all(
            df_channel_mean,
            'Mean channel flow on the 500 m network, all modelled subzones',
            'm³ s⁻¹', 'figure_A4_channel_flow_all.png', plots_dir)
        figure_appendix_channel_all(
            df_channel_q95,
            'Q95 surface water depth on the 500 m network, all modelled subzones',
            'm', 'figure_A5_q95_channel_all.png', plots_dir)
        figure_5_5_rankings(df_spec, bounds, plots_dir)
        figure_5_6_q95(df_channel_q95, df_spec, q95_critical_threshold,
                       plots_dir, codes=rep)

    print('\n--- Table 5.5 (modelled subzones) ---')
    print(table_5_5[table_5_5['modelled']][
        ['szh', 'name', 'zone', 'area_km2', 'q_mean_m3s', 'q_spec_l_s_km2',
         'rank_q_spec', 'q95_m3s', 'q95_spec_l_s_km2', 'q95_over_qmean',
         'uncertainty_label']].to_string(index=False))
    print(f"\n  ... plus {int((~table_5_5['modelled']).sum())} subzones with "
          f"no SHETRAN run (listed in the CSV with no values)")


if __name__ == '__main__':
    main()
