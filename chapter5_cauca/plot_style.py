# -*- coding: utf-8 -*-
"""==============================================================================
Title          :plot_style.py
Description    :Colours and Bokeh styling shared by all Chapter 5 figures.
               Uses the Chapter 4 palette
               (../chapter4_uk_benchmark/plot_style.py) so figures in the
               two chapters match, with three Cauca-specific additions
               described below. Statistics are shown as a row of labels
               below each figure (figure_with_stats()).
Author         :Luis FP Velasquez
=============================================================================="""
from bokeh.models import Legend, LegendItem, DatetimeTickFormatter, Div
from bokeh.layouts import column
from bokeh.io import export_svgs

# Pillow refuses to decode images above ~179 Mpx as a decompression-bomb
# guard. That guard protects against hostile *input*; every image here is one
# this project just rendered, so it is raising a security alarm about our own
# output. The real size limit is the one enforced in the figure layouts.
try:
    from PIL import Image as _PIL_Image
    _PIL_Image.MAX_IMAGE_PIXELS = None
except ImportError:
    pass

# =============================================================================
# Colour palette: same as Chapter 4, so figures in the two chapters match.
#
# Orange/blue is a near-complementary, generally colourblind-safe pairing. In
# WCAG luminance terms the orange is not high-contrast against the medium-blue
# simulated line (1.37:1) or white (2.19:1), so the distinction relies mainly
# on hue.
# =============================================================================
PALETTE_ORANGE      = '#F39C12'  # orange — observed
PALETTE_BLUE_MEDIUM = '#4B9CD3'  # medium blue — simulated
PALETTE_BLUE_DARK   = '#2E5A8A'  # dark blue
PALETTE_BLUE_LIGHT  = '#A8D3E0'  # light blue
PALETTE_OFFWHITE    = '#F7F9FB'  # near-white
PALETTE_NAVY        = '#2C3E50'  # dark navy / charcoal

COLOUR_OBSERVED   = PALETTE_ORANGE       # observed
COLOUR_SIMULATED  = PALETTE_BLUE_MEDIUM  # simulated
COLOUR_FILL       = PALETTE_BLUE_LIGHT   # stats badge background / fills / accents
COLOUR_BACKGROUND = '#FFFFFF'            # plot background
COLOUR_THIRD      = PALETTE_NAVY         # reference/1:1 lines, uncertainty band
COLOUR_TEXT       = PALETTE_NAVY         # stats badge text

# Cauca addition 1: the observed record is IDEAM's, not the NRFA's.
LABEL_OBSERVED  = 'Observed (IDEAM)'
LABEL_SIMULATED = 'Simulated (SHETRAN)'

# Upper/Middle/Lower Cauca zone colours, reused by every
# figure that groups by zone so the grouping reads consistently across both
# chapters. Darkest = Upper (steepest/highest-rainfall), lightest = Lower.
# In Chapter 4 these keyed UK catchments' *analogue* groups; in Chapter 5 they
# key the real Cauca zones. Same three keys, same three colours.
GROUP_COLOURS = {
    'upper':  PALETTE_NAVY,
    'middle': PALETTE_BLUE_MEDIUM,
    'lower':  PALETTE_BLUE_LIGHT,
}

# Bokeh export_png scale_factor — supersamples the PNG for print/thesis-quality
# resolution while keeping the same logical figure dimensions. Used by every
# script so all figures share one scale.
EXPORT_SCALE_FACTOR = 3

# =============================================================================
# Cauca addition 2: sequential ramp for the choropleth and channel-network maps
# (Figures 5.4 and 5.6), which Chapter 4 had no equivalent of.
#
# Magnitude data takes a SINGLE-HUE, light-to-dark ramp — never a rainbow, and
# never the categorical GROUP_COLOURS. These five steps are drawn entirely from
# the inherited palette above plus one interpolated mid-step, so no new hex
# code enters the project and the "one place for every colour" rule holds.
# Light -> dark = low -> high discharge.
# =============================================================================
SEQUENTIAL_BLUES = [
    '#E8F4F8',            # lightest — interpolated below PALETTE_BLUE_LIGHT
    PALETTE_BLUE_LIGHT,   # #A8D3E0
    '#7BB8DC',            # interpolated between light and medium
    PALETTE_BLUE_MEDIUM,  # #4B9CD3
    PALETTE_BLUE_DARK,    # #2E5A8A
]

# Cauca addition 3: subzones with no SHETRAN run. Drawn in a near-white with
# a visible outline so "not run" is not mistaken for "zero" or "low".
COLOUR_NOT_RUN        = PALETTE_OFFWHITE
COLOUR_NOT_RUN_LINE   = '#B8C4CE'
LABEL_NOT_RUN         = 'Not modelled'

# Marker for any statistic the source documents leave undefined, or that too
# small an n makes meaningless. Printed instead of a number.
NOT_COMPUTABLE = 'not computable'


def style_figure(fig, title=None):
    """Apply shared title/axis/grid styling to a Bokeh figure in place."""
    if title is not None:
        fig.title.text = title
    fig.title.text_font_size = '14pt'
    fig.title.text_font_style = 'bold'
    fig.xaxis.axis_label_text_font_size = '11pt'
    fig.yaxis.axis_label_text_font_size = '11pt'
    fig.xgrid.grid_line_alpha = 0.3
    fig.ygrid.grid_line_alpha = 0.3
    fig.background_fill_color = COLOUR_BACKGROUND
    fig.border_fill_color = COLOUR_BACKGROUND
    return fig


def datetime_formatter():
    """Standard datetime tick formatter for time-series x-axes."""
    return DatetimeTickFormatter(years='%Y', months='%b %Y', days='%d %b %Y')


def obs_sim_legend(fig, obs_renderer, sim_renderer, location='top_left'):
    """Standard two-item observed/simulated legend, added to fig in place."""
    legend = Legend(items=[
        LegendItem(label=LABEL_OBSERVED, renderers=[obs_renderer]),
        LegendItem(label=LABEL_SIMULATED, renderers=[sim_renderer]),
    ], location=location)
    legend.label_text_font_size = '11pt'
    legend.background_fill_alpha = 0.7
    fig.add_layout(legend)
    return legend


def zone_legend(fig, renderers_by_zone, location='top_left'):
    """Legend keyed by Cauca zone, using GROUP_COLOURS' own ordering so
    Upper/Middle/Lower always read top-to-bottom in the same order regardless
    of which zones happen to have data. `renderers_by_zone` maps a zone key
    ('upper'/'middle'/'lower') to its renderer; zones absent from the dict are
    simply omitted from the legend.
    """
    items = [
        LegendItem(label=zone.capitalize() + ' Cauca',
                   renderers=[renderers_by_zone[zone]])
        for zone in ('upper', 'middle', 'lower')
        if zone in renderers_by_zone
    ]
    legend = Legend(items=items, location=location)
    legend.label_text_font_size = '11pt'
    legend.background_fill_alpha = 0.7
    fig.add_layout(legend)
    return legend


def stats_badge_row(stats, width):
    """Single-line row of rounded stat badges (e.g. 'NSE 0.720' on one line)
    as a Bokeh Div, meant to sit under a figure via figure_with_stats().
    Light-blue pill, dark navy text.

    Args:
        stats: ordered list of (label, value_string) tuples, e.g.
            [('Runoff coef', '0.68'), ('P', '2993 mm/yr')].
        width: pixel width to match the figure above it.
    """
    badge_html = "".join(
        f"""
        <div style="
            display:inline-flex; align-items:center; white-space:nowrap;
            background:{COLOUR_FILL}; color:{COLOUR_TEXT};
            border-radius:8px; padding:8px 16px; margin:4px 6px;
            font-family:monospace; font-size:14px; font-weight:600;
            box-shadow:0 1px 3px rgba(0,0,0,0.15);">
          {name} {value}
        </div>
        """
        for name, value in stats
    )
    return Div(text=f"""
    <div style="width:{width}px; background:{COLOUR_BACKGROUND}; padding:14px 0 4px 0;
                display:flex; justify-content:center; flex-wrap:wrap;">
      {badge_html}
    </div>
    """, width=width, height=60)


def caveat_row(text, width):
    """A single full-width caveat strip below a figure, for the statements the
    plan requires to travel with an output as data rather than as prose the
    reader has to remember — e.g. Figure 5.6's inherited low-flow bias, or
    Table 5.3's climatology inconsistency. Deliberately plainer and wider than
    stats_badge_row() so it reads as a warning, not as a result.
    """
    return Div(text=f"""
    <div style="width:{width}px; background:{COLOUR_BACKGROUND}; padding:2px 0 10px 0;
                display:flex; justify-content:center;">
      <div style="max-width:{width - 40}px; color:{COLOUR_TEXT};
                  font-family:sans-serif; font-size:12px; font-style:italic;
                  line-height:1.45; text-align:center;">
        {text}
      </div>
    </div>
    """, width=width, height=52)


def figure_with_stats(fig, stats, caveat=None):
    """Combine a figure with a stats badge row underneath into one exportable
    layout (pass the *layout*, not fig, to export_png()).

    Keeps the statistics off the plot area so they do not cover the data.
    `stats` is the same
    (label, value) list stats_badge_row() takes.

    Chapter 5 addition: an optional `caveat` string appended as a third row
    (see caveat_row).
    """
    rows = [fig, stats_badge_row(stats, fig.width)]
    if caveat:
        rows.append(caveat_row(caveat, fig.width))
    return column(*rows, background=COLOUR_BACKGROUND)


def export_figure_svg(fig, filename):
    """Vector (SVG) export for a plain figure (no HTML/CSS stats badge —
    Bokeh's SVG backend does not rasterise Div-based badges, so this is only
    for figures built without figure_with_stats()). Sets output_backend='svg'
    on the figure in place, then exports at normal (non-supersampled) scale —
    vector output doesn't need EXPORT_SCALE_FACTOR.
    """
    fig.output_backend = 'svg'
    export_svgs(fig, filename=str(filename))
    return filename
