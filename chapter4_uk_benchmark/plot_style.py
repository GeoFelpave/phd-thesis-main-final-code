# -*- coding: utf-8 -*-
"""==============================================================================
Title          :plot_style.py
Description    :Colours and Bokeh styling shared by all Chapter 4 figures.
               Statistics are shown as a row of labels below each figure
               (figure_with_stats()) so they do not cover the data.
Author         :Luis FP Velasquez
=============================================================================="""
from bokeh.models import Legend, LegendItem, DatetimeTickFormatter, Div
from bokeh.layouts import column
from bokeh.io import export_svgs

# =============================================================================
# Colour palette: five-swatch blue scientific palette plus an orange accent
# (#F39C12) for observed data. Orange/blue is a near-complementary, generally
# colourblind-safe pairing. In WCAG luminance terms the orange is not
# high-contrast against the medium-blue simulated line (1.37:1) or the white
# background (2.19:1), so the distinction relies mainly on hue.
# =============================================================================
PALETTE_ORANGE      = '#F39C12'  # orange (observed)
PALETTE_BLUE_MEDIUM = '#4B9CD3'  # medium blue
PALETTE_BLUE_DARK   = '#2E5A8A'  # dark blue — currently unused as a line colour, kept in the palette
PALETTE_BLUE_LIGHT  = '#A8D3E0'  # light blue
PALETTE_OFFWHITE    = '#F7F9FB'  # near-white
PALETTE_NAVY        = '#2C3E50'  # dark navy / charcoal

COLOUR_OBSERVED   = PALETTE_ORANGE       # observed
COLOUR_SIMULATED  = PALETTE_BLUE_MEDIUM  # simulated
COLOUR_FILL       = PALETTE_BLUE_LIGHT   # stats badge background / fills / accents
COLOUR_BACKGROUND = '#FFFFFF'            # plot background
COLOUR_THIRD      = PALETTE_NAVY         # reference/1:1 lines, uncertainty band
COLOUR_TEXT       = PALETTE_NAVY         # stats badge text

LABEL_OBSERVED  = 'Observed (NRFA)'
LABEL_SIMULATED = 'Simulated (SHETRAN)'

# Upper/Middle/Lower Cauca-analogue group colours, reused by
# every figure that groups catchments by analogue_group (Figure 4.1's
# spider plot, Figure 4.2's box plots) so the grouping reads consistently
# across the chapter. Darkest = Upper (steepest/highest-rainfall analogue),
# lightest = Lower, matching the notebook's own version of Figure 4.1.
GROUP_COLOURS = {
    'upper':  PALETTE_NAVY,
    'middle': PALETTE_BLUE_MEDIUM,
    'lower':  PALETTE_BLUE_LIGHT,
}

# Bokeh export_png scale_factor — supersamples the PNG for print/thesis-
# quality resolution while keeping the same logical figure dimensions.
# 1 = screen resolution; 3 renders at 3x pixel density.
EXPORT_SCALE_FACTOR = 3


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


def stats_badge_row(stats, width):
    """Single-line row of rounded stat badges (e.g. 'NSE 0.720' on one
    line) as a Bokeh Div, meant to sit under a figure via
    figure_with_stats(). Light-blue pill, dark navy text.

    Args:
        stats: ordered list of (label, value_string) tuples, e.g.
            [('NSE', '0.720'), ('PBIAS', '-4.66%')].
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


def figure_with_stats(fig, stats):
    """Combine a figure with a stats badge row underneath into one
    exportable layout (pass the *layout*, not fig, to export_png()).

    Keeps the statistics off the plot area so they do not cover
    hydrograph peaks. `stats` is the same (label, value) list
    stats_badge_row() takes.
    """
    return column(fig, stats_badge_row(stats, fig.width),
                  background=COLOUR_BACKGROUND)


def export_figure_svg(fig, filename):
    """Vector (SVG) export for a plain figure (no HTML/CSS stats badge —
    Bokeh's SVG backend does not rasterise Div-based badges, so this is
    only for figures built without figure_with_stats(), e.g. the Appendix B
    composite panels). Sets
    output_backend='svg' on the figure in place, then exports at normal
    (non-supersampled) scale — vector output doesn't need EXPORT_SCALE_FACTOR.
    """
    fig.output_backend = 'svg'
    export_svgs(fig, filename=str(filename))
    return filename
