"""Shared figure style constants: font sizes, line widths, marker sizes, error-bar caps,
colour palettes and the Out/Home direction glyphs.
"""

# --- Font sizes -----------------------------------------------------------------------
LABEL_SIZE = 10   # panel letters (A, B, C...)
FONT_SIZE = 8     # axis labels, titles, in-panel text
TICK_SIZE = 6     # tick labels, legends, colorbar ticks, significance text

# --- Panel headings -------------------------------------------------------------------
# ``ax.set_title``.
TITLE_PAD = 2.0

# Axes fraction at which the two-line value/CI annotation band is top-anchored
PARAM_ANNOTATION_Y = 1.12

# Extra points a maze-schematic heading needs on top of TITLE_PAD.
PORT_MARKER_CLEARANCE = 4.0

# --- Line widths: 4-tier emphasis hierarchy -------------------------------------------
LW_HAIRLINE = 0.5    # reference/chance lines, box + whisker, error bars, faint per-animal traces
LW_DATA = 1.0        # standard data / group-mean line
LW_EMPHASIS = 1.5    # fitted curves, shortest paths, highlighted graph edges

# Opaque outline drawn around every bootstrap CI band (plot_fitted_curve_and_confidence).
BAND_EDGE_LW = 0.3
# Sentinel distinguishing an explicit ``band_edge_lw=None``
BAND_EDGE_UNSET = object()

LW_TRAJECTORY = 3.0  # trajectory LineCollection ribbons

# --- Opacity -------------------------------------------------------------------------
ALPHA_FAINT = 0.45
# Fill opacity for every spread band (median IQR band, bootstrap CI band). The mean SE
ALPHA_SHADE = 0.2

# --- Marker sizes, pt^2 AREA: for ``ax.scatter(s=...)`` -------------------------------
MS_AREA_SMALL = 7      # dense per-animal dots (many points per axis)
MS_AREA_DEFAULT = 9    # standard per-animal scatter on traverse/day curves
MS_AREA_LARGE = 16     # standalone or single-per-group scatter points
MS_AREA_RASTER = 8
MS_AREA_EMPHASIS = 25

# Backwards-compatible alias for the pre-tier constant (same value, 10).
MARKER_SIZE = MS_AREA_LARGE

# --- Marker edges ---------------------------------------------------------------------
MS_EDGE_WHITE = 0.4  # halo on filled markers
MS_EDGE_OPEN = 0.7   # stroke on hollow markers, which have nothing else to draw them

# The Out/Home direction glyphs: Out is the up-triangle, Home the down-triangle. Keyed by
# the same "outbound"/"homebound" spelling ``plot_direction_mean`` already takes.
OH_MARKERS = {"outbound": "^", "homebound": "v"}

# --- Grouped box + scatter geometry, in x (category) units ----------------------------
BOX_SCATTER_BOX_WIDTH = 0.14   # box is a slim range-and-median mark, not the dominant shape
BOX_SCATTER_BOX_DX = -0.16     # box sits left of the category centre
BOX_SCATTER_JITTER = 0.12      # half-width of the scatter cloud
BOX_SCATTER_SCATTER_DX = 0.14  # cloud sits right of the category centre

# --- Marker sizes, pt DIAMETER: for Line2D / ``ax.errorbar(markersize=...)`` -----------
MS_PT_SMALL = 2
MS_PT_DEFAULT = 3
MS_PT_LARGE = 5

# --- Error-bar caps -------------------------------------------------------------------
CAPSIZE = 2       # house value for a visible cap
CAPSIZE_NONE = 0  # caps intentionally suppressed (bare error bars drawn behind a curve)

# --- Draw order -----------------------------------------------------------------------
Z_BACKGROUND = -5   # zone axvspans behind everything
Z_SHADE = 0         # error bands, box plots, fills
Z_RAW_TRACE = 1     # faint per-animal traces under the group mean
Z_REFERENCE = 2     # chance / reference lines: above the shade, below the data
Z_DATA = 5          # group-mean and data lines
Z_MARKER = 10       # scatter markers, end-point symbols
Z_ANNOTATION = 15   # significance symbols and text
Z_TOP = 20          # arrows and callouts that must never be occluded


# --- Colours: mask / cohort / condition palettes --------------------------------------
mask_colors = {'O': 'tab:gray', 'A': 'tab:blue', 'B': 'tab:red', 'C': 'tab:green', 'D': 'tab:purple',
               'E': 'tab:pink', 'F':'tab:olive'}
FAILED_COLOR = "#5a5a5a"  # outline of "failed" (never traversed) mice/masks, next to mask_colors fills

# --- Cohort palette (Okabe-Ito, colour-blind safe) ------------------------------------
ACORTICAL_COLOR = "#E69F00"
MERGED_CONTROL_COLOR = "#0072B2"
SIBLING_COLOR = "#004C6D"
WILDTYPE_COLOR = "#56B4E9"

genotype_colors = {"Acortical": ACORTICAL_COLOR,
                   "Sibling": SIBLING_COLOR,
                   "Wildtype": WILDTYPE_COLOR,
                   "Control": MERGED_CONTROL_COLOR}         # the POOLED group

POOLED_SOURCE_STYLES = {
    "Sibling": dict(color=SIBLING_COLOR, marker="o", open_marker=False),
    "Wildtype": dict(color=WILDTYPE_COLOR, marker="o", open_marker=True),
}

ob_condition_color_dict={"Ablated":"tab:red", "Recovered":"tab:red", "Sham":"tab:blue", "Rest":"tab:orange"}

bout_type_color_dict = {"H-H": "tab:brown", "O-O": "tab:pink", "H-O": "tab:olive", "O-H": "tab:cyan"}
