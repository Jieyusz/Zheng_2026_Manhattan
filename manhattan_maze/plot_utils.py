"""Generic plotting primitives + facade re-export of the plot_* modules.

Drawing functions were split into plot_style/plot_schematics/plot_curves/plot_behavior/
plot_stats and are re-exported below so `plot_utils.X` keeps working.

`plot_utils.X` is the intended import surface — keep calling through it rather
than importing the submodules directly. The generic primitives
`plot_jittered_scatter` / `plot_box` / `format_value_str` live in this module and
the shared constants are re-exported from `plot_constants`; the drawing functions
live in these submodules:

    plot_style       Matplotlib style, drawing primitives, axis/legend/
                     significance/colour formatting.
    plot_curves      Learning-curve, array-data, and fitted-curve plots.
    plot_schematics  Maze / graph / model schematic figures, their
                     annotations, and experiment timelines.
    plot_behavior    Rasters, corridor-discovery, Markov-step, and memory
                     plots.
    plot_stats       Group / memory / gap comparison plots and statistical-
                     result annotations.
"""

import numpy as np

# Font sizes, line-width tiers, marker-size tiers, cap sizes, colour palettes and the
# Out/Home glyphs are defined in plot_constants (import-light, no matplotlib) and
# re-exported here so the documented `plot_utils.X` surface keeps working.
from manhattan_maze.plot_constants import *  # noqa: F401,F403
from manhattan_maze.plot_constants import (  # explicit for the names used in this module
    LW_DATA, LW_HAIRLINE, MS_AREA_SMALL, MS_EDGE_OPEN, MS_EDGE_WHITE, OH_MARKERS,
    Z_MARKER, Z_SHADE,
)


def plot_jittered_scatter(ax, x, ys, color=None, label=None, jitter=0.15,
                          markersize=MS_AREA_SMALL, marker="o", open_marker=False,
                          linewidths=None, **scatter_kwargs):
    """
    Plot a jittered scatter plot with the given x and ys values. jitter the x values for the scatter.
    """
    if color is None:
        color = "black"

    jittered_x = x + np.random.uniform(-jitter, jitter, size=len(ys))
    # Filled markers are stroked in opaque white (MS_EDGE_WHITE) so that touching dots stay
    # countable; hollow markers are stroked in their own colour, which is all that draws
    # them. The white halo is only legitimate at full opacity -- a translucent stroke
    # composites over its own face and makes the rim read as a different shade.
    face_color, edge_color = ("none", color) if open_marker else (color, "white")
    line_width = (MS_EDGE_OPEN if open_marker else MS_EDGE_WHITE) if linewidths is None else linewidths
    scatter = ax.scatter(jittered_x, ys, label=label, zorder=Z_MARKER, s=markersize, alpha=1.0,
                         marker=marker, facecolors=face_color, edgecolors=edge_color,
                         linewidths=line_width, **scatter_kwargs)
    return scatter


def oh_marker_kwargs(direction, color, linewidths=None):
    """Scatter kwargs for one Out/Home direction glyph (filled ^ / white-filled v).

    Parameters
    ----------
    direction : {"outbound", "homebound"}
        Selects the glyph and its fill.
    color : color
        The pair's colour: face and edge for ``"outbound"``, edge only for ``"homebound"``.
    linewidths : float or None
        Stroke width; defaults to the ``LW_HAIRLINE`` tier.

    Returns
    -------
    dict
        ``marker``/``facecolors``/``edgecolors``/``linewidths``, ready to splat into
        ``ax.scatter``. Caller still supplies ``s``, ``alpha``, ``label`` and ``zorder``.
    """
    if direction not in OH_MARKERS:
        raise ValueError(f"direction must be one of {sorted(OH_MARKERS)}, got {direction!r}")
    return dict(marker=OH_MARKERS[direction],
                facecolors=color if direction == "outbound" else "white",
                edgecolors=color,
                linewidths=LW_HAIRLINE if linewidths is None else linewidths)


def plot_box(ax, x, ys, color=None, box_width=0.2,
             linewidth=LW_HAIRLINE, **box_kwargs):
    """
    Plot a box plot with the given x and ys values.
    """
    if color is None:
        color = "black"

    # remove nans
    ys = np.array(ys)
    ys = ys[~np.isnan(ys)]

    box = ax.boxplot(ys, positions=[x], widths=box_width, patch_artist=True,
                     boxprops=dict(facecolor="white", color=color, linewidth=linewidth),
                     medianprops=dict(color=color, linewidth=linewidth),
                     whiskerprops=dict(color=color, linewidth=linewidth),
                     capprops=dict(color=color, linewidth=linewidth),
                     showfliers=False, zorder=Z_SHADE,
                     )
    return box


# --- facade: re-export the split plot modules so existing `plot_utils.X` calls keep working ---
from manhattan_maze.plot_style import *  # noqa: F401,F403  (facade re-export)
from manhattan_maze.plot_curves import *  # noqa: F401,F403  (facade re-export)
from manhattan_maze.plot_schematics import *  # noqa: F401,F403  (facade re-export)
from manhattan_maze.plot_behavior import *  # noqa: F401,F403  (facade re-export)
from manhattan_maze.plot_stats import *  # noqa: F401,F403  (facade re-export)
