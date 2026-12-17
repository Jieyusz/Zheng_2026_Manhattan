"""Matplotlib style, drawing primitives, axis/legend/significance/colour formatting.

Split out of plot_utils.py.
"""
import logging

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colorbar import Colorbar
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation
from manhattan_maze.plot_constants import (FONT_SIZE, LABEL_SIZE, LW_DATA, LW_HAIRLINE,
                                            MS_AREA_LARGE, MS_PT_SMALL, TICK_SIZE, TITLE_PAD,
                                            Z_DATA, Z_REFERENCE, Z_SHADE)
from manhattan_maze.plot_constants import bout_type_color_dict
from manhattan_maze.plot_utils import oh_marker_kwargs

__all__ = ['set_style', 'draw_vertical_parallelogram', 'draw_rhombus', 'draw_ellipse', 'draw_arrow', 'add_direction_arrows', 'set_distance_plot_yaxis', 'format_xs_ys', 'plot_illustrative_cbar', 'plot_phase_lines', 'plot_chance_line', 'add_symbol_for_p_value', 'add_signficance_bracket', 'format_yaxis_color', 'add_letter_labels', 'add_panel_title', 'add_floating_panel_title', 'get_legend_objects_as_dict', 'distance_reward_marker', 'session_distance_plot_label', 'create_legend_for_double_axes', 'gap_to_str', 'color_bouts_from_indices', 'get_normalized_color_seq', 'format_value_str']

def set_style():
    """
    Apply the manuscript-wide matplotlib style to the global ``rcParams``.
    """
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    mpl.rcParams['mathtext.fontset'] = 'cm'      # maths untouched; see docstring
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans']
    mpl.rcParams['axes.formatter.use_mathtext'] = False
    mpl.rcParams['axes.unicode_minus'] = True
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42
    mpl.rcParams['axes.grid'] = False
    mpl.rcParams['figure.max_open_warning'] = False
    mpl.rcParams['figure.dpi'] = 300
    # Font sizes
    mpl.rcParams['font.size'] = FONT_SIZE
    mpl.rcParams['xtick.labelsize'] = TICK_SIZE
    mpl.rcParams['ytick.labelsize'] = TICK_SIZE
    mpl.rcParams['axes.labelsize'] = FONT_SIZE
    mpl.rcParams['legend.fontsize'] = TICK_SIZE
    mpl.rcParams['axes.linewidth'] = LW_HAIRLINE
    mpl.rcParams['xtick.major.width'] = LW_HAIRLINE
    mpl.rcParams['ytick.major.width'] = LW_HAIRLINE
    mpl.rcParams['xtick.minor.width'] = LW_HAIRLINE
    mpl.rcParams['ytick.minor.width'] = LW_HAIRLINE
    # The rest of the width-bearing rcParams.
    mpl.rcParams['lines.linewidth'] = LW_DATA
    mpl.rcParams['patch.linewidth'] = LW_HAIRLINE
    mpl.rcParams['lines.markeredgewidth'] = LW_HAIRLINE
    for _boxplot_key in ('boxprops', 'medianprops', 'whiskerprops', 'capprops', 'flierprops'):
        mpl.rcParams[f'boxplot.{_boxplot_key}.linewidth'] = LW_HAIRLINE


def draw_vertical_parallelogram(ax, x,y, l, w, h, color, fill=True, alpha=1, **kwargs):
    """
    draw parallelogram to an axis with two vertical edges parallel to y-axis
    inputs:
        x, y are the coordinates of the bottom left corner
        l is the length of the bottom edge, in x direction
        w is the width of the parallelogram, in y direction, strictly positive
        h is the height of the parallelogram, in y direction, can be negative, so the shape slants in different ways
    """
    xs = [x, x+l, x+l, x]  # bottom left, bottom right, top right, top left
    ys = [y, y+h, y+h+w, y+w] # bottom left, bottom right, top right, top left

    paral = mpatches.Polygon(xy=list(zip(xs, ys)), facecolor=color, fill=fill, alpha=alpha, **kwargs)
    ax.add_patch(paral)


def draw_rhombus(ax, x,y, w, h, color, fill=True, alpha=1,**kwargs):
    '''
    draw rhombus to an axis with two vertical edges parallel to y axis
    inputs:
        x, y are the coordinates of the bottom left corner
        w is the width of the rhombus, in x direction
        h is the height of the rhombus, in y direction
    '''
    xs = [x, x+w/2, x+w, x+w/2] # bottom left, bottom right, top right, top left
    ys = [y, y-h/2, y, y+h/2] # bottom left, bottom right, top right, top left
    rhom = mpatches.Polygon(xy=list(zip(xs, ys)), facecolor=color, fill=fill, alpha=alpha, **kwargs)
    ax.add_patch(rhom)


def draw_ellipse(ax, x, y, w, h, color, alpha=1,**kwargs):
    '''
    draw ellipse to an axis (no slanted axis
    inputs:
        x, y are the coordinates of the center
        w is the width of the ellipse, in x direction
        h is the height of the ellipse, in y direction
    '''
    ellipse = mpatches.Ellipse((x, y), w, h, facecolor=color, alpha=alpha, **kwargs)
    ax.add_patch(ellipse)


def draw_arrow(ax, x, y, dx, dy, w, color, alpha=1, head_width=None, head_length=None, **kwargs):
    '''
    Draw arrow using matplotlib's patches
    inputs:
        x, y are the coordinates of the starting point
        dx, dy are the change in x and y, respectively
        w is the width of the arrow (shaft/body width)
        head_width, head_length: if either is given, draw a FancyArrow whose head
            can be sized independently of the shaft (wider head, thinner body);
            otherwise fall back to the equilateral mpatches.Arrow (head scales with w).
    '''
    if head_width is None and head_length is None:
        arrow = mpatches.Arrow(x, y, dx, dy, width=w, color=color, fill=True, alpha=alpha, **kwargs)
    else:
        arrow = mpatches.FancyArrow(x, y, dx, dy, width=w, head_width=head_width, head_length=head_length,
                                    length_includes_head=True, color=color, alpha=alpha, **kwargs)
    ax.add_patch(arrow)


def add_direction_arrows(ax, H_circle_x, V_circle_x,y_scale, n_nodes, radius, outbound=True, top_color="tab:orange",
                         bottom_color="tab:blue", arrow_color="tab:purple", arrow_size=1, ):
    # Arrows
    if outbound:
        draw_arrow(ax, H_circle_x-2*radius-y_scale, (n_nodes - 0.5)*y_scale, y_scale*arrow_size, 0, y_scale*arrow_size, arrow_color)
        draw_arrow(ax, (V_circle_x+radius*2), 0.5*y_scale, y_scale*arrow_size, 0, y_scale*arrow_size, arrow_color)
    else:
        # invert the arrow directons
        draw_arrow(ax, H_circle_x-2*radius, (n_nodes - 0.5)*y_scale, -y_scale*arrow_size, 0, y_scale*arrow_size, arrow_color)
        draw_arrow(ax, V_circle_x+radius*2+y_scale, 0.5*y_scale, -y_scale*arrow_size, 0, y_scale*arrow_size, arrow_color)
    ax.text(H_circle_x-y_scale, n_nodes*y_scale, s="H", fontsize=TICK_SIZE, color=bottom_color, horizontalalignment="center")

    ax.text(V_circle_x + y_scale, y_scale, s="O", fontsize=TICK_SIZE, color=top_color, horizontalalignment="center")


def set_distance_plot_yaxis(ax, mask):
    top = mask.tiles_shortest_distances[mask.home_tile, mask.out_tile] + 1 # move the upper limit a bit to show the entire path
    ax.set_ylim(bottom=0, top=top)
    ax.set_yticks([0, 15, 30, mask.tiles_shortest_distances[mask.home_tile, mask.out_tile]])
    ax.set_yticklabels(["Home", "15", "30", "Out"])
    ax.set_ylabel("Distance (tiles)")
    ax.axhline(y=mask.tiles_shortest_distances[mask.home_tile, mask.out_tile], color="black", linestyle="--",
               linewidth=LW_HAIRLINE, zorder=Z_REFERENCE)  # mark the Out port


def format_xs_ys(ax, xs, ylim=None, xlabel="Reward #", ylabel="Interval (s)"):

    # format x axis
    ax.set_xlim(xs[0]-0.5, xs[-1]+0.5)
    # also set the major tics only at the integers
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel(xlabel)

    # format y axis
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)  # always start your y axis from 0!
    if ylim is not None:
        ax.set_ylim(top=ylim)


def plot_illustrative_cbar(ax, aspect=11, cmap="viridis", ticks=None, ticklabels=None, label_loc="left", **kwargs):
    cbar = Colorbar(ax=ax, cmap=cmap, orientation="vertical", **kwargs)
    if label_loc == "left":
        labelleft, labelright = True, False
    elif label_loc == "right":
        labelleft, labelright = False, True
    else:
        raise ValueError("Unsupported label location. Use 'left' or 'right'.")
    if ticks is None:
        ticks = np.arange(0, 2, 1)
    if ticklabels is None:
        ticklabels = ["Start", "End"]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(ticklabels, fontsize=TICK_SIZE)
    cbar.ax.tick_params(length=0, labelleft=labelleft, labelright=labelright)
    cbar.ax.set_aspect(aspect)
    return cbar


def plot_phase_lines(ax, phases=[], color="black", linewidth=LW_HAIRLINE, zorder=Z_REFERENCE, **kwargs):
    '''
    Plot the vertical lines for the phases
    :param ax: figure ax
    :param phases: list of phases
    :param linewidth: defaults to the LW_HAIRLINE reference-line tier. Previously absent, so
        the lines silently inherited the rcParams default and every caller had to pass 0.5.
    :return:
    '''
    for phase in phases:
        ax.axvline(phase, color=color, linestyle="--", linewidth=linewidth, zorder=zorder, **kwargs)


def plot_chance_line(ax, level, color="black", linewidth=LW_HAIRLINE, zorder=Z_REFERENCE,
                     label=None, **kwargs):
    '''
    Plot the horizontal dashed line marking a metric's chance/null level.

    The horizontal counterpart of :func:`plot_phase_lines`, on the ``LW_HAIRLINE`` /
    ``Z_REFERENCE`` tiers that plot_constants reserves for reference lines.

    :param ax: figure ax
    :param level: y value of the null. For a graph error rate use
        ``random_walk.walker_error_rate(mask, unit=...)``; turn error rate is 0.5.
    :param color: pass the series colour only when one axes carries metrics with
        *different* nulls; otherwise black, since equal nulls would coincide.
    :param label: None by default, so the line stays out of ``ax.legend()``. Pass the
        returned handle to ``legend(handles=...)`` to include it.
    :return: the Line2D.
    '''
    return ax.axhline(level, color=color, linestyle="--", linewidth=linewidth,
                      zorder=zorder, label=label, **kwargs)





def add_symbol_for_p_value(ax, p, loc, marker_type="*", color="black", markersize=MS_PT_SMALL, fontsize=TICK_SIZE, plot_ns=False, loc_type="axis", **kwargs):
    """
    Add a symbol for the p-value to the plot. only when p < 0.05
    :param ax: the axis to plot on
    :param p: the p-value to plot
    :param loc: the (x, y) location. Interpretation depends on ``loc_type``:
        ``"axis"`` (default) both x and y are axis fractions in [0, 1];
        ``"numeric"`` both are data coordinates;
        ``"blended"`` x is a data coordinate and y is an axis fraction (via
        ``ax.get_xaxis_transform()``), so the height is fixed relative to the axes
        regardless of the data ``ylim``.
    """
    transform = ax.transData
    if loc_type == "axis":
        y_lim = ax.get_ylim()
        x_lim = ax.get_xlim()
        # check if loc range is in [0, 1]
        if not (0 <= loc[0] <= 1 and 0 <= loc[1] <= 1):
            raise Warning(f"Location {loc} is not in the range [0, 1]. "
                          f"It should be in the format (x, y) where x and y are in [0, 1] range, as it scales with the axis limits.")
        loc = (loc[0] * (x_lim[1] - x_lim[0]) + x_lim[0], loc[1] * (y_lim[1] - y_lim[0]) + y_lim[0]) # convert to data coordinates
    elif loc_type == "blended":
        # x in data coordinates, y as an axes fraction (0-1). Robust to ylim changes.
        transform = ax.get_xaxis_transform()
    # else use the coordinates based on the number in the graph.
    else:
        assert loc_type == "numeric", f"Unsupported loc_type {loc_type}. Use 'axis', 'numeric', or 'blended'."

    if marker_type == "multiple": # add markers for different significance levels
        if p < 0.001:
            marker_str = "***"
        elif p < 0.01:
            marker_str = "**"
        elif p < 0.05:
            marker_str = "*"
        else:
            marker_str = "ns"
        va_loc = "bottom" if marker_str == "ns" else "center"
        ax.text(loc[0], loc[1], s=marker_str, fontsize=fontsize, color=color, ha="center", va=va_loc, transform=transform, **kwargs)
    elif p < 0.05: # just add a single marker
        ax.scatter(loc[0], loc[1], marker=marker_type, zorder=10, color=color, s=markersize, transform=transform, **kwargs)
    elif plot_ns:
        ax.text(loc[0], loc[1], s="ns", fontsize=fontsize, color=color, ha="center", va="center", transform=transform, **kwargs)


def add_signficance_bracket(ax, loc1, loc2, p_value, color="black", fontsize=TICK_SIZE, plot_ns=False, loc_type="axis", **kwargs):
    """
    Add a significance bracket between two locations
    :param ax:
    :param loc1:
    :param loc2:
    :param p_value:
    :param y_offset:
    :param color:
    :param fontsize:
    :param plot_ns:
    :param kwargs:
    :return:
    """
    # add a line between the two locations
    transform = ax.transData
    if loc_type == "axis": # make this relative to the axis limits
        x_lim = ax.get_xlim()
        y_lim = ax.get_ylim()
        loc1 = (loc1[0] * (x_lim[1] - x_lim[0]) + x_lim[0], loc1[1] * (y_lim[1] - y_lim[0]) + y_lim[0])
        loc2 = (loc2[0] * (x_lim[1] - x_lim[0]) + x_lim[0], loc2[1] * (y_lim[1] - y_lim[0]) + y_lim[0])
    elif loc_type == "blended":
        # x in data coordinates, y as an axes fraction (0-1). Robust to ylim changes.
        transform = ax.get_xaxis_transform()
    else:
        assert loc_type == "numeric", f"Unsupported loc_type {loc_type}. Use 'axis', 'numeric', or 'blended'."

    if loc1[1] != loc2[1]: # if the y values are not the same raise warning
        raise Warning(f"loc1 {loc1} and loc2 {loc2} do not have the same y value. The bracket will be slanted")
    if loc1[0] == loc2[0]: # if the x values are the same raise warning
        raise Warning(f"loc1 {loc1} and loc2 {loc2} have the same x value. The bracket will be vertical")

    ax.plot([loc1[0], loc2[0]], [loc1[1], loc2[1]], color=color, linewidth=LW_HAIRLINE,
            zorder=Z_DATA, transform=transform)
    # add the p-value symbol
    add_symbol_for_p_value(ax, p_value, loc=((loc1[0]+loc2[0])/2, loc1[1]), color=color, fontsize=fontsize, plot_ns=plot_ns,
                           loc_type=loc_type, **kwargs)


def format_yaxis_color(ax, color, spine_loc="left"):
    """
    Format the axis for text, spine and lines all have the same color
    :param ax:
    :param color:
    :return:
    """
    ax.yaxis.label.set_color(color)
    ax.spines[spine_loc].set_color(color)
    ax.tick_params(axis='y', colors=color)


def add_letter_labels(FIG, xys, string_sequence="ABCDEFGHIJK"):
    """
    Add letter labels for subplots
    :param FIG:
    :param xys: list of (x, y) coordinates for the labels in figure coordinates

    """
    assert len(xys) <= len(string_sequence), (f"Number of labels {len(xys)} exceeds the length of string sequence {len(string_sequence)}. "
                                              f"Do you need as many panels in one figure?")
    for i, (x, y) in enumerate(xys):
        FIG.text(x, y, string_sequence[i], fontsize=LABEL_SIZE, fontweight="bold", va="top", ha="left")


def add_panel_title(ax, text, pad=TITLE_PAD, fontsize=FONT_SIZE, anchor=1.0, **kwargs):
    """
    Draw a centred heading above ``ax``, offset by a fixed gap measured in points.

    The house replacement for ``ax.set_title``.  Every panel heading in the manuscript
    figures goes through here so that the gap between the text and the top of the panel is
    the same everywhere.
    Parameters
    ----------
    ax : matplotlib.axes.Axes
    text : str
        Heading, ``\n`` for a second line.
    pad : float
        Gap in points between ``anchor`` and the heading's text box.
    anchor : float
        Axes fraction the gap is measured from; ``1.0`` (default) is the top spine.
    fontsize : float
        Defaults to ``FONT_SIZE``; small sub-panel grids pass ``TICK_SIZE``.  T
    **kwargs
        Forwarded to ``ax.text`` (``color``, ``fontweight``, ...).

    Returns
    -------
    matplotlib.text.Text
    """
    offset = ScaledTranslation(0, pad / 72, ax.figure.dpi_scale_trans)
    return ax.text(0.5, anchor, text, transform=ax.transAxes + offset,
                   ha="center", va="bottom", fontsize=fontsize, **kwargs)


def add_floating_panel_title(fig, ax, text, fontsize=FONT_SIZE,
                             anchor=1.0, **kwargs):
    """
    As :func:`add_panel_title`, but parented to the FIGURE so the layout solver never
    sees it.

    Use :func:`add_panel_title` by default.  Reach for this one only when a heading is
    wider than the panel it sits over.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Parent of the returned text; must already have been drawn.
    ax : matplotlib.axes.Axes
        Panel the heading is centred over and measured from.  Only its position is used.
    text, pad, fontsize, anchor, **kwargs
        As :func:`add_panel_title`; the geometry is identical, so the two helpers are
        visually interchangeable and ``tests/test_panel_title.py`` asserts the same
        ``TITLE_PAD`` gap for both.

    Returns
    -------
    matplotlib.text.Text
    """
    offset = ScaledTranslation(0, TITLE_PAD / 72, fig.dpi_scale_trans)
    x, y = (ax.transAxes + offset).transform((0.5, anchor))
    x, y = fig.transFigure.inverted().transform((x, y))
    return fig.text(x, y, text, ha="center", va="bottom", fontsize=fontsize, **kwargs)


def get_legend_objects_as_dict(ax, sort=True):
    """
    Get the legend objects as a dictionary with label as key and list of handles as value
    """
    handles, labels = ax.get_legend_handles_labels()  # do not show repeated labels
    label_object_dict = {label: [] for label in set(labels)}
    for handle, label in zip(handles, labels):
        label_object_dict[label].append(handle)
    by_labels = {label: tuple(value) for label, value in label_object_dict.items()}
    if sort: # sort the dictionary by labels
        by_labels = dict(sorted(by_labels.items(), key=lambda item: item[0]))
    return by_labels


def distance_reward_marker(ax, b_type, t_end, distance_seq, color):
    """Helper to handle the scatter logic."""
    if b_type == "H-O":
        ax.scatter(t_end, distance_seq[-1]-1, s=MS_AREA_LARGE, label="Out",
                   **oh_marker_kwargs("outbound", color))
    elif b_type == "O-H":
        ax.scatter(t_end, distance_seq[-1]+1, s=MS_AREA_LARGE, label="Home",
                   **oh_marker_kwargs("homebound", color))
    else:
        return


def session_distance_plot_label(ax, x_min, x_max):
    by_label = get_legend_objects_as_dict(ax, sort=True)

    # only use one object for each category
    ax.legend([by_label[k][0] for k in by_label.keys()], by_label.keys(),
              bbox_to_anchor=(-0.02, 0.95), loc="lower left",
              fontsize=TICK_SIZE, ncol=6, frameon=False)

    ax.set_xlim(left=x_min, right=x_max)
    ax.set_xlabel("Session time (s)")



def create_legend_for_double_axes(ax, ax2, **kwargs):
    by_label1 = get_legend_objects_as_dict(ax, sort=True)
    by_label2 = get_legend_objects_as_dict(ax2, sort=True)

    # only use one object for each category
    handles = [by_label1[k][0] for k in by_label1.keys()] + [by_label2[k][0] for k in by_label2.keys()]
    labels = list(by_label1.keys()) + list(by_label2.keys())
    # merge the same labels:
    unique_labels = set(labels)
    final_handles = []
    for ul in unique_labels:
        ul_handles = [h for h, l in zip(handles, labels) if l == ul]
        final_handles.append(tuple(ul_handles))
    legend = ax.legend(final_handles, unique_labels, fontsize=TICK_SIZE, **kwargs)
    for handle in legend.legend_handles:
        if handle is not None:
            handle.set_alpha(1.0)
    return legend


def gap_to_str(gap):
    """
    Convert a day range tuple to a string representation.

    :param gap: tuple of (start_day, end_day)
    :return: string representation of the day range
    """
    if gap[0] + 1 == gap[1]:
        return "Overnight"
    elif gap[0] == gap[1]:
        return "Day 1"
    else:
        return f"{gap[0]}–{gap[1]-1}-day gap"


def color_bouts_from_indices(ax, h_indices, o_indices):
    """
    Color spans between adjacent index appearances.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to draw on.
    h_indices, o_indices : sequence of int/float
        Positions where H and O appear.

    Returns
    -------
    patches : list
        List of created axvspan patches.
    """
    # Build event list: (position, label)
    events = [(x, "H") for x in h_indices] + [(x, "O") for x in o_indices]

    if not events:
        return []
    bout_color_dict = bout_type_color_dict
    # Stable tie-breaking for same position: H sorts before O.
    tie_rank = {"H": 0, "O": 1}
    events.sort(key=lambda t: (t[0], tie_rank[t[1]]))

    bout_type_counts = []
    bout_change_locs = []
    patches = []
    # Labels hang from the start of their span (va="top" on the step-downward, inverted y axis
    # both callers set). A label on a SHORT final span would hang past the end of the strip, so
    # it is instead sat on the strip's end (va="bottom"), i.e. kept inside the bar.
    total_span = events[-1][0] - events[0][0]
    short_tail = 0.08 * total_span  # ~ one label height on the strip
    for k, ((x0, a), (x1, b)) in enumerate(zip(events[:-1], events[1:])):
        if x1 == x0:
            continue  # zero-width span
        bout_type = f"{a}-{b}"
        color = bout_color_dict.get(bout_type)
        if bout_type not in bout_type_counts:
            bout_type_counts.append(bout_type)
            is_short_tail = (k == len(events) - 2) and (events[-1][0] - x0 < short_tail)
            ax.text(0.5, events[-1][0] if is_short_tail else x0, bout_type, ha="center",
                    va="bottom" if is_short_tail else "top", fontsize=FONT_SIZE, color=color)
            bout_change_locs.append((x0, color))
        p = ax.axhspan(x0, x1, color=color, alpha=0.25, zorder=Z_SHADE, linewidth=0)
        patches.append(p)
    ax.set_xlim(0, 1)
    return patches, bout_change_locs


def get_normalized_color_seq(signals, cmap=plt.cm.plasma):
    if np.max(signals)-np.min(signals)< 1e-5:
        norm_signal = np.full(signals.shape, np.nan)
    else:
        norm_signal = (signals - np.min(signals))/(np.max(signals)-np.min(signals))
    colors = [cmap(s) for s in norm_signal]
    return colors


def format_value_str(value):
    """
    Return the number of significant digits appropriate for a float value.

    Parameters
    ----------
    value : float
        Non-zero numeric value.

    Returns
    -------
    int
        Number of significant digits: 1 for |value| < 1; floor(log10(|value|))+1
        for |value| >= 1.
    """
    # determine the number of digits in value
    mag = int(np.floor(np.log10(np.abs(value))))
    if mag < 0:
        prec = 1
    else:
        prec = mag+1
    return prec
