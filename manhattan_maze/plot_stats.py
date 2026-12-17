"""Group / memory / gap comparison plots and statistical-result annotations.

Split out of plot_utils.py.
"""
import warnings
import numpy as np
import matplotlib.patheffects as patheffects
from manhattan_maze.plot_constants import (BOX_SCATTER_BOX_DX, BOX_SCATTER_BOX_WIDTH,
                                            BOX_SCATTER_JITTER, BOX_SCATTER_SCATTER_DX,
                                            CAPSIZE, FONT_SIZE, LW_DATA, LW_EMPHASIS, LW_HAIRLINE,
                                            MS_AREA_SMALL, MS_PT_SMALL, PARAM_ANNOTATION_Y,
                                            TICK_SIZE, Z_ANNOTATION, Z_MARKER, Z_REFERENCE)
from manhattan_maze.plot_constants import genotype_colors, POOLED_SOURCE_STYLES
from manhattan_maze.plot_style import plot_chance_line
from manhattan_maze.plot_utils import add_signficance_bracket, add_symbol_for_p_value, format_value_str, format_xs_ys, gap_to_str, plot_array_data, plot_box, plot_jittered_scatter

__all__ = ['plot_bottleneck_chance_line', 'plot_aggregated_choice_ratios','plot_offpath_choice_ratios', 'plot_grouped_memory', 'plot_group_scatter_box_comparison', 'plot_pairwise_results_across_bars', 'get_param_ci', 'annotate_param_estimate', 'plot_param_estimate_with_ci', 'plot_ci_shade', 'plot_ci_ratios',
           'plot_forward_bias_curve', 'format_forward_bias_axes']



BOTTLENECK_DIRECTIONS = ("outbound", "homebound", "interleaved")


def plot_bottleneck_chance_line(ax, mask, direction, annotate=True, linewidth=LW_HAIRLINE,
                                fontsize=TICK_SIZE, label="Random"):
    """
    Dashed walker-null line for a Mask-D bottleneck-choice panel (mice or models).

    Every bottleneck-choice curve is the per-journey ratio of gateway exits into the
    bottleneck, so its chance level is ``random_walk.mask_d_bottleneck_null`` (0.30 outbound,
    0.32 homebound), never ``1/deg(gateway) = 0.2``: a journey's last gateway exit is forced
    into the bottleneck, and short journeys weigh as much as long ones.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    mask : manhattan_maze.mask.Mask
        Mask-D object (``figure_data["masks"]["D"]``).
    direction : {"outbound", "homebound", "interleaved"}
        Journey direction of the plotted series. ``"interleaved"`` is a per-reward series that
        alternates outbound/homebound journeys (e.g. ``"<gt> Mask D goal transition array"``):
        its null alternates between the two values, so the line is drawn at their mean (within
        0.012 of either) and the annotation reports both.
    annotate : bool, default True
        Print the null value(s), 2 d.p., just above the line's right end.
    linewidth, fontsize : float
        Line width and annotation size (defense slides pass their own).
    label : str or None, default "Random"
        Legend label of the line.

    Returns
    -------
    float
        The y value drawn.
    """
    from manhattan_maze.random_walk import mask_d_bottleneck_null

    if direction not in BOTTLENECK_DIRECTIONS:
        raise ValueError(f"direction must be one of {BOTTLENECK_DIRECTIONS}, got {direction!r}")
    if direction == "interleaved":
        nulls = [mask_d_bottleneck_null(mask, outbound) for outbound in (True, False)]
        level, text = float(np.mean(nulls)), "/".join(f"{v:.2f}" for v in nulls)
    else:
        level = mask_d_bottleneck_null(mask, direction == "outbound")
        text = f"{level:.2f}"
    plot_chance_line(ax, level, linewidth=linewidth, label=label)
    if annotate:
        ax.text(1.0, level, text, transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=fontsize, zorder=Z_ANNOTATION)
    return level


def plot_aggregated_choice_ratios(ax, transition_to_node_dict, node_set, bottleneck_color, control_colors=None,
                              mask=None, xlabel=None, ylabel=None, start_idx=0,
                              annotate_random=True, null_linewidth=LW_HAIRLINE,
                              null_fontsize=TICK_SIZE, **kwargs):
    """
    start_idx: the data array do not specify outbound vs. homebound. so we only plot every other column starting from start_idx (0 for outbound, 1 for homebound)
    mask: the Mask-D object; required. The dashed null is the walker's per-journey ratio for the
        direction given by ``start_idx`` (:func:`plot_bottleneck_chance_line`), 0.30 outbound /
        0.32 homebound -- not ``1/deg``.
    annotate_random: if True, print the null's value (2 d.p.) just above the line's right end.
    null_linewidth, null_fontsize: style of the null line and its annotation.
    """
    if mask is None:
        raise ValueError("mask (Mask D) is required to draw the bottleneck walker null")

    start_node, goal_node, control_nodes = node_set
    assert len(control_colors) == len(control_nodes), f"Number of control colors {len(control_colors)} must match number of control nodes {len(control_nodes)}"
    if xlabel is None:
        xlabel="Reward"
    if ylabel is None:
        ylabel="Choice ratio"

    for node, transition_array in transition_to_node_dict.items():
        if node == goal_node:
            plot_array_data(ax,
                            transition_array[:, start_idx::2],
                            stats_type="mean",
                            scatter_colors=[bottleneck_color],
                            plot_scatter=False,
                            shade_alpha=1,
                            line_color=bottleneck_color,
                            plot_shade=True,
                            connect_scatters=True,
                            labels=["Bottleneck"],
                            xlabel=xlabel,
                            ylabel=ylabel,
                            ylim=1.05, **kwargs)
        elif node in control_nodes:
                plot_array_data(ax,
                                transition_array[:, start_idx::2],
                                stats_type="mean",
                                scatter_colors=[control_colors[control_nodes.index(node)]],
                                plot_scatter=False,
                                shade_alpha=1,
                                line_color=control_colors[control_nodes.index(node)],
                                plot_shade=True,
                                connect_scatters=True,
                                labels=[f"Control {node}"],
                                xlabel=xlabel,
                                ylabel=ylabel,
                                ylim=1.05, **kwargs)
        else:
            continue
    plot_bottleneck_chance_line(ax, mask, "outbound" if start_idx == 0 else "homebound",
                                annotate=annotate_random, linewidth=null_linewidth,
                                fontsize=null_fontsize)


def plot_offpath_choice_ratios(ax, transition_dict, colors, smooth_func=None, smooth_window=5,
                               start_idx=None, chance_level=0.25, xlabel="Reward",
                               ylabel="Choice ratio", ylim=0.5, linewidth=LW_DATA):
    """
    Population-average choice ratio over rewards, one line per transition (no spread).

    Companion to :func:`plot_aggregated_choice_ratios` for the off-path biclique
    transitions: for each ``(start, end)`` key it plots the across-session mean choice ratio
    (``np.nanmean`` over sessions, so transitions missing in some sessions are skipped per
    point) as a single colored line — no error bars or scatter — optionally smoothed, then
    adds a dashed chance-level reference.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    transition_dict : dict of {(int, int): ndarray (n_sessions, size)}
        Per-transition choice ratios (e.g. from
        :func:`manhattan_maze.analysis.select_biclique_offpath_transitions`).
    colors : dict of {(int, int): color}
        Line color per transition key (shared with the schematic panel).
    smooth_func : callable or None
        Optional ``f(curve, window) -> curve`` applied to each per-transition mean (e.g.
        :func:`manhattan_maze.utils.moving_average`); ``None`` plots the raw mean.
    smooth_window : int, default 5
        Window passed to ``smooth_func``.
    start_idx : {None, 0, 1}, default None
        ``None`` pools all columns (outbound + homebound); ``0``/``1`` keeps one journey
        phase via ``[:, start_idx::2]`` (outbound / homebound), matching the data contract
        of :func:`manhattan_maze.plot_curves.plot_array_data`.
    chance_level : float, default 0.25
        Y of the dashed black chance line (uniform choice over the 4 opposite-group arms).
    xlabel, ylabel : str
    ylim : float, default 1.05
        Upper y limit.
    
    ``linewidth`` stays an explicit argument, defaulting to the LW_DATA group-mean
    tier, so omitting it cannot fall through to matplotlib's heavier
    ``lines.linewidth``; pinned by ``tests/test_line_style.py``.  No caller overrides it.
    """
    xs = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nanmean of all-NaN slices -> NaN
        for key, array in transition_dict.items():
            data = array if start_idx is None else array[:, start_idx::2]
            mean = np.nanmean(data, axis=0)
            offset = 0
            if smooth_func is not None:
                mean = smooth_func(mean, smooth_window)
                # moving_average defaults to mode="valid": the curve shortens and output j
                # sits at input j + (smooth_window - 1) // 2, so shift xs to keep the true
                # reward numbers on the axis.
                offset = (smooth_window - 1) // 2
            xs = np.arange(len(mean)) + 1 + offset
            ax.plot(xs, mean, color=colors[key], linewidth=linewidth)
    if xs is not None:
        format_xs_ys(ax, xs, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    ax.axhline(chance_level, linewidth=LW_HAIRLINE, color="black", linestyle="--",
               zorder=Z_REFERENCE, label="Chance")


def plot_grouped_memory(ax, gap_array_list, xunit="traverse", yunit="Duration (s)", upper_y=None, **kwargs):
    """
    plot arrays of data, that come in the formats of gap_array_list: a list of tuples of (gap, data_array),
    where gap is a tuple of (start_day, end_day) and data_array is a 2D array of shape (n_sessions, n_traverses)
    """
    x0 = 1
    day_xs = []
    for j, (gap, data_array) in enumerate(gap_array_list):
        _, n_traverses = data_array.shape
        xs = np.arange(n_traverses)+x0
        plot_array_data(ax, data_array, xs=xs, **kwargs)
        x0 += n_traverses
        ax.axvline(x=x0-0.5, color="black", linestyle="--", linewidth=LW_HAIRLINE, zorder=Z_REFERENCE)
        gap_str = gap_to_str(gap)
        day_xs.append((gap_str, x0 - n_traverses//2-1))

    upper_y = ax.get_ylim()[1] if upper_y is None else upper_y
    ax.set_ylim(bottom=0, top=upper_y)
    # add day range labels
    for gap_str, day_x in day_xs:
        ax.text(day_x, upper_y*0.9, gap_str, fontsize=TICK_SIZE,
                color="black", ha="center", va="center", zorder=Z_ANNOTATION)

     # format
    ax.set_xlabel(f"First {n_traverses} {xunit}s after gaps")
    ax.set_ylabel(f"{yunit}", )
    # make x ticks factors of 5
    ax.set_xticks(np.arange(0, x0, 5))
    ax.set_xlim(0.5, x0)


def plot_group_scatter_box_comparison(ax, data_dict, kruskal_results, upper_y=None,
                                      colordict=None, markersize=MS_AREA_SMALL, ylabel="N(reward) 1st hour", plot_ns=False, plot_scatter=True,
                                      markerdict=None, open_markers=None,
                                      point_sources=None, plot_pairwise=True,
                                      box_linewidth=LW_HAIRLINE, scatter_linewidth=None,
                                      bracket_base=0.78):
    """

    ``scatter_only`` is an optional collection of category labels drawn as scatter
    points without a box (e.g. a small-n group whose box quartiles are not
    meaningful); every other category still gets scatter + box.

    ``markerdict`` optionally maps a category label to a scatter marker (default ``"o"``),
    and ``open_markers`` is an optional collection of labels drawn as hollow glyphs. Together
    they let two categories sharing a single ``colordict`` color be told apart by symbol
    (e.g. filled ``"^"`` vs. open ``"v"`` triangles).

    The box and the scatter are drawn at different x offsets within each category slot
    (``box_dx`` / ``scatter_dx``) instead of on top of one another, because a pooled
    27-34 animal cloud otherwise buries the box's median and quartile edges. ``box_width``,
    ``jitter`` and ``box_linewidth`` default to the shared ``BOX_SCATTER_*`` geometry in
    plot_constants; pass ``box_dx=0, scatter_dx=0`` to restore the old overlaid layout.

    ``label_map`` optionally maps a category label to the string drawn on the x axis, for
    categories whose name is too long for a narrow panel (e.g. wrapping a long pooled-group name
    onto two lines). It affects the tick only -- the dict keys, the statistics and any
    legend entry keep the unwrapped name.

    ``point_sources`` optionally maps a category label to a per-value sequence of SOURCE
    labels (one per value, same order as ``data_dict[label]``), splitting that category's
    scatter into sub-cohorts drawn with their own style while the box keeps the single
    ``colordict`` color. This is how a pooled group shows which cohort each animal came
    from: the merged "Control" group draws one blue box over navy filled Sibling
    points and sky-blue hollow Wildtype points. ``source_styles`` maps a source label to
    ``plot_jittered_scatter`` keyword arguments (``color`` / ``marker`` / ``open_marker``)
    and defaults to :data:`~manhattan_maze.plot_constants.POOLED_SOURCE_STYLES`. Categories
    absent from ``point_sources`` are drawn as a single scatter as before.

    ``scatter_linewidth`` is the marker-edge counterpart of ``box_linewidth``

    ``bracket_base`` is the axes fraction of the lowest significance bracket (passed to
    :func:`plot_pairwise_results_across_bars`); keep it above the data at ``upper_y``.
    """
    # House geometry for the box+scatter pair (see plot_constants).
    box_width, jitter = BOX_SCATTER_BOX_WIDTH, BOX_SCATTER_JITTER
    box_dx, scatter_dx = BOX_SCATTER_BOX_DX, BOX_SCATTER_SCATTER_DX
    if colordict is None:
        colordict = genotype_colors
    scatter_only = set()
    open_markers = set(open_markers or [])
    categories = list(data_dict.keys()) # depending on the keys, make pairwise comparison
    # check if category in colordict:
    if isinstance(colordict, str):
        # if colordict is a string, use it for all categories
        colordict = {cat: colordict for cat in categories}
    assert all([cat in colordict for cat in categories]), f"All categories {categories} must be in colordict {colordict.keys()}"

    for k, gt in enumerate(categories):
        counts = data_dict[gt]
        if plot_scatter:
            marker = markerdict.get(gt, "o") if markerdict else "o"
            sources = (point_sources or {}).get(gt)
            if sources is None:
                plot_jittered_scatter(ax, k + scatter_dx, counts, color=colordict[gt],
                                      markersize=markersize, jitter=jitter,
                                      marker=marker, open_marker=gt in open_markers,
                                      linewidths=scatter_linewidth)
            else:
                # one scatter call per source cohort, so colour AND fill/marker can differ
                # within the category. dict.fromkeys keeps first-appearance order, which
                # makes the draw order (and so the overplotting) deterministic.
                styles = POOLED_SOURCE_STYLES
                sources = np.asarray(sources)
                values = np.asarray(counts)
                if len(sources) != len(values):
                    raise ValueError(f"point_sources[{gt!r}] has {len(sources)} labels for "
                                     f"{len(values)} values")
                for src in dict.fromkeys(sources.tolist()):
                    style = styles[src]
                    plot_jittered_scatter(ax, k + scatter_dx, values[sources == src],
                                          markersize=markersize, jitter=jitter,
                                          color=style["color"],
                                          marker=style.get("marker", "o"),
                                          open_marker=style.get("open_marker", False),
                                          linewidths=scatter_linewidth)
        if gt not in scatter_only:
            plot_box(ax, k + box_dx, counts, color=colordict[gt], box_width=box_width,
                     linewidth=box_linewidth)
    # centre the view on the category slots: ax.boxplot (manage_ticks) pads +/-0.5 around the
    # box position itself, which sits box_dx left of the slot, so the groups drift right
    ax.set_xlim(-0.5, len(categories) - 0.5)
    max_rewards = max([max(counts) for counts in data_dict.values()])
    if upper_y is None:
        upper_y = max_rewards / 0.7
    # add significance bracket
    ax.set_ylim(0, upper_y)
    plot_pairwise_results_across_bars(ax, kruskal_results, categories, upper_y, plot_ns=plot_ns,
                                      plot_pairwise=plot_pairwise, bracket_base=bracket_base)

    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(list(categories),
                       fontsize=TICK_SIZE)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE)


def plot_pairwise_results_across_bars(ax, kruskal_results, categories, upper_y=None, plot_ns=False, plot_pairwise=True,
                                      bracket_base=0.78):
    """
    Stack pairwise significance brackets in the top band of the axes.

    Bracket heights are placed as **axes fractions** (``loc_type="blended"``: x in
    data / category coordinates, y as an axes fraction), so the stack sits at a fixed
    position relative to the axes regardless of the data ``ylim``. The lowest bracket
    is at ``bracket_base`` and each subsequent one is ``bracket_step`` higher; the
    caller must leave enough headroom above the data (see
    :func:`plot_group_scatter_box_comparison`) so the ``bracket_base`` line clears the
    tallest box/scatter.

    Parameters
    ----------
    upper_y : float or None
        Unused for placement (kept for backward compatibility); heights are now
        axes-relative via ``bracket_base``/``bracket_step``.
    bracket_base : float
        Axes fraction of the lowest bracket (default 0.78). Raise it together with a
        tighter ``upper_y`` when the data reach a hard ceiling (e.g. 100 %) and the
        default would waste the band above it (fig:ac_full_group C).
    """
    bracket_step = 0.07
    kruskal_stat, kruskal_p, pairwise_results = kruskal_results
    # The omnibus-only symbol rides the same "blended" transform as the brackets below, so
    # its height stays a live axes fraction.  ``loc_type="axis"`` instead bakes 0.9 into the
    # ylim in force at draw time, and a caller that equalises ylim across panels afterwards
    # (plot_d_gen_supp E/F) would then see the symbol sit lower in whichever panel did not
    # set the shared maximum.  x is the axes mid-point in data coordinates -- what the old x
    # fraction of 0.5 resolved to.
    x_mid = float(np.mean(ax.get_xlim()))
    if pairwise_results is None:
        # Omnibus not significant, so the gate closed and no post-hoc was run.  The omnibus
        # is all there is to show, hence plot_ns=True regardless of the caller's setting.
        add_symbol_for_p_value(ax, kruskal_p, (x_mid, 0.9), loc_type="blended", plot_ns=True)
        return
    if not plot_pairwise:
        # Caller wants the omnibus only.  Use this where the post-hoc is not interpretable
        # even though the gate opened -- e.g. at n=5 the two-sided Wilcoxon signed-rank
        # p cannot fall below 2/2**5 = 0.0625, so every pair is "ns" by construction and
        # annotating them misreports the design as a null result (see plot_d_full.py, panel H).
        add_symbol_for_p_value(ax, kruskal_p, (x_mid, 0.9), loc_type="blended", plot_ns=plot_ns)
        return
    if not plot_ns:
        groups_to_plot = pairwise_results[pairwise_results.p_value < 0.05].reset_index(drop=True)
    else:
        groups_to_plot = pairwise_results
    for k, row in groups_to_plot.iterrows():
        group1 = row.group1
        group2 = row.group2
        p_value = row.p_value
        x1 = categories.index(group1)
        x2 = categories.index(group2)
        y = bracket_base + k * bracket_step  # axes fraction (blended transform)
        loc1 = (x1, y)
        loc2 = (x2, y)
        add_signficance_bracket(ax, loc1, loc2, p_value, plot_ns=True, marker_type="multiple", loc_type="blended")




def get_param_ci(summary_df, param_name):
    """
    Pull one parameter's bootstrap estimate and CI bounds from a fit summary frame.

    Single source for reading a ``fit_traverse_data_df_with_bootstrap`` summary so
    the curve-fit supplementary plots all extract values the same way. Raises a
    clear error naming the available parameters instead of the silent empty-slice
    ``IndexError`` the supp plots used to hit when a name drifted.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Bootstrap summary with columns ``Parameter``, ``Estimate``, ``CI_lower``,
        ``CI_upper``.
    param_name : str
        Parameter to look up (e.g. ``"D_infty"``, ``"delta"``).

    Returns
    -------
    tuple of float
        ``(estimate, ci_lower, ci_upper)``.
    """
    sub_df = summary_df[summary_df.Parameter == param_name]
    if sub_df.empty:
        raise KeyError(
            f"Parameter {param_name!r} not found in summary_df; "
            f"available parameters: {list(summary_df.Parameter)}"
        )
    row = sub_df.iloc[0]
    return row["Estimate"], row["CI_lower"], row["CI_upper"]


def annotate_param_estimate(ax, x, estimate, ci_lower, ci_upper, y, color, zorder, prec=None):
    """
    Draw the two-line ``$estimate^{+hi}_{-lo}$`` annotation above an estimate marker.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    x : float
        X position of the annotation in data coordinates (matches the estimate marker).
    estimate, ci_lower, ci_upper : float
        Point estimate and CI bounds.
    y : float
        Y position of the annotation as an axes fraction (top-aligned), so the label
        stays put relative to the axes regardless of the data ``ylim`` (``1.0`` is the
        top spine; ``> 1`` sits above it). Drawn via ``ax.get_xaxis_transform()``
        (data x, axes-fraction y).
    color : color
        Text color.
    prec : int or None
        Significant digits; defaults to ``format_value_str(estimate)`` so precision
        tracks the printed value. Callers keying off the axis scale pass ``prec``
        explicitly (see :func:`plot_param_estimate_with_ci`).
    """
    if prec is None:
        prec = format_value_str(estimate)
    lo_err = estimate - ci_lower
    hi_err = ci_upper - estimate
    value_str = (
        rf"$\mathregular{{{estimate:.{prec}g}}}$" + "\n" +
        rf"$^{{\mathregular{{+{hi_err:.{prec}g}}}}}_{{\mathregular{{-{lo_err:.{prec}g}}}}}$"
    )
    # white outline keeps the label readable where it overlaps the error bars
    ax.text(x, y, value_str, va="top", color=color, fontweight="bold",
            fontsize=TICK_SIZE, ha="center", zorder=zorder,
            transform=ax.get_xaxis_transform(),
            path_effects=[patheffects.withStroke(linewidth=LW_EMPHASIS, foreground="white")])


def plot_param_estimate_with_ci(ax, x, summary_df, param_name, color, ylim,
                                markersize=MS_PT_SMALL, capsize=CAPSIZE):
    """
    Plot a single parameter estimate as an asymmetric-CI error bar, optionally annotated.

    Shared core of the curve-fit supplementary panels: looks the parameter up via
    :func:`get_param_ci`, draws the error bar at ``x``, and (by default) writes the
    ``annotate_param_estimate`` value label just above the axes (``PARAM_ANNOTATION_Y``),
    so it tracks the axes rather than the data ``ylim``.

    Returns
    -------
    tuple of float
        ``(estimate, ci_lower, ci_upper)`` so callers can reuse the bounds (e.g. for a
        Day-1 reference band).
    """
    estimate, ci_lower, ci_upper = get_param_ci(summary_df, param_name)
    yerr = np.array([[estimate - ci_lower], [ci_upper - estimate]])
    ax.errorbar(x, estimate, yerr=yerr, color=color, fmt=".", markersize=markersize,
                capsize=capsize, elinewidth=LW_HAIRLINE)
    prec = format_value_str(ylim[1])
    annotate_param_estimate(ax, x, estimate, ci_lower, ci_upper, PARAM_ANNOTATION_Y, color,
                            prec=prec, zorder=Z_MARKER)
    return estimate, ci_lower, ci_upper


def plot_ci_shade(ax, x, ci_lower, ci_upper, color, width=0.3, alpha=0.3):
    """
    Shade a horizontal CI band centred on ``x`` (used for the reference/control overlays).
    """
    ax.fill_between([x - width, x + width], [ci_lower, ci_lower], [ci_upper, ci_upper],
                    color=color, alpha=alpha, zorder=0)

def plot_ci_ratios(ax, ratio_df, param_latex=None, color="black", reference=1.0,
                   markersize=MS_PT_SMALL, capsize=CAPSIZE, linewidth=LW_HAIRLINE, xlabel="Relative value", annotate=False,
                   offset=0.0):
    """
    Forest-style plot of Day-2/Day-1 curve-derived ratios with bootstrap CIs.

    One horizontal error bar per row of ``ratio_df``: the y-axis lists the
    curve-derived quantities (LaTeX labels) and the x-axis shows each ratio with its
    ``[CI_lower, CI_upper]`` interval.  Duration (D) and turn-error (E) rows
    share one axis, and the cached table already holds both metrics' rows::

        ratios = figure_data_dict   # from utils.load_all_figure_data()
        summary = ratios["Wildtype two day param ratios"]
        summary = summary[summary.Session == "all"]   # across-combinations summary rows
        plot_ci_ratios(ax, summary, param_latex=config.PARAM_LATEX)   # config from scripts/

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    ratio_df : pd.DataFrame
        One row per curve-derived quantity with columns ``Parameter``, ``Ratio``,
        ``CI_lower``, ``CI_upper``.  Rows are drawn top-to-bottom in the given order.
    param_latex : dict or None
        Maps parameter name to its LaTeX tick label (e.g. ``config.PARAM_LATEX``
        from ``scripts/config.py``, derived from ``CURVE_FIT_SPECS``).  When None,
        each label falls back to ``f"${name}$"``; an unmapped name uses the same
        fallback.
    color : color or dict
        Single color, or a ``{parameter_name: color}`` mapping.
    reference : float, default 1.0
        x position of the dashed reference line (1 = no Day-2 change).
    markersize, capsize : float
        Error-bar marker and cap sizes.
    linewidth : float, default 0.5
        Thickness of the error-bar line and caps.
    xlabel : str
        X-axis label.
    annotate : bool, default False
        If True, write each ratio's value beside its marker.
    offset : float, default 0.0
        Vertical shift applied to every bar's y position.  Call twice with, e.g.,
        ``offset=-0.15`` and ``offset=+0.15`` to draw two series (different days or
        genotypes) side by side at the same parameter rows without overlap.
    """
    if param_latex is None:
        param_latex = {}
    df = ratio_df.reset_index(drop=True)
    ys = np.arange(len(df)) + offset
    for y, (_, row) in zip(ys, df.iterrows()):
        estimate, ci_lower, ci_upper = row["Ratio"], row["CI_lower"], row["CI_upper"]
        xerr = np.array([[estimate - ci_lower], [ci_upper - estimate]])
        c = color[row["Parameter"]] if isinstance(color, dict) else color
        ax.errorbar(estimate, y, xerr=xerr, fmt="o", color=c,
                    markersize=markersize, capsize=capsize,
                    elinewidth=linewidth, capthick=linewidth, zorder=5)
        if annotate:
            prec = format_value_str(estimate) + 1
            ax.text(ci_upper, y, f"  {estimate:.{prec}g}", va="center", ha="left",
                    color=c, fontsize=TICK_SIZE)

    ax.axvline(reference, color="black", linestyle="--", linewidth=LW_HAIRLINE, zorder=Z_REFERENCE)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels([param_latex.get(p, rf"${p}$") for p in df["Parameter"]])
    ax.set_ylim(-0.5, len(df) - 0.5)
    ax.invert_yaxis()  # first row at the top, forest-plot convention
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, 1.2)


FORWARD_BIAS_NULL = 0.5  # memoryless (beta=0.5) walker: no preference for the forward exit


def plot_forward_bias_curve(ax, x, beta, se, color, label=None, alpha=0.25):
    """
    Draw one cohort's first-journey forward bias: mean beta_hat line + mean +/- SE band.

    Inputs are one cell of a ``utils.first_journey_forward_bias_curve`` output (the
    ``"... first journey forward bias"`` figure_data keys). Grid points with NaN beta (the
    unpopulated edges, see docs/data_contracts.md) are dropped before drawing.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    x, beta, se : array-like
        Grid position (fraction of the 1st journey), cohort-mean beta_hat, SE across animals.
    color : color
    label : str, optional
        Legend label for the line (None keeps it out of the legend).
    alpha : float, optional
        Opacity of the SE band.

    Returns
    -------
    matplotlib.lines.Line2D
    """
    x, beta, se = (np.asarray(a, dtype=float) for a in (x, beta, se))
    ok = ~np.isnan(beta)
    line, = ax.plot(x[ok], beta[ok], color=color, lw=LW_DATA, label=label)
    ax.fill_between(x[ok], (beta - se)[ok], (beta + se)[ok], color=color, alpha=alpha, lw=0)
    return line


def format_forward_bias_axes(ax, ylim=(0, 0.8), xlim=(0.1, 0.9), chance_label="Random",
                             xlabel="Fraction of the 1st journey", ylabel=r"Forward bias $\hat{\beta}$"):
    """
    Format an axes holding forward-bias curves: 0.5 null line, limits and axis labels.

    Call once per axes (curves via :func:`plot_forward_bias_curve`). Pass ``xlabel=None`` /
    ``ylabel=None`` to leave a label off, e.g. on inner panels of a shared row.

    Returns
    -------
    matplotlib.lines.Line2D
        The chance line.
    """
    chance = plot_chance_line(ax, FORWARD_BIAS_NULL, label=chance_label)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    return chance
