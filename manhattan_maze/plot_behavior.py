"""Rasters, corridor-discovery, Markov-step, memory, and single-session/bout plots.

Split out of plot_utils.py.
"""
import time

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from manhattan_maze.plot_constants import (ALPHA_FAINT, CAPSIZE, LW_DATA, LW_HAIRLINE,
                                            LW_TRAJECTORY, MARKER_SIZE, MS_AREA_LARGE, TICK_SIZE,
                                            Z_DATA, Z_RAW_TRACE, Z_REFERENCE)
from manhattan_maze.plot_constants import bout_type_color_dict, genotype_colors
from manhattan_maze.plot_utils import add_panel_title, distance_reward_marker, format_yaxis_color, gap_to_str, oh_marker_kwargs, plot_jittered_scatter, plot_oh_scatter_line, session_distance_plot_label
from manhattan_maze.plot_data import TRAVERSE_BOUT_TYPES
from manhattan_maze.utils import make_colorline

__all__ = ['plot_example_rasters_from_data', 'plot_individual_memory', 'plot_relative_memory', 'plot_bout_path', 'plot_tile_seq', 'plot_reward_raster', 'plot_tile_distance', 'binned_step_counts', 'binned_step_rate', 'plot_speed_hist']






def plot_individual_memory(ax, metric_dict, averaging_func, a_days, scatter_zorder=Z_RAW_TRACE, plot_scatter=True,
                           **kwargs):
    """
    Per-traverse points for one animal, with a width-5 moving average over each day.
    ``plot_scatter=False`` drops the points entirely, leaving only the smoothed lines.
    """
    # one axis per metric; a twin y-axis is added only when a second metric is given
    metric_names = list(metric_dict.keys())
    if len(metric_names) == 1:
        # only one axis is enough
        axes = [ax]
    else:
        axes = [ax, ax.twinx()]

    axes_colors = ["tab:grey", "tab:red"]   # primary metric, then the twin axis

    for k, metric_name in enumerate(metric_names):
        metric_array = metric_dict[metric_name]
        n_sessions, n_traverses = metric_array.shape
        for j in range(n_sessions):
            xs = np.arange(n_traverses)+ j*n_traverses+1
            ys = metric_array[j]
            if plot_scatter:
                plot_oh_scatter_line(axes[k], ys=ys, xs=xs,
                                     scatter_colors=[axes_colors[k], axes_colors[k]],
                                     line_color=None, format_xy=False, alpha=ALPHA_FAINT,
                                     scatter_zorder=scatter_zorder, **kwargs,)
            ays = averaging_func(ys, window_size=5, mode="valid")
            axes[k].plot(xs[2:-2], ays, color=axes_colors[k], zorder=Z_DATA, **kwargs)
            axes[k].axvline(x=(j+1)*n_traverses+0.5, color="black", linestyle="--", linewidth=LW_HAIRLINE,
                            zorder=Z_REFERENCE)

    assert len(a_days) == n_sessions, f"Length of a_days {len(a_days)} must match number of sessions {n_sessions}"
    for i, day in enumerate(a_days):
        ax.text((i+0.5)/len(a_days), 0.9, f"Day {day+1}", fontsize=TICK_SIZE,
            color="black", ha="center", va="center", transform=ax.transAxes, zorder=15)
    # format
    ax.set_xlabel(f"First {n_traverses} traverses each day")
    ax.set_xlim(0, n_sessions*n_traverses+1)
    for i, (a, loc) in enumerate(zip(axes, ["left", "right"])):
        a.set_ylabel(metric_names[i])
        a.set_ylim(bottom=0)
        format_yaxis_color(a, axes_colors[i], spine_loc=loc)

    return tuple(axes)


# of different day ranges
def plot_relative_memory(axes, ratio_dict, raw_dict=None, day_gaps=None, format_title=True,
                           colordict=None, ylabel="Post − pre", plot_scatter=True,
                           source_styles=None, label_map=None, ylim=None, reference=0.0,
                           value_col="SessionDiff"):
    """Plot per-genotype memory estimates across day-gap ranges.

    For each day-gap range (one column of axes) and each genotype, draws the
    observed estimate with its bootstrap confidence interval (errorbar + centre bar)
    and overlays the per-session values as jittered scatter points. The default
    readout is the post-minus-pre difference (reference 0); the Day-1 ratio panel
    passes ``reference=1, value_col="SessionRatio"``.

    Parameters
    ----------
    axes : list of matplotlib.axes.Axes
        One axis per day-gap range; ``len(axes)`` must equal ``len(day_gaps)``.
    ratio_dict : dict[str, list of tuple]
        Maps genotype label to a list of ``(gap, estimate, low, high)`` tuples, one
        per day-gap range: a post-gap minus pre-gap mean (metric units;
        ``bootstrap.post_pre_difference``) or a post-gap / Day-1 ratio
        (``bootstrap.relative_performance``). ``low``/``high`` are the
        confidence-interval bounds.
    raw_dict : dict[str, list of tuple], optional
        Maps genotype label to a list of ``(gap, raw_df)`` tuples, one per
        day-gap range. ``raw_df`` has a ``Day`` column (``Day == 0`` rows are
        excluded) and a ``value_col`` column of per-session values.
        Required unless ``plot_scatter`` is False.
    day_gaps : list of tuple of int, optional
        Inclusive-exclusive day-gap ranges ``(start, end)``; defaults to
        ``[(1, 2), (2, 15), (15, 61)]``,
    format_title : bool, optional
        If True, write the per-column gap titles via
        :func:`~manhattan_maze.plot_utils.gap_to_str` ("Overnight", "N–M-day gap") --
        the same strings :func:`~manhattan_maze.plot_stats.plot_grouped_memory` uses,
        wrapped onto two lines here to fit the narrow columns these panels are drawn in.
    colordict : dict[str, color], optional
        Maps genotype to plot color; defaults to ``genotype_colors``.
    ylabel : str, optional
        Y-axis label for the leftmost (visible-axis) column.
    plot_scatter : bool, optional
        If False, draw only the ratio and its confidence interval and omit the
        per-session points, making ``raw_dict`` unnecessary. Mirrors the flag of
        the same name on :func:`plot_individual_memory`; ``scripts/defense_plots.py``
        uses it because at slide scale the jittered points crowd the CIs that are
        the actual reading.
    source_styles : dict[str, dict], optional
        Maps a value of the raw frame's ``Genotype`` column to
        :func:`plot_jittered_scatter` keyword arguments (``color`` / ``marker`` /
        ``open_marker``). Used for a POOLED category whose rows record the source cohort
        they came from rather than the group label, so the merged "Control"
        group's points stay identifiable as Control or Wildtype while its ratio and CI are
        estimated over the pooled sessions. Rows whose ``Genotype`` is not in the mapping
        fall back to the category colour.
    label_map : dict[str, str], optional
        Maps a category to the string drawn on the x axis (e.g. a two-line wrap of a long
        group name). Affects ticks only.
    ylim : tuple of float, optional
        Shared y limits for every column. If None, the columns share the union of
        their autoscaled limits.
    reference : float, optional
        Height of the dashed no-change line: 0 for a difference, 1 for a ratio.
    value_col : str, optional
        Column of ``raw_df`` holding the per-session values.

    Returns
    -------
    None
        Draws onto ``axes`` in place.

    Notes
    -----
    Only the leftmost axis keeps a visible y-axis; the remaining columns share
    its scale with the y-axis hidden. A dashed line at ``reference`` marks no
    change.
    """
    if day_gaps is None:
        day_gaps = [(1, 2), (2, 15), (15, 61)]
    # for each range of day gaps, determine the selected dataset.

    # check axes length
    assert len(day_gaps) == len(axes), "Number of day gap ranges must match number of axes"
    categories = list(ratio_dict.keys()) # genotype

    if colordict is None:
        colordict = genotype_colors

    def column_of(gap):
        """Index of the axis that displays ``gap``.
        """
        return day_gaps.index(tuple(gap))

    def raw_frame(cat, gap):
        """Raw per-session frame for ``cat`` in ``gap``'s bin, or None if it has none."""
        if raw_dict is None or cat not in raw_dict:
            return None
        for saved_gap, raw_df in raw_dict[cat]:
            if tuple(saved_gap) == tuple(gap):
                return raw_df
        return None

    def sole_source(cat, gap):
        """The one source cohort behind category ``cat`` in ``gap``'s bin, else None.
        """
        if not source_styles:
            return None
        raw_df = raw_frame(cat, gap)
        if raw_df is None:
            return None
        present = list(dict.fromkeys(raw_df[raw_df["Day"] != 0].get("Genotype", [])))
        return present[0] if len(present) == 1 and present[0] in source_styles else None

    drawn = {i: [] for i in range(len(axes))}

    for label_index, cat in enumerate(categories):
        for sub_result in ratio_dict[cat]:
            gap, observed_diff, low, high = sub_result
            i = column_of(gap)
            drawn[i].append(cat)
            only = sole_source(cat, gap)
            color = source_styles[only]["color"] if only else colordict[cat]
            yerr = np.array([[observed_diff - low], [high - observed_diff]])
            # Plot errorbar with smaller caps
            axes[i].errorbar(label_index, observed_diff, yerr=yerr, color=color, fmt="none", capsize=CAPSIZE, elinewidth=LW_HAIRLINE, zorder=5)
            # Add longer horizontal line through the center point
            center_linelength = 0.12
            axes[i].plot([label_index - center_linelength, label_index + center_linelength],
                        [observed_diff, observed_diff], color=color, linewidth=LW_DATA, zorder=6)
            # add raw data points
            if plot_scatter:
                assert raw_dict is not None, "raw_dict is required unless plot_scatter is False"
                raw_df = raw_frame(cat, gap)  # matched on the gap tuple, not list position
                assert raw_df is not None, f"no raw frame for {cat!r} at gap {tuple(gap)}"
                post_gap = raw_df[raw_df["Day"] != 0]
                styled = set(source_styles or {}) & set(post_gap.get("Genotype", []))
                if not styled:
                    plot_jittered_scatter(axes[i], label_index,
                                          post_gap[value_col].values, color)
                else:
                    for src in dict.fromkeys(post_gap["Genotype"].tolist()):
                        style = source_styles.get(src, {"color": color})
                        rows = post_gap[post_gap["Genotype"] == src]
                        plot_jittered_scatter(axes[i], label_index, rows[value_col].values,
                                              color=style.get("color", color),
                                              marker=style.get("marker", "o"),
                                              open_marker=style.get("open_marker", False))

    if ylim is None:  # one shared scale: the union of the columns' autoscaled limits
        limits = [ax.get_ylim() for ax in axes]
        ylim = (min(lo for lo, _ in limits), max(hi for _, hi in limits))
    for i, ax in enumerate(axes):
        ax.set_ylim(ylim)
        ax.axhline(reference, color="black", linestyle="--", linewidth=LW_HAIRLINE, zorder=Z_REFERENCE)
        if format_title:
            add_panel_title(ax, gap_to_str(day_gaps[i]).replace(" gap", "\ngap"),
                            fontsize=TICK_SIZE)
        ticks, tick_labels = [], []
        for label_index, cat in enumerate(categories):
            if cat not in drawn[i]:
                continue
            ticks.append(label_index)
            tick_labels.append(sole_source(cat, day_gaps[i])
                               or (label_map or {}).get(cat, cat))
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim([-0.4, len(categories) - 0.6])
        if i > 0:
            axes[i].yaxis.set_visible(False)
        else:
            ax.set_ylabel(ylabel)


def plot_bout_path(ax, path_df, mask, fig=None, noise=0.1, fig_size=(3, 3),
                   cmap=None, linewidth=LW_DATA, plot_colorbar=True, alpha=1.0,
                   plot_mask=True, color=None, plot_start_time=False, plot_duration=False,
                   plot_symbol=False, marker_size=MS_AREA_LARGE, marker_color="black", title=None,
                   draw_bottleneck=False):
    """
    Draw a bout's discrete cell path on the maze, coloured by progress through the bout.


    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Axes to draw on.  If None, a new figure of ``fig_size`` is created.
    path_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_bout_path_data`.
    mask : Mask
        Mask whose geometry is drawn and whose ports the symbols mark.
    fig : matplotlib.figure.Figure or None, default None
        Figure used for the colorbar; required when ``plot_colorbar`` is True.
    noise : float, default 0.1
        Gaussian jitter (in cells) added to the path so repeated visits stay visible.
    fig_size : tuple, default (3, 3)
        Size of the created figure when ``ax`` is None.
    cmap : matplotlib.colors.Colormap or None, default None
        Colormap for the path; None means ``viridis``.
    linewidth : float, default 1.0
        Path line width.
    plot_colorbar : bool, default True
        Draw a colorbar whose ticks are labelled with step counts.
    alpha : float, default 1.0
        Path opacity.
    plot_mask : bool, default True
        Draw the mask underneath the path.
    color : color spec or None, default None
        Single colour for the whole path, overriding ``cmap``.
    plot_start_time : bool, default False
        Annotate the bout's start time (needs a non-NaN ``start_time_s``).
    plot_duration : bool, default False
        Annotate the sleep-thresholded bout duration in seconds.
    plot_symbol : bool, default False
        Mark the destination port: up-triangle at Out for H-O, white down-triangle at
        Home for O-H.
    marker_size : float, default 10
        Port marker size.
    marker_color : str, default "black"
        Port marker fill (H-O) or edge (O-H) colour.
    title : str or None, default None
        Axes title.  None composes the default ``"Mask <name>\\n<animal>, Session
        <idx>, Bout <idx>"`` from ``path_df``, falling back to just the mask name when
        the table carries no animal identity.
    draw_bottleneck : bool, default False
        Mark the Mask D bottleneck corridor in red under the path
        (``Mask.draw_bottleneck``).  Only when ``plot_mask`` is True.

    Notes
    -----
    The jitter is drawn as a single ``np.random.randn(n, 2)`` call, matching the
    original method's consumption of the global RNG stream so that seeding reproduces
    identical panels.  These panels are therefore *not* byte-reproducible without an
    explicit seed.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=fig_size)
    if cmap is None:
        cmap = plt.get_cmap('viridis')

    if plot_mask:
        mask.plot(ax=ax)
        if draw_bottleneck:
            mask.draw_bottleneck(ax)

    # Jitter as one (n, 2) draw, exactly as Bout.plot did, to preserve the RNG stream.
    xy = path_df[["col", "row"]].to_numpy(dtype=float)
    x, y = xy.T + 0.5 + noise * np.random.randn(len(xy), 2).T
    traj = make_colorline(x, y, ax=ax, cmap=cmap, linewidth=linewidth, alpha=alpha, color=color)

    n_steps = int(path_df["n_steps"].iloc[0]) if len(path_df) else 0
    if plot_colorbar:
        cbar = fig.colorbar(traj, ax=ax, ticks=np.linspace(0, 1, 5))
        cbar.ax.set_yticklabels(np.linspace(0, n_steps, 5).astype(int), fontsize=TICK_SIZE)

    if plot_duration:
        ax.text(x=0.5, y=-0.05, s=f"{float(path_df['duration_s'].iloc[0]):.2f}s",
                ha="center", va="top", fontsize=TICK_SIZE, transform=ax.transAxes)
    if plot_start_time:
        start_time = float(path_df["start_time_s"].iloc[0])
        ax.text(x=0.01, y=-0.05,
                s=f"Start: {time.strftime('%H:%M:%S', time.gmtime(round(start_time)))}",
                ha="left", va="top", fontsize=TICK_SIZE, transform=ax.transAxes)

    bout_type = path_df["bout_type"].iloc[0] if len(path_df) else "Unknown"
    if plot_symbol:
        if bout_type == "H-O":  # outbound: mark the Out port it reached
            port_pos = mask.out_pos
            ax.scatter(port_pos[0] + 0.5, port_pos[1] + 0.5, s=marker_size, zorder=10,
                       **oh_marker_kwargs("outbound", marker_color))
        elif bout_type == "O-H":  # homebound: mark the Home port it reached
            port_pos = mask.home_pos
            ax.scatter(port_pos[0] + 0.5, port_pos[1] + 0.5, s=marker_size, zorder=10,
                       **oh_marker_kwargs("homebound", marker_color))

    ax.set_aspect("equal", "box")
    ax.set_xlim(left=0, right=mask.size)
    if title is None:
        title = _bout_path_title(path_df, mask)
    if title:
        add_panel_title(ax, title)


def _bout_path_title(path_df, mask):
    """
    Compose the default bout-path title from a path table.

    Parameters
    ----------
    path_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_bout_path_data`.
    mask : Mask
        Mask supplying the configuration name.

    Returns
    -------
    str
        ``"Mask <name>\\n<animal>, Session <idx>, Bout <idx>"``, or just
        ``"Mask <name>"`` when the table has no animal identity (a detached bout
        reconstructed from a figure cache).
    """
    if not len(path_df):
        return f"Mask {mask.name}"
    animal = path_df["trajectory_name"].iloc[0]
    if not animal:
        return f"Mask {mask.name}"
    return (f"Mask {mask.name}\n"
            f"{animal}, Session {int(path_df['session_idx'].iloc[0])}, "
            f"Bout {int(path_df['bout_idx'].iloc[0])}")


def plot_tile_seq(ax, tile_df, inverse=False, fps=None, **plot_kwargs):
    """
    Plot a bout's tile-graph distance to its goal against time.

    Render half of :meth:`~manhattan_maze.trajectory.Bout.plot_tile_seq`; consumes
    :func:`~manhattan_maze.plot_data.get_tile_seq_data`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Axes to draw on.  If None, a new 3x3 inch figure is created.
    tile_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_tile_seq_data`.
    inverse : bool, default False
        Put ``t = 0`` at the *end* of the bout (times become negative), so several
        traverses of different lengths align on their reward.
    fps : float or None, default None
        Frames per second.  None reads it from the table's ``fps`` column, which
        :func:`~manhattan_maze.plot_data.get_tile_seq_data` provides.  Pass it explicitly
        when driving this from a cached ``"tile steps"`` table, where ``fps`` lives in the
        accompanying meta/manifest table instead of being repeated per step.
    **plot_kwargs
        Forwarded to ``ax.plot`` (``color``, ``alpha``, ``linewidth``, ``label``, ...).
        ``label`` must keep flowing through: the callers build legends by reading
        artist labels back off the axes.

    Returns
    -------
    list of matplotlib.lines.Line2D
        The drawn line, as returned by ``ax.plot``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    frames = tile_df[["in_frame", "out_frame"]].to_numpy()
    fps = float(tile_df["fps"].iloc[0]) if fps is None else float(fps)
    origin = frames[-1, -1] if inverse else frames[0, 0]
    times_s = (frames - origin) / fps
    return ax.plot(times_s[:, -1], tile_df["tile_distance"].to_numpy(dtype=float), **plot_kwargs)


def plot_reward_raster(ax, raster_df, y_loc, color="black", markersize=MS_AREA_LARGE, y_increment=0.1,
                       reverse=False, plot_end=True):
    """
    Draw one session's rewards as a raster row along the in-maze clock.

    Render half of
    :meth:`~manhattan_maze.trajectory.Session.plot_reward_interval_raster`; consumes
    :func:`~manhattan_maze.plot_data.get_reward_raster_data`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    raster_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_reward_raster_data`.
    y_loc : float
        Row centre for this session's markers (e.g. an animal index).
    color : str, default "black"
        Marker colour (outbound fill / homebound edge).
    markersize : float, default 10
        Scatter marker size.
    y_increment : float, default 0.1
        Vertical offset separating the outbound row (``y_loc + y_increment``) from the
        homebound row (``y_loc - y_increment``).
    reverse : bool, default False
        Shift the clock so ``t = 0`` sits at the *end* of the session (all times become
        negative), to place a pre-swap session before a swap at ``t = 0``.
    plot_end : bool, default True
        Draw a short vertical line at the session end.  When False, ``end_line`` is
        None -- used when several sessions share one row and only one end marker is
        wanted.

    Returns
    -------
    tuple
        ``(out_scatter, home_scatter, end_line)`` matplotlib artists for legend
        building; ``end_line`` is None when ``plot_end`` is False.
    """
    times_in_maze = raster_df["cum_duration_s"].to_numpy(dtype=float)
    if reverse:
        times_in_maze = times_in_maze - times_in_maze[-1]  # have t=0 at the end of the session
    out_times = times_in_maze[raster_df["is_ho"].to_numpy(dtype=bool)]
    home_times = times_in_maze[raster_df["is_oh"].to_numpy(dtype=bool)]

    out_scatter = ax.scatter(out_times, [y_loc + y_increment] * len(out_times), s=markersize,
                             label="Out reward", **oh_marker_kwargs("outbound", color))
    home_scatter = ax.scatter(home_times, [y_loc - y_increment] * len(home_times), s=markersize,
                              label="Home reward", **oh_marker_kwargs("homebound", color))
    if plot_end:
        end_line = ax.plot([times_in_maze[-1], times_in_maze[-1]],
                           [y_loc - y_increment, y_loc + y_increment],
                           color="black", linewidth=LW_DATA, label="Session End")[0]
    else:
        end_line = None
    return out_scatter, home_scatter, end_line


def plot_tile_distance(ax, dist_df, reference_frame=None, figsize=None, reward_color="black",
                       linewidth=LW_DATA, plot_bout_types=True, bout_type_colors=None):
    """
    Plot distance-to-home over session time, one grey trace per bout.

    Render half of
    :meth:`~manhattan_maze.trajectory.Session.plot_tile_distance_over_time`; consumes
    :func:`~manhattan_maze.plot_data.get_tile_distance_data`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Axes to draw on.  If None, a new figure of ``figsize`` is created.
    dist_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_tile_distance_data`.
    reference_frame : int or None, default None
        Time origin.  None uses the table's own ``session_first_frame``; pass the parent
        session's first frame to place a sliced segment on the full session's clock.
    figsize : tuple or None, default None
        Size of the created figure when ``ax`` is None.
    reward_color : color spec or None, default "black"
        Colour of the reward markers at traverse ends; falsy disables them.
    linewidth : float, default 1
        Trace line width.
    plot_bout_types : bool, default True
        Shade each bout by type and annotate traverse numbers.
    bout_type_colors : dict or None, default None
        Bout-type to colour mapping; None uses
        :data:`~manhattan_maze.plot_constants.bout_type_color_dict`.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if not len(dist_df):
        return ax

    fps = float(dist_df["fps"].iloc[0])
    ref_frame = (reference_frame if reference_frame is not None
                 else int(dist_df["session_first_frame"].iloc[0]))
    colors = bout_type_colors or bout_type_color_dict
    to_s = lambda frame: (frame - ref_frame) / fps

    start_s = to_s(dist_df["in_frame"].iloc[0])
    end_s = to_s(dist_df["out_frame"].iloc[-1])

    first_bout_type = dist_df["bout_type"].iloc[0]
    for _, bout_rows in dist_df.groupby("bout_idx", sort=True):
        distance_seq = bout_rows["tile_distance"].to_numpy(dtype=float)
        t_start = to_s(bout_rows["in_frame"].iloc[0])
        t_end = to_s(bout_rows["out_frame"].iloc[-1])

        ax.plot(to_s(bout_rows["out_frame"].to_numpy()), distance_seq,
                color="tab:grey", linewidth=linewidth, zorder=1)

        if not plot_bout_types:
            continue

        # Exactly one bout type matches per bout, so this replaces the original's
        # loop over every type calling Bout.satisfy.
        b_type = bout_rows["bout_type"].iloc[0]
        color = colors.get(b_type)
        if color is None:
            continue
        ax.axvspan(t_start, t_end, alpha=0.2, facecolor=color, label=b_type)

        if b_type in TRAVERSE_BOUT_TYPES:
            ax.text(t_start, 0, f"Trav.#{int(bout_rows['traverse_number'].iloc[0])}",
                    color=color, fontweight="bold", ha="left", va="bottom", fontsize=TICK_SIZE)
            if reward_color:
                distance_reward_marker(ax, b_type, t_end, distance_seq, reward_color)

    if plot_bout_types and first_bout_type not in TRAVERSE_BOUT_TYPES:
        s_color = colors["H-H"] if first_bout_type == "H-H" else colors["O-O"]
        ax.text(start_s, 10, "Sorties", color=s_color, va="bottom", fontweight="bold",
                fontsize=TICK_SIZE)

    session_distance_plot_label(ax, start_s, end_s)
    return ax


def binned_step_counts(step_times_s, session_span_s, in_maze_end_s=np.inf, bw=3, tm=None):
    """
    Histogram a step-time point process into per-bin step counts.

    Binning happens here, at render time, rather than in ``gen_*``: the bin width and
    time limit differ per figure panel (3 s / 120 s for the Mask-D speed panel,
    300 s / 7200 s for the Mask-A one), so pre-binning would bake one panel's choice
    into the cache.

    Parameters
    ----------
    step_times_s : array_like
        Step-completion times in **seconds** of in-maze time, from
        :func:`~manhattan_maze.plot_data.get_step_times_data`.
    session_span_s : float
        Wall-clock session span in **seconds**, ``(last_frame - first_frame) / fps``.
        Caps the number of bins.
    in_maze_end_s : float, default numpy.inf
        Total sleep-thresholded in-maze time in **seconds**, used to clamp ``tm`` to
        the session end.  The default disables the clamp, reproducing
        :meth:`~manhattan_maze.trajectory.Session.get_binned_hist`, which never applied
        it -- the clamp belonged to ``plot_speed``.
    bw : float, default 3
        Bin width in **seconds**.
    tm : float or None, default None
        Maximum time to bin in **seconds**; None means ``in_maze_end_s``.

    Returns
    -------
    edges : np.ndarray
        Bin edges [seconds].
    counts : np.ndarray
        Number of steps completed in each bin.

    Notes
    -----
    The bin count deliberately mixes the two clocks exactly as the original
    ``get_binned_hist`` did -- ``min(session_span_s, tm) / bw``, where the first term is
    wall-clock and the second in-maze time -- so published panels keep their axis
    limits.
    """
    if tm is None:
        tm = in_maze_end_s
    tm = min(tm, in_maze_end_s)  # end at session end
    n_bins = int(np.min((session_span_s, tm)) / bw)
    bins = np.linspace(0, n_bins * bw, n_bins + 1, endpoint=True)
    counts, edges = np.histogram(np.asarray(step_times_s, dtype=float), bins)
    return edges, counts


def binned_step_rate(step_times_s, session_span_s, in_maze_end_s, bw=3, tm=None):
    """
    Histogram a step-time point process into a steps-per-second rate.

    Thin wrapper over :func:`binned_step_counts` dividing by the bin width.

    Parameters
    ----------
    step_times_s : array_like
        Step-completion times in **seconds** of in-maze time.
    session_span_s : float
        Wall-clock session span in **seconds**.
    in_maze_end_s : float
        Total sleep-thresholded in-maze time in **seconds**; clamps ``tm``.
    bw : float, default 3
        Bin width in **seconds**.
    tm : float or None, default None
        Maximum time to bin in **seconds**; None means ``in_maze_end_s``.

    Returns
    -------
    edges : np.ndarray
        Bin edges [seconds].
    rate : np.ndarray
        Steps per second in each bin.
    """
    edges, counts = binned_step_counts(step_times_s, session_span_s,
                                       in_maze_end_s=in_maze_end_s, bw=bw, tm=tm)
    return edges, counts / bw


def plot_speed_hist(ax, step_df, color, session_span_s, in_maze_end_s, bw=3, tm=None,
                    unit="tile", plot_hist=True, **kwargs):
    """
    Plot session speed (steps per second) over in-maze time.

    Render half of :meth:`~manhattan_maze.trajectory.Session.plot_speed`; consumes
    :func:`~manhattan_maze.plot_data.get_step_times_data` plus the two session scalars
    carried by :func:`~manhattan_maze.plot_data.get_session_manifest_data`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    step_df : pandas.DataFrame
        Table from :func:`~manhattan_maze.plot_data.get_step_times_data`.
    color : color spec
        Bar/line colour.
    session_span_s : float
        Wall-clock session span in **seconds**.
    in_maze_end_s : float
        Total sleep-thresholded in-maze time in **seconds**.
    bw : float, default 3
        Bin width in **seconds**.
    tm : float or None, default None
        Maximum time in **seconds**; None means the session end.
    unit : {"tile", "corridor"}, default "tile"
        Step unit, used only for the y-axis label.
    plot_hist : bool, default True
        Draw as a histogram (True) or a line through bin centres (False).
    **kwargs
        Forwarded to the matplotlib plotting call.

    Returns
    -------
    tuple or list
        Whatever ``ax.hist`` or ``ax.plot`` returned.
    """
    edges, rate = binned_step_rate(step_df["step_time_s"].to_numpy(dtype=float),
                                   session_span_s, in_maze_end_s, bw=bw, tm=tm)
    if plot_hist:
        hist = ax.hist(edges[:-1], edges, weights=rate, color=color, **kwargs)
    else:
        bin_centers = (edges[:-1] + edges[1:]) / 2
        hist = ax.plot(bin_centers, rate, color=color, **kwargs)

    ax.set_xlabel("Time in maze (s)", )
    ax.set_ylabel(f"Speed ({unit}s/s)", )
    return hist


def plot_example_rasters_from_data(ax, raster_dfs, cmap=plt.cm.tab10, y_increment=0.1, markersize=MARKER_SIZE):
    """
    Stack several sessions' reward rasters, one row per session.

    Array-based sibling of :func:`plot_example_rasters`, for ``plot_*.py`` scripts that
    load cached raster tables instead of holding live sessions.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    raster_dfs : sequence of pandas.DataFrame
        One :func:`~manhattan_maze.plot_data.get_reward_raster_data` table per session,
        in the order the rows should be stacked (row 1 at the bottom).
    cmap : matplotlib.colors.Colormap or sequence, default matplotlib.cm.tab10
        Per-session colours; a Colormap is sampled at integer indices.
    y_increment : float, default 0.1
        Vertical offset between the outbound and homebound sub-rows.
    markersize : float, default MARKER_SIZE
        Scatter marker size.
    """
    if isinstance(cmap, mpl.colors.Colormap):
        cmap = [cmap(i) for i in range(len(raster_dfs))]
    else:
        assert isinstance(cmap, (list, tuple)) and len(cmap) >= len(raster_dfs), "cmap must be a list of colors with length at least equal to the number of sessions"

    out_scatters, home_scatters = [], []
    for row, raster_df in enumerate(raster_dfs):
        out_s, home_s, end_line = plot_reward_raster(ax, raster_df, y_loc=row + 1, color=cmap[row],
                                                    markersize=markersize, y_increment=y_increment)
        out_scatters.append(out_s)
        home_scatters.append(home_s)

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0.3, top=len(raster_dfs) + 0.3)
    ax.set_yticks(np.arange(len(raster_dfs)) + 1)
    # merge the legend with the same name using handlertuples
    ax.legend(handles=[tuple(out_scatters), tuple(home_scatters), end_line],
              labels=["Out Reward", "Home Reward", "Session End"],
              handler_map={tuple: HandlerTuple(ndivide=None)},
              bbox_to_anchor=(0, 1), loc="lower left", fontsize=TICK_SIZE, ncol=3)

    ax.set_ylabel("Mouse")
    ax.set_xlabel("Time in maze (s)")
