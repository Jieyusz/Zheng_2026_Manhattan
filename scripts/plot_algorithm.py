"""
fig:algo -- candidate algorithms for few-shot spatial learning (``algo.pdf``).

Row 1 (A, B)  Mask D, Q-learning (self-play, "Mask D model comparison") vs Endotaxis
              (analytic one-pass step): A corridor error rate, B bottleneck choice;
              outbound | homebound in each.
Row 2 (C-E)   Endotaxis learning along a seeded memoryless random walk on Mask D
              ("Mask D random walk ..." keys, gen_endotaxis.py): C walk + goal signal,
              D learned map snapshots, E goal signal at the labelled corridors.
Rows 3-4 (F, G)  Error rate by distance to reward on Mask A (F corridor, G turn):
              Day-1 Mask A animals outbound | homebound ("Wildtype A ... error by position",
              gen_error_propagation.py), then model-free RL staircase and Endotaxis step
              (analytic, computed inline; shape illustrations, no x ticks). F omits the
              start corridor: a forced one-way dead end, 0 for every traverse.
"""
import numpy as np
import matplotlib.pyplot as plt

from manhattan_maze import plot_utils, utils, endotaxis, rl_model
from manhattan_maze import mask_d
from manhattan_maze.plot_curves import (plot_level_error_array, distance_scalar_mappable,
                                        add_distance_colorbar)
import config
config.set_plot_style()  # apply manuscript matplotlib style

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 5.5
DIRECTIONS = ["H-O", "O-H"]
DIR_TITLE = {"H-O": "Outbound", "O-H": "Homebound"}
ENDO_C, Q_C = "tab:green", "tab:orange"
XCAP = 10

# --- Row 2 (C-E) schematic geometry, in schematic units
H_CIRCLE_X = 1     # x of the horizontal-corridor node column
V_CIRCLE_X = 2     # x of the vertical-corridor node column
N_NODES = 9        # corridor nodes drawn per column
RADIUS = 0.2       # node-circle radius
Y_SCALE = 0.5      # vertical spacing between corridor nodes

# --- Error grid (F, G) inputs
EP_DIRECTIONS = [("H-O", "outbound"), ("O-H", "homebound")]
SMOOTH_WINDOW = 3  # moving-average window: small enough to keep the first-traverse
                   # (latent-learning) points, large enough to tame per-position noise
LINEWIDTH = config.LW_DATA  # per-position line width, shared across all error panels
Y_BOTTOM = -0.03   # small negative bottom margin so a learned curve at 0 clears the axis
Y_TOP = config.ERROR_RATE_YLIM
RL_MAX_TRAVERSE = 10  # model columns' x-axis cap (both resolve the path within ~9 traverses)
F_G_GAP = 0.01    # figure fraction between the F and G frames (clears F's bottom tick marks)

## data loading
figure_data_dict = utils.load_all_figure_data()

corridor_data = figure_data_dict["Wildtype A corridor error by position"]
hole_data = figure_data_dict["Wildtype A hole error by position"]
n_pos = corridor_data["n_pos"]
n_h = len(hole_data["H-O"])                       # decision holes (== n_pos - 1 = 9 for Mask A)
N = corridor_data["H-O"].shape[1]                 # traverse-axis width (shared by every column)

# Model predictions
corridor_staircase = rl_model.analytic_rl_staircase(n_pos - 1, N, dead_end_last=True)
turn_staircase = rl_model.analytic_rl_staircase(n_h, N)
endo_corridor = endotaxis.analytic_endotaxis_step(n_pos - 1, N, dead_end_last=True)
endo_turn = endotaxis.analytic_endotaxis_step(n_h, N)

# colour code for the error grid
sm = distance_scalar_mappable(n_pos)         # viridis colorbar (error grid)
cmap_pos = plt.get_cmap("viridis", n_h)      # per-position line colours, error grid


def plot_mean_line(ax, arr, color, **kw):
    """Plot the per-traverse mean +/- SE shade of a (n_seeds, L) array in ``color``."""
    return plot_utils.plot_array_data(ax, arr, stats_type="mean", plot_scatter=False,
                                      plot_shade=True, line_color=color, linewidth=config.LW_DATA, **kw)


def plot_flat_line(ax, vec, color, **kw):
    """Draw a deterministic analytic curve ``vec`` (SE=0) on the same x-axis as ``plot_mean_line``."""
    return plot_mean_line(ax, np.tile(vec, (2, 1)), color, **kw)


def positions_from_matrix(matrix):
    """Distance-matrix rows (reward row 0 dropped) as a plot_level_error_array dict."""
    return {k: matrix[k + 1][None, :] for k in range(matrix.shape[0] - 1)}


def staircase_dict(stair):
    """A model-prediction matrix (reward row already dropped) as a plot_level_error_array dict."""
    return {k: stair[k][None, :] for k in range(stair.shape[0])}


FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
# Rows (inches): model comparison | endotaxis schematic | error-grid group-header strip | error grid
outer = FIG.add_gridspec(4, 1, height_ratios=[1.5, 2, 0.1, 1.95], hspace=0.0)

# Row 1 (A, B): Mask-D corridor error (A) + bottleneck choice (B), Q-learning vs Endotaxis.
# Q-learning (orange) is the self-play simulation ("Mask D model comparison",
# gen_maskd_model_comparison.py). Endotaxis (green) is the parameter-free analytic one-pass
# step, computed inline (its map is learned in a single exploratory pass, so there is no
# biclique-rate dependence to simulate). x capped at XCAP traverses.
comp = figure_data_dict["Mask D model comparison"]
meta = comp["meta"]
L, BN = meta["L"], meta["BN_SIZE"]
gs_cmp = outer[0].subgridspec(1, 4, wspace=0.05)
ax_cmp = [FIG.add_subplot(gs_cmp[0])]                         # A corridor error, outbound
ax_cmp.append(FIG.add_subplot(gs_cmp[1], sharey=ax_cmp[0]))   # A corridor error, homebound
ax_cmp.append(FIG.add_subplot(gs_cmp[2]))                     # B bottleneck choice, outbound
ax_cmp.append(FIG.add_subplot(gs_cmp[3], sharey=ax_cmp[2]))   # B bottleneck choice, homebound

for j, d in enumerate(DIRECTIONS):
    comp_d, e_half = comp[d], meta["e_half"][d]
    # Endotaxis analytic step: beta=0.5 chance anchor -> perfect from traverse 2 (map learned in
    # one pass). Bottleneck: the per-journey walker null (same estimator as the mice and the
    # Q-learning rollouts, ~0.30) -> 1.0.
    ax_b = ax_cmp[j + 2]
    bn_null = plot_utils.plot_bottleneck_chance_line(
        ax_b, figure_data_dict["masks"]["D"], "outbound" if d == "H-O" else "homebound")
    endo_err = np.concatenate([[e_half], np.zeros(L - 1)])
    endo_bn = np.concatenate([[bn_null], np.ones(BN - 1)])

    ax_e = ax_cmp[j]
    _, _, hq, _ = plot_mean_line(ax_e, comp_d["q_err"], Q_C, ylim=config.ERROR_RATE_YLIM)
    _, _, he, _ = plot_flat_line(ax_e, endo_err, ENDO_C, ylim=config.ERROR_RATE_YLIM)
    # Black: e_half is the null both agents start from, not a property of either.
    plot_utils.plot_chance_line(ax_e, e_half)
    ax_e.set(xlabel="Traverse #", ylabel="Corridor error rate" if j == 0 else "")
    ax_e.set_xlim(0.5, XCAP + 0.5)
    plot_utils.add_panel_title(ax_e, DIR_TITLE[d], fontsize=plot_utils.TICK_SIZE)

    plot_mean_line(ax_b, comp_d["q_bn"][:, :BN], Q_C, ylim=1.05)
    plot_flat_line(ax_b, endo_bn, ENDO_C, ylim=1.05)
    # per-journey readout -> indexed by reward, like the mouse panels (fig:maskd G,H)
    ax_b.set(xlabel="Reward #", ylabel="Choice of bottleneck" if j == 0 else "")
    ax_b.set_ylim(0, 1.05)
    ax_b.set_xlim(0.5, BN + 0.5)
    plot_utils.add_panel_title(ax_b, DIR_TITLE[d], fontsize=plot_utils.TICK_SIZE)

# Shared y within each metric pair -> hide the inner panels' y-tick labels (frees panel width).
ax_cmp[1].tick_params(labelleft=False)
ax_cmp[3].tick_params(labelleft=False)
ax_cmp[0].legend([hq, he], ["Q-learning", "Endotaxis"], loc="upper right",
                 fontsize=plot_utils.TICK_SIZE, handlelength=1.2, borderpad=0.3, labelspacing=0.3)

# Row 2 (C-E): Mask-D endotaxis learning along a seeded memoryless random walk (one outbound +
# one homebound journey, sorties included, with the beta=0.5 expected lengths; gen_endotaxis.py)
# on the outskirt-removed corridor space (docs/data_contracts.md §12). C walk + goal signal,
# D learned goal-signal graph (newly added edges in red) at three snapshots -- the last Home
# visit before the first Out arrival, the first Out arrival (reward), the return Home --
# E matching goal-signal profiles over the labelled corridors.
gs_row = outer[1].subgridspec(1, 6, width_ratios=[0.8, 0.15, 0.4, 0.4, 0.4, 0.8], wspace=0.15)
axes_walk = [FIG.add_subplot(gs_row[i]) for i in range(2)]
seq = figure_data_dict["Mask D random walk corridor seq"]
signal = figure_data_dict["Mask D random walk learned signal Out"]
endotaxis.draw_walk(axes_walk, seq, signal, end_time=len(seq), end_corr=max(seq))
plot_utils.add_panel_title(axes_walk[0], "Mask D", color=plot_utils.mask_colors["D"])

adj = figure_data_dict["Mask D random walk learned adjacency Out"]
# snapshot steps for the learned-map panels
min_indices = np.where(seq == min(seq))[0]  # Home
max_indices = np.where(seq == max(seq))[0]  # Out
step_indices = [min_indices[-2], max_indices[0], min_indices[-1]]
axes_adj = [FIG.add_subplot(gs_row[i + 2]) for i in range(len(step_indices))]
snapshot_colors = [plot_utils.bout_type_color_dict["H-O"], plot_utils.bout_type_color_dict["O-O"],
                   plot_utils.bout_type_color_dict["O-H"]]
for step_idx, color in zip(step_indices, snapshot_colors):
    axes_walk[0].axhline(step_idx, color=color, linewidth=config.LW_HAIRLINE, linestyle="--",
                         zorder=config.Z_MARKER)
for ax in axes_walk:
    ax.set_ylim(top=0, bottom=len(seq) - 1 + 1.5)  # one step past the last row so its markers are not cut; step 0 stays at the top edge

# goal signals on the right
gs_goal = gs_row[-1].subgridspec(len(step_indices), 1)
axes_goal = [FIG.add_subplot(gs_goal[i]) for i in range(len(step_indices))]
goal_color, control_colors = config.bottleneck_transition_colors()
corridor_order = list(mask_d.MaskDSpec().plot_corridor_order)
spec = next(s for s in config.bottleneck_transition_specs() if s["outbound"])
control_pos = [corridor_order.index(c) for c in spec["controls"]]
start_pos = corridor_order.index(spec["start"])
goal_pos = corridor_order.index(spec["goal"])
signal_positions = control_pos + [start_pos, goal_pos]  # display positions [0, 2, 4, 6, 7, 8]
goal_cmap = plt.cm.PiYG.reversed()  # match config PiYG palette: high signal -> goal magenta
first_mat = np.zeros_like(adj[0])
for k, step_idx in enumerate(step_indices):
    sub_signal = signal[step_idx]
    plot_utils.plot_circle_with_signal_values(axes_adj[k], sub_signal, radius=RADIUS, H_circle_x=H_CIRCLE_X,
                                              n_nodes=N_NODES, V_circle_x=V_CIRCLE_X, y_scale=Y_SCALE)
    added_adj = adj[step_idx] - first_mat
    plot_utils.plot_edges_based_on_adj_mat(axes_adj[k], first_mat, edge_color="tab:gray", linewidth=config.LW_DATA,
                                           H_circle_x=H_CIRCLE_X, n_nodes=N_NODES, V_circle_x=V_CIRCLE_X,
                                           y_scale=Y_SCALE)
    plot_utils.plot_edges_based_on_adj_mat(axes_adj[k], added_adj, edge_color="red", linewidth=config.LW_EMPHASIS,
                                           H_circle_x=H_CIRCLE_X, n_nodes=N_NODES, V_circle_x=V_CIRCLE_X,
                                           y_scale=Y_SCALE)
    first_mat = adj[step_idx]
    plot_utils.add_panel_title(axes_adj[k], f"t={step_idx}", color=snapshot_colors[k])
    axes_adj[k].axis("off")
    axes_adj[k].set_aspect("equal", adjustable="box")
    axes_adj[k].set_ylim([0, N_NODES * Y_SCALE])  # hide unrelated corridors

    # goal signal at the labelled corridors
    goal_signal = sub_signal[signal_positions]
    xs = np.arange(len(goal_signal)) + 1
    signal_colors = plot_utils.get_normalized_color_seq(goal_signal, goal_cmap)
    axes_goal[k].scatter(xs, goal_signal, color=signal_colors, zorder=config.Z_MARKER, s=config.MS_AREA_LARGE)
    axes_goal[k].text(0.5, 0.99, f"t={step_idx}", ha="center", va="top",
                      transform=axes_goal[k].transAxes,
                      color=snapshot_colors[k], fontsize=plot_utils.FONT_SIZE)
    axes_goal[k].set_xlabel("")
    axes_goal[k].set_xticks([])
    axes_goal[k].set_ylabel("")
    if k < 2:
        axes_goal[k].xaxis.set_visible(False)
        axes_goal[k].plot(xs, goal_signal, color="black", linewidth=config.LW_DATA)
    else:  # last snapshot: arrows from the start corridor to its neighbours
        arrow_coordinates = [(j + 1, goal_signal[j]) for j in range(len(goal_signal))]
        arrow_origin = arrow_coordinates[len(control_pos)]
        arrows = [dict(x=arrow_origin[0], y=arrow_origin[1], dx=arrow_coordinates[j][0] - arrow_origin[0],
                       dy=arrow_coordinates[j][1] - arrow_origin[1], color=control_colors[j], w=0.1, zorder=5)
                  for j in range(len(control_colors))]
        arrows.append(dict(x=arrow_origin[0], y=arrow_origin[1], dx=arrow_coordinates[-1][0] - arrow_origin[0],
                           dy=arrow_coordinates[-1][1] - arrow_origin[1], color=goal_color, w=0.1, zorder=5))
        for arrow in arrows:
            plot_utils.draw_arrow(axes_goal[k], **arrow)

# Mask-D specific formatting
endotaxis.format_d_corridor_order_ticks(axes_walk[0])
transitions = [(start_pos, t) for t in control_pos + [goal_pos]]
plot_utils.add_biclique_arrows(axes_adj[-1], y_scale=Y_SCALE, transitions=transitions,
                               transition_colors=list(control_colors) + [goal_color],
                               arrow_width=0.04, head_width=0.22, head_length=0.18)
# one tick per labeled corridor, colored to match it (controls, then start + goal)
label_colors = list(control_colors) + [goal_color, goal_color]
axes_goal[-1].set_xticks(range(1, len(signal_positions) + 1))
axes_goal[-1].set_xlabel("Labeled corridors")
for tick_label, color in zip(axes_goal[-1].get_xticklabels(), label_colors):
    tick_label.set_color(color)
# corridor numbers on the last map snapshot, matching the E ticks
for label, x, y, color in [(1, H_CIRCLE_X - 0.5, 4.2, control_colors[0]),
                           (2, H_CIRCLE_X - 0.5, 3.7, control_colors[1]),
                           (3, H_CIRCLE_X - 0.5, 3.2, control_colors[2]),
                           (4, H_CIRCLE_X - 0.5, 2.7, control_colors[3]),
                           (5, V_CIRCLE_X + 0.4, 2.7, goal_color),
                           (6, H_CIRCLE_X - 0.5, 2.2, goal_color)]:
    axes_adj[-1].text(x, y, label, color=color, fontsize=plot_utils.TICK_SIZE)

ax_header_strip = FIG.add_subplot(outer[2])
ax_header_strip.set_axis_off()

# Rows 3-4 (F corridor / G turn): Day-1 Mask A animals first, then the models.
# Columns: [row-label strip | animal outbound | animal homebound | spacer | Q-learning (model-free RL) | Endotaxis | gap | cbar]
# The left strip lives only in this grid, so rows 1-2 keep the full figure width.
gs = outer[3].subgridspec(2, 8, width_ratios=[0.05, 1, 1, 0.06, 1, 1, 0.04, 0.05], hspace=0.0, wspace=0.01)
ax_label_strips = []
for r in range(2):
    ax_label_strips.append(FIG.add_subplot(gs[r, 0]))
    ax_label_strips[-1].set_axis_off()
    FIG.add_subplot(gs[r, 3]).set_axis_off()
ax0 = FIG.add_subplot(gs[0, 1])                         # animal outbound
ax_rl = FIG.add_subplot(gs[0, 4])                       # model-free RL top: independent x
ax_A = [ax0,
        FIG.add_subplot(gs[0, 2], sharex=ax0),
        ax_rl,
        FIG.add_subplot(gs[0, 5], sharex=ax_rl)]         # endotaxis shares the model x-axis
ax_B = [FIG.add_subplot(gs[1, 1], sharex=ax0),
        FIG.add_subplot(gs[1, 2], sharex=ax0),
        FIG.add_subplot(gs[1, 4], sharex=ax_rl),
        FIG.add_subplot(gs[1, 5], sharex=ax_A[3])]
cax = FIG.add_subplot(gs[:, 7])  # single shared viridis colorbar, far right

# F - corridor error rate by POSITION. The far row (start corridor, a forced dead end that is
# 0 for every traverse in animals and models alike) is dropped as uninformative.
for c, (dcode, dname) in enumerate(EP_DIRECTIONS):
    plot_level_error_array(ax_A[c], positions_from_matrix(corridor_data[dcode][:-1]),
                           cmap=cmap_pos, n_colors=n_h, chance_level=0.5, smooth_window=SMOOTH_WINDOW,
                           linewidth=LINEWIDTH, ylim=Y_TOP, xlabel="",
                           ylabel="Error rate" if c == 0 else "")
for ax, stair in [(ax_A[2], corridor_staircase), (ax_A[3], endo_corridor)]:
    plot_level_error_array(ax, staircase_dict(stair[:-1]), cmap=cmap_pos, n_colors=n_h,
                           chance_level=0.5, linewidth=LINEWIDTH, ylim=Y_TOP, xlabel="", ylabel="")

# G - per-hole first-decision turn error rate (0.5 chance line kept).
for c, (dcode, dname) in enumerate(EP_DIRECTIONS):
    plot_level_error_array(ax_B[c], {k: arr for k, arr in enumerate(hole_data[dcode])},
                           cmap=cmap_pos, chance_level=0.5, smooth_window=SMOOTH_WINDOW,
                           linewidth=LINEWIDTH, ylim=Y_TOP, xlabel="",
                           ylabel="Error rate" if c == 0 else "")
for ax, stair in [(ax_B[2], turn_staircase), (ax_B[3], endo_turn)]:
    plot_level_error_array(ax, staircase_dict(stair), cmap=cmap_pos, chance_level=0.5,
                           linewidth=LINEWIDTH, ylim=Y_TOP, xlabel="", ylabel="")

for ax in ax_A + ax_B:
    ax.set_ylim(bottom=Y_BOTTOM)

ax_rl.set_xlim(ax0.get_xlim()[0], RL_MAX_TRAVERSE + 0.5)

# Column direction titles
for c, (_, dname) in enumerate(EP_DIRECTIONS):
    plot_utils.add_panel_title(ax_A[c], dname.capitalize(), fontsize=plot_utils.TICK_SIZE)
for c in (2, 3):
    plot_utils.add_panel_title(ax_A[c], "Outbound/Homebound", fontsize=plot_utils.TICK_SIZE)

# Shared traverse x-axis:
for ax in ax_A:
    ax.tick_params(labelbottom=False)
for ax in ax_B:
    ax.set_xlabel("Traverse #")
for ax in (ax_A[1], ax_A[2], ax_A[3], ax_B[1], ax_B[2], ax_B[3]):   # all reuse the animal-outbound y axis
    ax.tick_params(labelleft=False)
# Model columns illustrate curve SHAPE only: drop their x ticks (shared x -> applies to all four).
ax_rl.set_xticks([])

add_distance_colorbar(FIG, None, sm, n_pos, cax=cax,
                      ticklocation="right", show_ticklabels=True, label="Distance to reward")

# Show every curve in full: F/G share one visible y scale, so raise one common top (bottom stays Y_BOTTOM).
plot_utils.raise_ylim_to_data(ax_A + ax_B)
# E goal-signal markers sit on both y edges (log signal, no 0 anchor): pad both ends.
for ax in axes_goal:
    plot_utils.pad_to_markers(ax, "y")

# Run the constrained-layout solver now so every get_position() below returns FINAL geometry.
FIG.draw_without_rendering()

# Tighten the F-G gap. Constrained layout pads every row boundary by the figure-wide h_pad
# (+ the spanning colorbar's margins); lowering that globally crowds rows A-E, so instead freeze
# the solved layout and grow both error rows into the gap, keeping the grid's outer edges.
_f_y0, _g_y1 = ax_A[0].get_position().y0, ax_B[0].get_position().y1
_grow = max(0.2 * ((_f_y0 - _g_y1) - F_G_GAP), 0.0)
FIG.set_layout_engine("none")
for ax in ax_A:
    p = ax.get_position()
    ax.set_position([p.x0, p.y0 - _grow, p.width, p.height + _grow])
for ax in ax_B:
    p = ax.get_position()
    ax.set_position([p.x0, p.y0, p.width, p.height + _grow])


def _group_center(axes):
    """Return the figure-fraction x-center spanning a group of ``axes`` (for centered headers)."""
    boxes = [ax.get_position() for ax in axes]
    return 0.5 * (min(b.x0 for b in boxes) + max(b.x1 for b in boxes))


# Bold group headers for the error grid, centred in the strip between row 2 and the grid.
strip_pos = ax_header_strip.get_position()
header_y = 0.5 * (strip_pos.y0 + strip_pos.y1)
for header_axes, header in [(ax_A[:2], "Day 1 Mask A"), ([ax_A[2]], "Q-learning"), ([ax_A[3]], "Endotaxis")]:
    FIG.text(_group_center(header_axes), header_y, header,
             ha="center", va="center", fontweight="bold", fontsize=plot_utils.FONT_SIZE)
# Rotated row-group headers in the reserved far-left strip, one per error row.
row_x = ax_label_strips[0].get_position().x0
for row_axes, row_label in [(ax_A, "Corridor"), (ax_B, "Turn")]:
    pos = row_axes[0].get_position()
    FIG.text(row_x, 0.5 * (pos.y0 + pos.y1), row_label, rotation=90,
             ha="center", va="center", fontsize=plot_utils.FONT_SIZE)
# Shared goal-signal ylabel for the row-2 schematic, centred on the three E axes.
g_top, g_bot = axes_goal[0].get_position(), axes_goal[-1].get_position()
FIG.text(g_top.x0 - 0.075, 0.5 * (g_top.y1 + g_bot.y0), "Goal signal (log)",
         va="center", rotation=90, fontsize=plot_utils.FONT_SIZE)

# add labels
plot_utils.add_letter_labels(FIG, [(0.00, 0.99), (0.49, 0.99), (0.02, 0.73), (0.38, 0.73),
                                   (0.77, 0.73), (0.00, 0.36), (0.00, 0.20)])

config.save_figure(FIG, "algo.pdf", save_path)
