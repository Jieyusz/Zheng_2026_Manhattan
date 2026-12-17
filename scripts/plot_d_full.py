from manhattan_maze import plot_utils, random_walk, utils
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

import config
from manhattan_maze import mask_d
config.set_plot_style()

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 5.5
n_roundtrips=15 # minimum number of roundtrips to be included in figure 2, default 15

## data loading (eventually will use the same for all files);
figure_data_dict = utils.load_all_figure_data()

FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(4, 1, height_ratios=[1, 1.2, 1.2, 1.2], hspace=0)
gs00 = gs0[0].subgridspec(1, 7, width_ratios=[0.1, 1.2, 2, 2, 2, 2, 2], wspace=0)
ax_a1 = FIG.add_subplot(gs00[0]) # p[lot the colorbar
plot_utils.plot_illustrative_cbar(ax_a1)
ax_a2 = FIG.add_subplot(gs00[1])
plot_utils.plot_schematic_d_graph(ax_a2, path_linewidth=config.LW_DATA)
# Panel A right: top view of Mask D
ax_a3 = FIG.add_subplot(gs00[2])
figure_data_dict["masks"]["D"].plot_with_shortest_path(ax_a3, maskd_bottleneck=True, plot_ho=True)

# Panel B: plot the traverse examples.
d_example_meta = figure_data_dict["Mask D example bout meta"]
d_example_meta = d_example_meta[d_example_meta.example == config.MASK_D_EXAMPLE_ID]
example_traverses = d_example_meta[d_example_meta.traverse_idx.isin(config.EXAMPLE_TRAVERSE_INDICES)]
axes_b = [FIG.add_subplot(gs00[i+3]) for i in range(4)]
for ax, (tr_idx, path_df) in zip(axes_b, utils.iter_example_bout_paths(
        figure_data_dict["Mask D example bout steps"], example_traverses,
        label_column="traverse_idx")):
    plot_utils.plot_bout_path(ax, path_df, figure_data_dict["masks"]["D"], plot_colorbar=False,
                              plot_duration=True, plot_symbol=True,
                              marker_color=plt.cm.tab10(5), title="",
                              draw_bottleneck=True)
    plot_utils.add_panel_title(ax, f"{utils.to_traverse_number(tr_idx)}")

# row 2: plot traverse metrics
gs10 = gs0[1].subgridspec(1, 2, hspace=0.05, width_ratios=[1, 1])
axes_c = [FIG.add_subplot(gs10[i]) for i in range(2)]
# plot traverse durations
duration_array = figure_data_dict["Wildtype D duration"]
corridor_error_array = figure_data_dict["Wildtype D corridor error rate"]
tile_error_array = figure_data_dict["Wildtype D tile error rate"]
out2, home2, _, se2 = plot_utils.plot_array_data(axes_c[0], duration_array, stats_type="mean", scatter_colors=["tab:grey"], line_color="tab:grey",
                                                 plot_shade=True, connect_scatters=True, xlabel="Traverse #",
                                                 ylabel="Duration (s)", ylim=250)
# add legends
axes_c[0].legend([out2, home2, se2], ["Outbound", "Homebound", "SE"],
                 handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right", bbox_to_anchor=(1, 1), fontsize=plot_utils.TICK_SIZE)

tile_color = "tab:red"
corridor_color = "tab:grey"
c_out, c_home, _, _ = plot_utils.plot_array_data(axes_c[1], corridor_error_array, stats_type="mean", markersize=config.MS_AREA_DEFAULT,
                                                 scatter_colors=[corridor_color], line_color=corridor_color,
                                                 plot_shade=True, connect_scatters=True, shade_alpha=1,
                                                 ylabel="Error rate", ylim=config.ERROR_RATE_YLIM, xlabel="Traverse #")
tile_out, tile_home, _, _ = plot_utils.plot_array_data(axes_c[1], tile_error_array, stats_type="mean", markersize=config.MS_AREA_DEFAULT,
                                                       scatter_colors=[tile_color], line_color=tile_color,bar_displacement=0.1,
                                                       plot_shade=True, connect_scatters=True, shade_alpha=1,
                                                       xlabel="Traverse #", ylabel="Graph error rate")
axes_c[1].legend(handles=[(c_out, c_home), (tile_out, tile_home)], labels=["Corridor", "Tile"],
                 handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right", fontsize=plot_utils.TICK_SIZE)
for _unit, _color in (("corridor", corridor_color), ("tile", tile_color)):
    plot_utils.plot_chance_line(
        axes_c[1], random_walk.walker_error_rate(figure_data_dict["masks"]["D"], unit=_unit),
        color=_color)

# Row 4: bottleneck transition choice ratios (G, H)
goal_color, control_colors = config.bottleneck_transition_colors()
corridor_order = list(mask_d.MaskDSpec().plot_corridor_order)  # raw corridor -> display position
matrices = figure_data_dict["Wildtype D corridor transition matrices"]
adjacency = figure_data_dict.get("Wildtype D corridor adjacency")  # backdrop graph; None -> nodes+arrows only
transition_specs = config.bottleneck_transition_specs()
mask_d_graph = figure_data_dict["masks"]["D"]

gs30 = gs0[3].subgridspec(1, 2 * len(transition_specs),
                          width_ratios=[0.8, 2] * len(transition_specs), wspace=0)

for k, spec in enumerate(transition_specs):
    # map the spec's raw corridor indices to display positions (shared by schematic + data)
    start_pos = corridor_order.index(spec["start"])
    goal_pos = corridor_order.index(spec["goal"])
    control_pos = [corridor_order.index(c) for c in spec["controls"]]
    # schematic of the contrast (arrows from start to goal/controls)
    ax_schem = FIG.add_subplot(gs30[2 * k])
    plot_utils.plot_corridor_transition_schematic(ax_schem, start_pos, goal_pos, control_pos,
                                                  goal_color, control_colors, adj=adjacency,
                                                  column_colors=("tab:blue", "tab:orange"), outbound=spec["outbound"],
                                                  plot_direction_arrows=True, grey_uninvolved_nodes=True,
                                                  red_outline_orange=True)
    ax_schem.text(0.5, 0, spec["label"], ha="center", va="top", fontsize=plot_utils.TICK_SIZE, transform=ax_schem.transAxes)
    # per-journey choice ratio among all 5 gateway arms (goal + 4 controls), renormalized
    # to sum to 1 per slice. Null = memoryless walker's expected per-journey ratio
    # (sec:bottleneck_null), not 1/5: the last gateway exit of a journey is forced.
    ax_trans = FIG.add_subplot(gs30[2 * k + 1])
    node_set = (start_pos, goal_pos, control_pos)
    transition_to_node_dict = utils.renormalize_choice_among_arms(
        utils.select_d_transition_dict(matrices, start_pos, [goal_pos] + control_pos))
    plot_utils.plot_aggregated_choice_ratios(ax_trans, transition_to_node_dict, node_set,
                                             goal_color, control_colors, linewidth=config.LW_DATA,
                                             mask=mask_d_graph, annotate_random=True,
                                             xlabel=None, ylabel=None,
                                             start_idx=0 if spec["outbound"] else 1)
    ax_trans.set_xlabel(f"{spec['label']} rewards", fontsize=plot_utils.TICK_SIZE)

# Row 3: traverse similarity (E: example animal's three Jaccard matrices, F: per-animal means)
gs40 = gs0[2].subgridspec(1, 5, wspace=0.01, width_ratios=[1, 1, 1, 0.1, 1.2])
d_similarity_list = figure_data_dict["Wildtype D similarity matrices"]
axes_mat = [FIG.add_subplot(gs40[j]) for j in range(4)]
j_oo, j_hh, j_oh_prime = utils.select_similarity_example(d_similarity_list)
plot_utils.plot_maskd_similarity_matrix(axes_mat, j_oo=j_oo, j_hh=j_hh, j_oh_prime=j_oh_prime,
                                        labels=list(config.SIMILARITY_LATEX.values()),
                                        axis_labels=config.TRAVERSE_LATEX,
                                        cmap=plt.cm.plasma, plot_colorbar=True)

ax_sim = FIG.add_subplot(gs40[-1])
avg_sims = np.array(figure_data_dict["Wildtype D average traverse similarity"])
complete = np.flatnonzero(~np.isnan(avg_sims).any(axis=1))  # original session rows -> animal colours
avg_sims = avg_sims[complete]
avg_sims_dict = {label: avg_sims[:, i] for i, label in enumerate(config.SIMILARITY_LATEX)}
# colour each animal by its ORIGINAL row (tab10(k)), as the off-diagonal curves in fig:maskd_supp G
for row, k in zip(avg_sims, complete):
    ax_sim.plot(range(avg_sims.shape[1]), row, color=plt.cm.tab10(k), alpha=0.8, linewidth=config.LW_HAIRLINE)
    ax_sim.scatter(range(avg_sims.shape[1]), row, color=plt.cm.tab10(k), alpha=0.8, s=config.MS_AREA_SMALL)
friedman_results = utils.friedman_with_pairwise_wilcoxon(avg_sims_dict)
# Omnibus only.  With n = 5 the two-sided Wilcoxon signed-rank p cannot fall below
# 2/2**5 = 0.0625, so every pairwise bracket reads "ns" no matter how consistent the
# animals are -- here all 5 order the groups identically.  Annotating them would report
# the design's resolution limit as a null result; the Friedman goes in the caption.
plot_utils.plot_group_scatter_box_comparison(ax_sim, avg_sims_dict, friedman_results,
                                             colordict={label: "black" for label in config.SIMILARITY_LATEX},
                                             ylabel="Mean similarity", plot_ns=True, plot_scatter=False,
                                             plot_pairwise=False, upper_y=0.45)  # Friedman mark (0.9 axes) clears the null
# chance level: memoryless walker's mean traverse similarity. One black line: the three nulls
# coincide (reversal symmetry), so colour-matched copies would overlap.
walker_null = float(np.mean(figure_data_dict["Wildtype D traverse similarity walker null"]))
plot_utils.plot_chance_line(ax_sim, walker_null)
ax_sim.text(1.0, walker_null, f"{walker_null:.2f}", transform=ax_sim.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=plot_utils.TICK_SIZE)
ax_sim.set_xticklabels(list(config.SIMILARITY_LATEX.values()))
ax_sim.tick_params(axis="x", rotation=45)

# add labels
plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.34, 0.99), (0.01, 0.79),
                                   (0.50, 0.79), (0.01, 0.52), (0.75, 0.52),
                                   (0.01, 0.28), (0.51, 0.28)])

# Show every mean and error bar in full: only the top moves, the bottom stays at 0.
plot_utils.raise_ylim_to_data([axes_c[0]])
config.save_figure(FIG, "maskd.pdf", save_path)
