from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt
import numpy as np
# add arg parser for saving figure path
import config
config.set_plot_style()  # apply manuscript matplotlib style
save_path = config.parse_save_path()
fig_width = 5
fig_height = 6.4

## data loading (eventually will use the same for all files);
figure_data_dict = utils.load_all_figure_data()
interval_array = figure_data_dict["Wildtype D reward intervals"]
n_all_d_animals = interval_array.shape[0]
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(5, 1, height_ratios=[0.8, 1, 1, 1, 0.75], hspace=0.05)
# Row 1: raster of rewards
gs00 = gs0[0].subgridspec(1, 1)
ax_a = FIG.add_subplot(gs00[0])
example_meta = figure_data_dict["Mask D example bout meta"]
example_manifest = figure_data_dict["Mask D example manifest"]
all_colors = [plt.cm.tab10(i) for i in range(n_all_d_animals)]
plot_utils.plot_example_rasters_from_data(
    ax_a, [example_meta[example_meta.example == k] for k in example_manifest["example"]],
    cmap=all_colors[-3:], y_increment=0.13, markersize=config.MS_AREA_RASTER)

gs10 = gs0[1].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.05)
# plot supplementary: reward intervals and traverse speed
ax_b = FIG.add_subplot(gs10[0])

out1, home1, _, se1 = plot_utils.plot_array_data(ax_b, interval_array, stats_type="mean", scatter_colors=[plot_utils.mask_colors["D"]],
                                                 line_color= plot_utils.mask_colors["D"],
                                                  plot_shade=True, connect_scatters=True, ylim=40*60)
plot_utils.plot_phase_lines(ax_b, [2.5, 20.5])
ax_b.legend(loc="upper right", bbox_to_anchor=(1, 1), fontsize=plot_utils.TICK_SIZE)
# add n sorties
ax_c = FIG.add_subplot(gs10[1])
sortie_array = figure_data_dict["Wildtype D sortie counts"]
plot_utils.plot_array_data(ax_c, sortie_array, stats_type="mean", scatter_colors=[plot_utils.mask_colors["D"]],
                           line_color=plot_utils.mask_colors["D"], plot_shade=True, connect_scatters=True,
                           ylabel="Sorties", ylim=60)
ax_c.legend(loc="upper right", bbox_to_anchor=(1, 1), fontsize=plot_utils.TICK_SIZE)

# Add traverse speed
gs20 = gs0[2].subgridspec(1, 3, width_ratios=[2, 2, 1.5], wspace=0.05)
# add individual mouse speed
ax_d = FIG.add_subplot(gs20[0])
# example of individual
example_tiles = figure_data_dict["Mask D example tile steps"]
speed_row = example_manifest[example_manifest.example == config.MASK_D_EXAMPLE_ID].iloc[0]
plot_utils.plot_speed_hist(
    ax_d, utils.derive_step_times(example_tiles[example_tiles.example == config.MASK_D_EXAMPLE_ID],
                                 speed_row.fps),
    all_colors[-3:][config.MASK_D_EXAMPLE_ID],
    session_span_s=speed_row.session_span_s, in_maze_end_s=speed_row.in_maze_end_s,
    bw=3 * 60, tm=None) # same example animal as panel H and fig:maskd B

ax_e = FIG.add_subplot(gs20[1])
speed_array = figure_data_dict["Wildtype D speed"]
plot_utils.plot_array_data(ax_e, speed_array, stats_type="mean", scatter_colors=[plot_utils.mask_colors["D"]], line_color=plot_utils.mask_colors["D"],
                           plot_shade=True, connect_scatters=True, xlabel="Traverse #",
                           ylabel="Speed (tiles/s)", ylim=3)

# First-journey bottleneck timing
ax_time = FIG.add_subplot(gs20[2])
timing = figure_data_dict["Wildtype D first journey timing"]
valid = ~np.isnan(timing).any(axis=1)
point_colors = [all_colors[i] for i in np.flatnonzero(valid)]
ax_time.scatter(timing[valid, 0], timing[valid, 1], color=point_colors, s=config.MS_AREA_LARGE, )
ax_time.set_xlabel("Time to bottleneck (s)", fontsize=plot_utils.TICK_SIZE)
ax_time.set_ylabel("Bottleneck to reward (s)", fontsize=plot_utils.TICK_SIZE)

# Row 4 (G): mean similarity vs distance off the diagonal, one line per animal (colours = fig:maskd F)
gs30 = gs0[3].subgridspec(1, 3)
axes_off_diagonal = [FIG.add_subplot(gs30[j]) for j in range(3)]
for k, mats in enumerate(figure_data_dict["Wildtype D similarity matrices"]):
    for j, mat in enumerate(mats):
        if mat is not None:
            axes_off_diagonal[j].plot(utils.get_mat_mean_diagonal(mat), color=plt.cm.tab10(k),
                                      linewidth=config.LW_DATA)
walker_similarity = figure_data_dict["Wildtype D traverse similarity walker null"]
for j, (ax, mat_type, null) in enumerate(zip(axes_off_diagonal, config.SIMILARITY_LATEX.values(),
                                             walker_similarity)):
    plot_utils.add_panel_title(ax, mat_type, fontsize=plot_utils.FONT_SIZE)
    # chance level: memoryless walker's mean traverse similarity
    plot_utils.plot_chance_line(ax, null)
    ax.text(1.0, null, f"{null:.2f}", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=plot_utils.TICK_SIZE)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("k-th off diagonal")
    if j == 0:
        ax.set_ylabel("Mean similarity")
    else:
        ax.yaxis.set_visible(False)

# Row 5 (H): temporally adjacent traverses of the example animal
gs40 = gs0[4].subgridspec(1, 7, width_ratios=[0.1, 3, 3, 3, 3, 3, 3], wspace=0.1)
axes_h = [FIG.add_subplot(gs40[i]) for i in range(7)]
motif_meta = example_meta[(example_meta.example == config.MASK_D_EXAMPLE_ID)
                          & example_meta.traverse_idx.isin(config.MASK_D_MOTIF_TRAVERSES)]
for ax, (tr_idx, path_df) in zip(axes_h[1:], utils.iter_example_bout_paths(
        figure_data_dict["Mask D example bout steps"], motif_meta, label_column="traverse_idx")):
    plot_utils.plot_bout_path(ax, path_df, figure_data_dict["masks"]["D"], plot_colorbar=False,
                              plot_symbol=True,
                              marker_color=all_colors[-3:][config.MASK_D_EXAMPLE_ID],
                              plot_start_time=True, plot_duration=False, title="",
                              draw_bottleneck=True)
    plot_utils.add_panel_title(ax, f"{utils.to_traverse_number(tr_idx)}")
plot_utils.plot_illustrative_cbar(axes_h[0], aspect=20)

plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.01, 0.82), (0.51, 0.82), (0.01, 0.61), (0.35, 0.61),
                                   (0.70, 0.61), (0.01, 0.37), (0.01, 0.17)],)

# Show every mean and error bar in full: only the top moves, the bottom stays at 0.
for ax in (ax_b, ax_c, ax_e):
    plot_utils.raise_ylim_to_data([ax])
# First/last-traverse markers sit on the x edges: pad x so they are not cut.
for ax in (ax_b, ax_c, ax_e):
    plot_utils.pad_to_markers(ax, "x")
config.save_figure(FIG, "d_supp.pdf", save_path)