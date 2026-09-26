from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt

import config
config.set_plot_style()  # apply manuscript matplotlib style

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 5.8

figure_data_dict = utils.load_all_figure_data()

genotypes = list(plot_utils.genotype_colors)

# Plot the number of rewards within the first session:
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
# gs0 = FIG.add_gridspec(4, 1, height_ratios=[1, 1, 1.2, 1], hspace=0.05)
gs0 = FIG.add_gridspec(4, 1, height_ratios=[0.8, 1, 1, 1], hspace=0.05)

# Row 1: example of session behavior in Mask A (by acortical mouse)
gs00 = gs0[1].subgridspec(1, 1)
ax_e = FIG.add_subplot(gs00[0])
acortical_meta = figure_data_dict["Acortical A example bout meta"]
acortical_tiles = figure_data_dict["Acortical A example tile steps"]
acortical_manifest = figure_data_dict["Acortical A example manifest"]
mask_a = figure_data_dict["masks"]["A"]
example_idx = config.ACORTICAL_A_EXAMPLE_ID
seg_start, seg_end = config.ACORTICAL_A_SEGMENT_BOUTS
example_rows = acortical_meta[acortical_meta.example == example_idx]
segment_meta = example_rows[(example_rows.bout_idx >= seg_start) & (example_rows.bout_idx < seg_end)]
segment_tiles = acortical_tiles[(acortical_tiles.example == example_idx)
                               & (acortical_tiles.bout_idx >= seg_start)
                               & (acortical_tiles.bout_idx < seg_end)]
acortical_row = acortical_manifest[acortical_manifest.example == example_idx].iloc[0]
reference_frame = acortical_row.first_frame
plot_utils.plot_tile_distance(
    ax_e, utils.derive_tile_distance_table(segment_tiles, segment_meta, acortical_row.fps,
                                          reference_frame),
    reward_color=plt.cm.Dark2(example_idx), linewidth=config.LW_HAIRLINE,
    reference_frame=reference_frame) # plot distance over time for the example session
plot_utils.set_distance_plot_yaxis(ax_e, mask_a) # set y-axis for distance plot
FIG.text(0.01, 0.99, "A", fontsize=plot_utils.LABEL_SIZE, fontweight="bold", va="top", ha="left")


gs10 = gs0[0].subgridspec(1, 1)
# row 2: raster of rewards
ax_raster = FIG.add_subplot(gs10[0])
wildtype_meta = figure_data_dict["Mask A example bout meta"]
wildtype_manifest = figure_data_dict["Mask A example manifest"]
wildtype_ref = config.MASK_A_EXAMPLE_ID
WILDTYPE_REF_COLOR = plt.cm.Dark2(config.AC_RAPID_REF_DARK2)

n_acortical = len(acortical_manifest)
raster_colors = [plt.cm.Dark2(i) for i in range(n_acortical)] + [WILDTYPE_REF_COLOR]
raster_tables = [acortical_meta[acortical_meta.example == k] for k in acortical_manifest["example"]] + \
                [wildtype_meta[wildtype_meta.example == wildtype_ref]]
plot_utils.plot_example_rasters_from_data(ax_raster, raster_tables, cmap=raster_colors, y_increment=0.13, markersize=config.MS_AREA_RASTER)
animal_labels = [f"Acortical {idx+1}" for idx in range(n_acortical)] + ["Wildtype 1"]
ax_raster.set_yticklabels(animal_labels)
ax_raster.set_xlim(0, 220*60)

gs20 = gs0[2].subgridspec(1, 4, width_ratios=[0.7, 1, 1, 0.1], hspace=0.05)
# plot example traverses: (initial traverses)
# tpc
ax_tpc = FIG.add_subplot(gs20[0])
pooled_tpc, tpc_sources = utils.pool_by_prefix(
    figure_data_dict, config.POOLED_CONTROL_SOURCES, "Mask A tiles per corridor")
tiles_per_corridor = {"Acortical": figure_data_dict["Acortical Mask A tiles per corridor"],
                      config.POOLED_CONTROL_LABEL: pooled_tpc}
kruskal_results =  utils.kruskal_with_pairwise_mann_whitney(tiles_per_corridor)
# Points are coloured by source cohort -- navy filled Control, sky-blue hollow Wildtype --
# so the merged group's composition stays visible under its single blue box.
plot_utils.plot_group_scatter_box_comparison(
    ax_tpc, tiles_per_corridor, kruskal_results, ylabel="Tiles/corridor",
    point_sources={config.POOLED_CONTROL_LABEL: tpc_sources})

axes_traverses = [FIG.add_subplot(gs20[i+1]) for i in range(2)]


def traverse_tile_steps(meta, tiles, example, traverse_idx):
    """
    Return the tile rows of one traverse of an exported example session.

    Parameters
    ----------
    meta : pandas.DataFrame
        A family's ``"bout meta"`` table.
    tiles : pandas.DataFrame
        The matching ``"tile steps"`` table.
    example : int
        Positional index of the example session.
    traverse_idx : int
        0-based traverse number within that session, i.e. the index the old
        ``session.filter("traverse")`` list used.

    Returns
    -------
    pandas.DataFrame
        The traverse's rows of ``tiles``, ready for ``plot_utils.plot_tile_seq``.
    """
    rows = meta[(meta.example == example) & (meta.traverse_idx == traverse_idx)]
    bout_idx = rows["bout_idx"].iloc[0]
    return tiles[(tiles.example == example) & (tiles.bout_idx == bout_idx)]

traverse_example = example_idx
wildtype_fps = wildtype_manifest[wildtype_manifest.example == wildtype_ref].iloc[0].fps
wildtype_tiles = figure_data_dict["Mask A example tile steps"]
n_round_trips = config.AC_RAPID_N_ROUND_TRIPS
for i, ax in enumerate(axes_traverses):
    # i=0 is the outbound (H-O) axis, i=1 the homebound (O-H) axis; traverse_idx alternates
    # H-O/O-H, so round trip k contributes traverse_idx 2k+i to axis i.
    for k in range(n_round_trips):
        color = plt.cm.viridis(k/n_round_trips)
        plot_utils.plot_tile_seq(ax, traverse_tile_steps(acortical_meta, acortical_tiles,
                                                        traverse_example, k*2+i),
                                inverse=True, fps=acortical_row.fps, color=color,
                                alpha=1, linewidth=config.LW_DATA,)
    # Add a reference from the wildtype example (same pink it gets in the panel-A raster and
    # in fig:first_mask), matched in kind to the last acortical line on this axis: its 10th
    # outbound on the left, its 10th homebound on the right
    # (config.AC_RAPID_REF_TRAVERSE_INDICES).
    plot_utils.plot_tile_seq(ax, traverse_tile_steps(wildtype_meta, wildtype_tiles,
                                                    wildtype_ref,
                                                    config.AC_RAPID_REF_TRAVERSE_INDICES[i]),
                            inverse=True, fps=wildtype_fps, color=WILDTYPE_REF_COLOR,
                            alpha=1, linewidth=config.LW_DATA)
for i, ax in enumerate(axes_traverses):
# format ax
    plot_utils.set_distance_plot_yaxis(ax, mask=mask_a, )
    ax.set_xlabel("Time to reward (s)")
    ax.set_xlim(left=-300, right=0)
# hide the y axis of the right plot
axes_traverses[1].yaxis.set_visible(False)
plot_utils.add_panel_title(axes_traverses[0], "Outbound traverses")
plot_utils.add_panel_title(axes_traverses[1], "Homebound traverses")

# add colorbar to the right
ax_cbar = FIG.add_subplot(gs20[-1])
plot_utils.plot_illustrative_cbar(ax_cbar, ticklabels=["Early", "Late"], label_loc="right")

# row 2: traverse duration and error plot.
pooled_duration_fit = figure_data_dict[f"{config.POOLED_CONTROL_KEY} A duration fit results"]
duration_fit_results = {**utils.select_by_prefix(figure_data_dict, config.GENOTYPES[:1], "A duration fit results"),
                        config.POOLED_CONTROL_LABEL: pooled_duration_fit}
gs30 = gs0[3].subgridspec(1, 3, width_ratios= [1, 1, 0.5])
ax_duration = FIG.add_subplot(gs30[0])
plot_utils.plot_curve_fit_comparison(ax_duration, result_dict=duration_fit_results,
                                     xlim=20, upper_y=400, xlabel="Traverse #", ylabel="Duration (s)", plot_scatter=False)
# error rate
pooled_error_fit = figure_data_dict[f"{config.POOLED_CONTROL_KEY} A turn error rate fit results"]
error_fit_results = {**utils.select_by_prefix(figure_data_dict, config.GENOTYPES[:1], "A turn error rate fit results"),
                     config.POOLED_CONTROL_LABEL: pooled_error_fit}
ax_error = FIG.add_subplot(gs30[1])
plot_utils.plot_curve_fit_comparison(ax_error, result_dict=error_fit_results,
                                     xlim=20, upper_y=config.ERROR_RATE_YLIM, xlabel="Traverse #", ylabel="Turn error rate", plot_scatter=False)
ax_error.get_legend().remove()
plot_utils.plot_chance_line(ax_error, config.TURN_ERROR_CHANCE)
# Curve-derived ratio confidence intervals for the merged reference group.
ax_ratio = FIG.add_subplot(gs30[2])
summary = figure_data_dict["Acortical A genotype param ratios"]
sub_df = summary[summary.Comparison == f"{config.POOLED_CONTROL_KEY}/Acortical"]
plot_utils.plot_ci_ratios(ax_ratio, sub_df, param_latex=config.PARAM_LATEX,
                          color=plot_utils.genotype_colors[config.POOLED_CONTROL_LABEL])

FIG.canvas.draw()
plot_utils.add_floating_panel_title(
    FIG, ax_ratio, f"{config.POOLED_CONTROL_LABEL} $\\div$ Acortical",
    fontsize=plot_utils.TICK_SIZE, color="black")

plot_utils.add_letter_labels(FIG, [(0.01, 0.99),  (0.01, 0.78), (0.01, 0.52), (0.26, 0.52), (0.01, 0.27), (0.39, 0.27), (0.78, 0.27)])
config.save_figure(FIG, "acortical_rapid.pdf", save_path)