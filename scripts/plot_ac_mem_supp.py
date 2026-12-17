from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt

import config
config.set_plot_style()

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 5.5

figure_data_dict = utils.load_all_figure_data()

FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(4, 1, height_ratios=[1, 1.15, 1.15, 1], wspace=0.01, hspace=0.01)

gs10 = gs0[0].subgridspec(1, 1)
ax_o = FIG.add_subplot(gs10[0])
o_intervals = [((0, 0), figure_data_dict["Acortical Mask O reward intervals"][:, :20])] + figure_data_dict["Acortical Mask O memory intervals"]
plot_utils.plot_grouped_memory(ax_o, o_intervals, upper_y=55*60, yunit="Interval (s)", xunit="reward",
                               stats_type="mean", plot_shade=True, markersize=config.MS_AREA_SMALL,
                               scatter_colors=[plot_utils.mask_colors["O"]], connect_scatters=True)
plot_utils.add_panel_title(ax_o, "Mask O", color=plot_utils.mask_colors["O"])

# speed in Mask A
gs20 = gs0[1].subgridspec(1, 2, width_ratios=[1.1, 1], wspace=0.08)
ax_speed = FIG.add_subplot(gs20[0])
# plot individual memory
a_metric_dict = {"Speed (tiles/s)": figure_data_dict["Acortical Mask A example memory speed"]}
a_days = figure_data_dict["Acortical Mask A example memory days"]
plot_utils.plot_individual_memory(ax_speed, a_metric_dict, utils.moving_average, a_days, linewidth=config.LW_DATA, markersize=config.MS_AREA_DEFAULT,)
ax_speed.set_ylim(0, 6)

# Day-1 relative ratios (duration, turn error, speed): post-gap sessions vs the first
# encounter, showing the mice do not have to relearn the maze.
# Acortical vs the pooled control group, matching fig:ac_mem_gen B-C
MEMORY_GROUPS = ["Acortical", config.POOLED_CONTROL_KEY]
memory_colors = {**plot_utils.genotype_colors,
                 config.POOLED_CONTROL_KEY: plot_utils.genotype_colors[config.POOLED_CONTROL_LABEL]}
MEMORY_SOURCE_STYLES = plot_utils.POOLED_SOURCE_STYLES
gs30 = gs0[2].subgridspec(1, 2, wspace=0.08)
ratio_slots = [gs20[1], gs30[0], gs30[1]]
ratio_panels = [("duration", "Relative duration", (0, 1.1)),
                ("turn error rate", "Relative error", (0, 1.1)),
                ("speed", "Relative speed", (0, 3))]
for slot, (metric, ylabel, ylim) in zip(ratio_slots, ratio_panels):
    gs_ratio = slot.subgridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0)
    ratio_axes = [FIG.add_subplot(gs_ratio[i]) for i in range(3)]
    plot_utils.plot_relative_memory(
        ratio_axes,
        utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, f"Mask A {metric} relative ratio"),
        utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, f"Mask A {metric} relative ratio data points"),
        format_title=True, day_gaps=config.MASK_A_DAY_GAPS, ylabel=ylabel, colordict=memory_colors,
        source_styles=MEMORY_SOURCE_STYLES,
        label_map={config.POOLED_CONTROL_KEY: config.POOLED_CONTROL_LABEL},
        ylim=ylim, reference=1, value_col="SessionRatio")
    for ax in ratio_axes:
        ax.xaxis.set_tick_params(rotation=45)

# plot example traverses.
example_meta = figure_data_dict["Acortical mem traverse example bout meta"]
example_steps = figure_data_dict["Acortical mem traverse example bout steps"]
mask_a = figure_data_dict["masks"]["A"]
gs40 = gs0[3].subgridspec(1, len(example_meta)+1, width_ratios=[1]*len(example_meta)+[0.1], wspace=0.01)
axes_traj = [FIG.add_subplot(gs40[i]) for i in range(len(example_meta))]
for ax, (day, path_df) in zip(axes_traj, utils.iter_example_bout_paths(example_steps, example_meta)):
    plot_utils.plot_bout_path(ax, path_df, mask_a, plot_colorbar=False, plot_duration=True,
                              plot_symbol=True, noise=0.15,
                              marker_color=plot_utils.genotype_colors["Acortical"], title="")
    plot_utils.add_panel_title(ax, f"Day {day+1}", fontsize=plot_utils.TICK_SIZE)
# add a colorbar
plot_utils.plot_illustrative_cbar(FIG.add_subplot(gs40[-1]), aspect=10, label_loc="right")

plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.01, 0.76), (0.54, 0.76), (0.01, 0.5), (0.5, 0.5),
                                   (0.01, 0.25)])
# Show every mean and error bar in full: only the top moves, the bottom stays at 0.
plot_utils.raise_ylim_to_data([ax_o])
config.save_figure(FIG, "ac_mem_sup.pdf", save_path)
