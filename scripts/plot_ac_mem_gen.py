from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
import config
config.set_plot_style()  # apply manuscript matplotlib style

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 5.5

figure_data_dict = utils.load_all_figure_data()

# combine memory plots and generalization

FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(3, 1, height_ratios=[1, 1.4, 1], hspace=0.05)
gs00 = gs0[0].subgridspec(1, 1,)

# memory of Mask A
ax_a = FIG.add_subplot(gs00[0])
a_metric_dict = {"Duration (s)": figure_data_dict["Acortical Mask A example memory duration"],
               "Turn error rate": figure_data_dict["Acortical Mask A example memory turn error rate"]}
a_days = figure_data_dict["Acortical Mask A example memory days"]
_, ax_a2 = plot_utils.plot_individual_memory(ax_a, a_metric_dict, utils.moving_average, a_days, linewidth=config.LW_DATA, markersize=config.MS_AREA_DEFAULT)
plot_utils.plot_chance_line(ax_a2, config.TURN_ERROR_CHANCE, color="tab:red")
ax_a.set_ylim(top=400)
plot_utils.raise_ylim_to_data([ax_a])  # keep every Day-1 duration point in view (top only)
ax_a2.set_ylim(top=0.6)
# add legend
plot_utils.create_legend_for_double_axes(ax_a, ax_a2, bbox_to_anchor=(-0.02, 0.95), loc="lower left",
            ncol=6, frameon=False, handler_map={tuple: HandlerTuple(ndivide=None)})

gs10 = gs0[1].subgridspec(1, 4, width_ratios=[0.06, 1, 0.9, 0.3], hspace=0.05, wspace=0)
gs11 = gs10[1].subgridspec(2, 3, width_ratios=[1.5, 1, 1], hspace=0, wspace=0,
                          height_ratios=[1, 1.1])
# plot results
MEMORY_GROUPS = ["Acortical", config.POOLED_CONTROL_KEY]
MEMORY_LABELS = {config.POOLED_CONTROL_KEY: config.POOLED_CONTROL_LABEL}
memory_colors = {**plot_utils.genotype_colors,
                 config.POOLED_CONTROL_KEY: plot_utils.genotype_colors[config.POOLED_CONTROL_LABEL]}
MEMORY_SOURCE_STYLES = plot_utils.POOLED_SOURCE_STYLES

duration_axes = [FIG.add_subplot(gs11[0, i]) for i in range(3)]
diff_dict = utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, "Mask A duration post-pre difference")

raw_mean_dict = utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, "Mask A duration gap data points")
plot_utils.plot_relative_memory(duration_axes, diff_dict, raw_mean_dict, format_title=True,
                       day_gaps=config.MASK_A_DAY_GAPS,
                       ylabel="Δ Duration (s)", colordict=memory_colors,
                       source_styles=MEMORY_SOURCE_STYLES, label_map=MEMORY_LABELS,
                       ylim=(-50, 100))
for ax in duration_axes:
    ax.set_xticklabels([])

# plot errors
error_axes = [FIG.add_subplot(gs11[1, i]) for i in range(3)]
error_dict = utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, "Mask A turn error rate post-pre difference")
raw_error_dict = utils.select_by_prefix(figure_data_dict, MEMORY_GROUPS, "Mask A turn error rate gap data points")
plot_utils.plot_relative_memory(error_axes, error_dict, raw_error_dict, format_title=False,
                       day_gaps=config.MASK_A_DAY_GAPS,
                       ylabel="Δ Turn error", colordict=memory_colors,
                       source_styles=MEMORY_SOURCE_STYLES, label_map=MEMORY_LABELS,
                       ylim=(-0.25, 0.25))
for ax in error_axes:
    ax.xaxis.set_tick_params(rotation=45)

# generalization in A on the right
# First plot Later masks
mask_color_dict = {"First A": "tab:grey",
                "Repeat A": plot_utils.mask_colors["A"],
                    "Mask B": plot_utils.mask_colors["B"],
                   "Mask C": plot_utils.mask_colors["C"],}
gs12 = gs10[2].subgridspec(2, 1)

# curve-derived relative ratio
ax_ratio = FIG.add_subplot(gs10[3])
summary = figure_data_dict["Acortical generalization param ratios"]
gen_keys = [key for key in mask_color_dict if key != "First A"]
for i, key in enumerate(gen_keys):
    sub_df = summary[summary.Comparison == f"{key}/First A"]
    plot_utils.plot_ci_ratios(ax_ratio, sub_df, param_latex=config.PARAM_LATEX,
                              color=mask_color_dict[key], offset=0.3 * (i - 1))
plot_utils.add_panel_title(ax_ratio, "Generalization\nMask/First A",
                           fontsize=plot_utils.TICK_SIZE, color="black")

def acortical_gen_fit_dict(metric):
    """Build the {First A, Repeat A, Mask B, Mask C} fit-results dict for a metric.

    Parameters
    ----------
    metric : str
        Metric name embedded in the figure-data key, e.g. ``"duration"``
        (seconds) or ``"turn error rate"`` (fraction [0, 1]).

    Returns
    -------
    dict[str, tuple]
        Maps each comparison label to its fitted-curve tuple
        ``(bs, ds, summary_df, bootstrap_curves)`` (see data_contracts.md §12).

    Notes
    -----
    Reads the module-level ``figure_data_dict``; raises ``KeyError`` if any
    expected key is absent for ``metric``.
    """
    return {"First A": figure_data_dict[f"Acortical A {metric} fit results"],
            "Repeat A": figure_data_dict[f"Acortical A repeat Gen {metric} fit results"],
            "Mask B": figure_data_dict[f"Acortical B Gen {metric} fit results"],
            "Mask C": figure_data_dict[f"Acortical C Gen {metric} fit results"]}


bc_durations = acortical_gen_fit_dict("duration")
ax_duration = FIG.add_subplot(gs12[0])
plot_utils.plot_curve_fit_comparison(ax_duration, result_dict=bc_durations,
                                     xlim=20, upper_y=200, xlabel="Traverse #", ylabel="Duration (s)", colordict=mask_color_dict,
                                     plot_scatter=False)
ax_duration.set_xticklabels([])
ax_duration.set_xlabel("")

bc_error_rate = acortical_gen_fit_dict("turn error rate")
ax_error = FIG.add_subplot(gs12[1])
plot_utils.plot_curve_fit_comparison(ax_error, result_dict=bc_error_rate,
                                     xlim=20, upper_y=config.ERROR_RATE_YLIM, xlabel="Traverse #", ylabel="Turn error rate", colordict=mask_color_dict,
                                     plot_scatter=False)
# hide legend
ax_error.get_legend().remove()
plot_utils.plot_chance_line(ax_error, config.TURN_ERROR_CHANCE)

# row 2: acortical in Mask D.
gs20 = gs0[-1].subgridspec(1, 2, hspace=0.05)

ax_d_traverse = FIG.add_subplot(gs20[0])
d_durations = {"Acortical": figure_data_dict["Acortical D Gen duration fit results"],
               "Sibling": figure_data_dict["Sibling D duration fit results"],
               "Wildtype": figure_data_dict["Wildtype D duration fit results"]}
plot_utils.plot_curve_fit_comparison(ax_d_traverse, result_dict=d_durations,
                                     xlim=20, upper_y=200, xlabel="Traverse #", ylabel="Duration (s)",
                                     plot_scatter=False)

ax_d_bottleneck = FIG.add_subplot(gs20[1])
d_bottleneck = utils.select_by_prefix(figure_data_dict, config.GENOTYPES,
                                      "Mask D goal transition array")
plot_utils.plot_array_comparison(ax_d_bottleneck, d_bottleneck, stats_type="mean", displace_bars=True, plot_shade=True, connect_scatters=True,
                                 plot_scatter=False, shade_alpha=1, linewidth=config.LW_DATA,
                                 xlabel="Reward #", ylabel="Choice of bottleneck", ylim=1.05)
# hide legend
ax_d_bottleneck.get_legend().remove()
# add random:
# walker null of the per-journey ratio; the series alternates outbound/homebound journeys
plot_utils.plot_bottleneck_chance_line(ax_d_bottleneck, figure_data_dict["masks"]["D"], "interleaved")

plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.01, 0.71), (0.01, 0.53), (0.44, 0.71), (0.44, 0.53), (0.82, 0.71),
                                   (0.01, 0.3), (0.50, 0.3)])
config.save_figure(FIG, "ac_mem_gen.pdf", save_path)