import numpy as np
from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config
config.set_plot_style()  # apply manuscript matplotlib style

save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 6.2

d_params = [("D_0", r"$D_0$ (s)", (0, 800)), ("D_infty", r"$D_{\infty}$ (s)", (0, 100)), ("delta", r"$\delta$ (/traverse)", (0, 0.5))]
e_params = [("E_0", r"$E_0$", (0, 0.8)), ("E_infty", r"$E_{\infty}$", (0, 0.25)), ("epsilon", r"$\epsilon$ (/traverse)", (0, 0.2))]
mask_color_dict = {"Repeat A": plot_utils.mask_colors["A"],
                   "Mask B": plot_utils.mask_colors["B"],
                   "Mask C": plot_utils.mask_colors["C"]}
RATIO_W = [1, 1, 1, 0.13, 1.15]  # [3 parameter panels | spacer | ratio forest]

## data loading (eventually will use the same for all files);
figure_data_dict = utils.load_all_figure_data()


def plot_param_comparisons_with_ci(ax, fit_results_dict, param_name="D_infty", ylim=(0, 50),
                                   colordict=plot_utils.genotype_colors, latex_str=None, width=0.3,
                                   plot_shade=True):
    """
    Draw grouped point-estimate-with-CI markers comparing a fit parameter across groups.

    For each group in ``fit_results_dict``, plots the parameter estimate and its
    bootstrap confidence interval (see ``docs/data_contracts.md`` §"Fitted curve tuple":
    ``summary_df`` columns ``Estimate``/``CI_lower``/``CI_upper``), shading the Sibling
    CI band when requested.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into.
    fit_results_dict : dict
        Maps group label -> fit-results tuple ``(bs, ds, summary_df, _)``.
    param_name : str, optional
        Parameter row to plot, e.g. ``"D_infty"`` (duration, seconds) or
        ``"epsilon"`` (turn-error decay rate, per traverse).
    ylim : tuple of float, optional
        ``(low, high)`` y-axis limits in the parameter's units.
    colordict : dict, optional
        Maps group label -> color.
    latex_str : str, optional
        LaTeX y-axis label; defaults to ``f"${param_name}$"``.
    width : float, optional
        Half-width of the Sibling CI shade band, in x-axis (category) units.
    plot_shade : bool, optional
        If True, shade the Sibling group's CI band.

    Returns
    -------
    None
        Draws onto ``ax`` in place.
    """
    if latex_str is None:
        latex_str = rf"${param_name}$"
    name_list = list(fit_results_dict.keys())
    for gt, results in fit_results_dict.items():
        bs, ds, summary_df, _ = results
        color = colordict[gt]
        label_index = name_list.index(gt)
        _, ci_lower, ci_upper = plot_utils.plot_param_estimate_with_ci(
            ax, label_index, summary_df, param_name, color, ylim, markersize=config.MS_PT_DEFAULT, capsize=config.CAPSIZE)
        if gt == "Sibling" and plot_shade:
            plot_utils.plot_ci_shade(ax, label_index, ci_lower, ci_upper, color, width=width, alpha=0.3)

    # format axes:
    ax.set_xticks(range(len(name_list)))
    ax.set_xticklabels(name_list, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim([-0.4, len(name_list)-1+0.4])
    ax.axhline(0, color="black", linestyle="--", linewidth=config.LW_HAIRLINE, zorder=config.Z_REFERENCE)
    ax.set_ylim(ylim)
    ax.set_ylabel(latex_str)


def plot_control_ci_shade(ax, fit_results_dict, param_name="D_infty", colordict=mask_color_dict, name_list=None, width=0.3,
                          alpha=0.3):
    """
    Overlay Control-group CI shade bands behind grouped parameter comparisons.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into.
    fit_results_dict : dict
        Maps category label (e.g. ``"Repeat A"``, ``"Mask B"``) -> fit-results tuple
        ``(bs, ds, summary_df, _)``.
    param_name : str, optional
        Parameter row whose CI is shaded, e.g. ``"D_infty"`` (seconds).
    colordict : dict, optional
        Maps category label -> color.
    name_list : list of str, optional
        Ordered category labels controlling x-position; defaults to
        ``list(fit_results_dict.keys())``.
    width : float, optional
        Half-width of the shade band, in x-axis (category) units.
    alpha : float, optional
        Opacity of the shade band.

    Returns
    -------
    None
        Draws onto ``ax`` in place.
    """
    if name_list is None:
        name_list = list(fit_results_dict.keys())
    for gt, results in fit_results_dict.items():
        bs, ds, summary_df, _ = results
        color = colordict[gt]
        label_index = name_list.index(gt)
        # shared CI extraction + shade band (see plot_stats.get_param_ci / plot_ci_shade)
        _, ci_lower, ci_upper = plot_utils.get_param_ci(summary_df, param_name)
        plot_utils.plot_ci_shade(ax, label_index, ci_lower, ci_upper, color, width=width, alpha=alpha)


def gen_fit_dict(genotype, metric):
    """
    Assemble the generalization fit-results dict for one genotype and metric.

    Parameters
    ----------
    genotype : str
        Genotype prefix used in the figure-data keys, e.g. ``"Acortical"`` or
        ``"Control"``.
    metric : str
        Metric name embedded in the key, e.g. ``"duration"`` (seconds) or
        ``"turn error rate"`` (fraction in [0, 1]).

    Returns
    -------
    dict
        Maps ``{"Repeat A", "Mask B", "Mask C"}`` -> fit-results tuple
        ``(bs, ds, summary_df, bootstrap_curves)``.
    """
    return {"Repeat A": figure_data_dict[f"{genotype} A repeat Gen {metric} fit results"],
            "Mask B": figure_data_dict[f"{genotype} B Gen {metric} fit results"],
            "Mask C": figure_data_dict[f"{genotype} C Gen {metric} fit results"]}


def reference_gen_fit_dict(metric):
    """Reference-cohort generalization fits shaded behind the acortical comparisons.

    Mask B and Mask C use the MERGED Control+Wildtype cohort (n = 28 and 31), whose
    wildtype arm is each animal's first Day-2 session with that mask -- matched in kind to
    the acortical/control data, which is also a first encounter with a new mask.

    "Repeat A" stays control-only (n = 7).
    """
    return {"Repeat A": figure_data_dict[f"Sibling A repeat Gen {metric} fit results"],
            "Mask B": figure_data_dict[f"{config.POOLED_CONTROL_KEY} B Gen {metric} fit results"],
            "Mask C": figure_data_dict[f"{config.POOLED_CONTROL_KEY} C Gen {metric} fit results"]}


def plot_ratio_panel(ax, ratio_df, series, title, xlabel=""):
    """Draw one ratio forest panel; ``series`` is a list of ``(Comparison, color)``."""
    for i, (comp, color) in enumerate(series):
        sub = ratio_df[ratio_df.Comparison == comp]
        plot_utils.plot_ci_ratios(ax, sub, param_latex=config.PARAM_LATEX, color=color,
                                  offset=0.22 * (i - (len(series) - 1) / 2), xlabel=xlabel)
    ax.set_xlim(0, 1.1)  # forest-plot cutoff
    plot_utils.add_panel_title(ax, title)


# Plot the figure. One column of three SECTIONS, each self-contained: the cross-genotype
# ratio forest for a section sits inside it, as a fourth column beside that section's
# parameter panels, rather than in a detached right-hand column. A reader meets each ratio
# next to the estimates it is computed from.
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
outer = FIG.add_gridspec(3, 1, hspace=0.28, height_ratios=[0.8, 0.8, 0.45])
gs00 = outer[0].subgridspec(2, 3)
gs10 = outer[1].subgridspec(2, 5, hspace=0.05, width_ratios=RATIO_W)
gs20 = outer[2].subgridspec(1, 5, width_ratios=RATIO_W)

# Panels A-B: Acortical vs the merged Control reference (n=27)
duration_fit_results = {**utils.select_by_prefix(figure_data_dict, ["Acortical"], "A duration fit results"),
                        config.POOLED_CONTROL_LABEL:
                            figure_data_dict[f"{config.POOLED_CONTROL_KEY} A duration fit results"]}
d_axes = [FIG.add_subplot(gs00[0, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(d_params):
    plot_param_comparisons_with_ci(d_axes[k], duration_fit_results, param_name, ylim=ylim, latex_str=latex_str)
    d_axes[k].set_xticklabels([])  # shared with row B below
plot_utils.add_panel_title(d_axes[0], "First (Mask A)", anchor=config.PARAM_ANNOTATION_Y)

error_fit_results = {**utils.select_by_prefix(figure_data_dict, ["Acortical"], "A turn error rate fit results"),
                     config.POOLED_CONTROL_LABEL:
                         figure_data_dict[f"{config.POOLED_CONTROL_KEY} A turn error rate fit results"]}
e_axes = [FIG.add_subplot(gs00[1, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(e_params):
    plot_param_comparisons_with_ci(e_axes[k], error_fit_results, param_name, ylim=ylim, latex_str=latex_str)

# Panels C-D: generalization (Repeat A / Mask B / Mask C), reference cohort as CI shades
gen_duration_results = gen_fit_dict("Acortical", "duration")
ct_duration_results = reference_gen_fit_dict("duration")
gen_d_axes = [FIG.add_subplot(gs10[0, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(d_params):
    if param_name == "D_0":
        ylim = (0, 200)  # generalization D_0 is far below the First-A range
    plot_param_comparisons_with_ci(gen_d_axes[k], gen_duration_results, param_name, ylim=ylim, latex_str=latex_str, colordict=mask_color_dict)
    plot_control_ci_shade(gen_d_axes[k], ct_duration_results, param_name, name_list=list(gen_duration_results.keys()))
    gen_d_axes[k].set_xticklabels([])  # shared with row D below

gen_error_results = gen_fit_dict("Acortical", "turn error rate")
ct_error_results = reference_gen_fit_dict("turn error rate")
gen_e_axes = [FIG.add_subplot(gs10[1, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(e_params):
    plot_param_comparisons_with_ci(gen_e_axes[k], gen_error_results, param_name, ylim=ylim, latex_str=latex_str, colordict=mask_color_dict)
    plot_control_ci_shade(gen_e_axes[k], ct_error_results, param_name, name_list=list(gen_error_results.keys()))

# Panel E: generalization ratio forest (Control / Acortical), beside C-D
control_gen_ratios = figure_data_dict[f"{config.POOLED_CONTROL_KEY} generalization genotype param ratios"]
gen_mask_series = [("Repeat A", plot_utils.mask_colors["A"]),
                   ("Mask B", plot_utils.mask_colors["B"]),
                   ("Mask C", plot_utils.mask_colors["C"])]
ax_gen_ratio = FIG.add_subplot(gs10[:, 4])
plot_ratio_panel(ax_gen_ratio, control_gen_ratios, gen_mask_series,
                 "Generalization\nControl $\\div$ Acortical")

# Panel F: Mask D duration fits, last row so the block order matches the Results text.
maskd_duration_axes = [FIG.add_subplot(gs20[0, i]) for i in range(3)]
maskd_duration_results = {"Acortical": figure_data_dict["Acortical D Gen duration fit results"],
                          "Sibling": figure_data_dict["Sibling D duration fit results"],
                          "Wildtype": figure_data_dict["Wildtype D duration fit results"]}
maskd_ylims = {"D_0": (0, 500), "D_infty": (0, 80), "delta": (0, 0.5)}
for k, (param_name, latex_str, _) in enumerate(d_params):
    plot_param_comparisons_with_ci(maskd_duration_axes[k], maskd_duration_results, param_name,
                                   ylim=maskd_ylims[param_name], latex_str=latex_str, plot_shade=False)
plot_utils.add_panel_title(maskd_duration_axes[0], "Mask D", anchor=config.PARAM_ANNOTATION_Y)

# Panel G: Mask D ratio forest (Sibling / Wildtype, Acortical / Wildtype)
maskd_ratios = figure_data_dict["Mask D genotype param ratios"]
maskd_series = [("Sibling/Wildtype", plot_utils.genotype_colors["Sibling"]),
                ("Acortical/Wildtype", plot_utils.genotype_colors["Acortical"])]
ax_maskd_ratio = FIG.add_subplot(gs20[0, 4])
plot_ratio_panel(ax_maskd_ratio, maskd_ratios, maskd_series, "Mask D\n$\\div$ Wildtype",
                 xlabel="Ratio")

# Figure-parented heading (keeps the wide title out of the layout solver; see
# tests/test_panel_title.py), so constrained layout must settle before it is placed.
FIG.canvas.draw()
plot_utils.add_floating_panel_title(
    FIG, gen_d_axes[0], "Generalization: A, B, C", anchor=config.PARAM_ANNOTATION_Y)

# Dashed rules separating the three sections (First A | generalization | Mask D).
for rule_y in (0.61, 0.22):
    FIG.add_artist(Line2D([0.01, 0.99], [rule_y, rule_y], linestyle='--', color="black",
                          linewidth=config.LW_HAIRLINE))

# add labels
plot_utils.add_letter_labels(FIG, [(0.01, 0.97), (0.01, 0.81), (0.01, 0.60), (0.01, 0.41),
                                   (0.74, 0.60), (0.01, 0.21), (0.74, 0.21)])

config.save_figure(FIG, "ac_curve_fit_supp.pdf", save_path)
