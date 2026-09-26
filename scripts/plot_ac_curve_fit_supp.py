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
## data loading (eventually will use the same for all files);
figure_data_dict = utils.load_all_figure_data()

# Plot the figure. One column of three SECTIONS, each self-contained: the cross-genotype
# ratio forest for a section sits inside it, as a fourth column beside that section's
# parameter panels, rather than in a detached right-hand column. A reader meets each ratio
# next to the estimates it is computed from.
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
outer = FIG.add_gridspec(3, 1, hspace=0.28, height_ratios=[0.8, 0.8, 0.45])
_RATIO_W = [1, 1, 1, 0.13, 1.15]
gs00 = outer[0].subgridspec(2, 3)

def plot_param_comparisons_with_ci(ax, fit_results_dict, param_name="D_infty", ylim=(0, 50),
                                   colordict=plot_utils.genotype_colors, latex_str=None, width=0.3,
                                   plot_shade=True, per_animal_dict=None):
    """
    Draw grouped point-estimate-with-CI markers comparing a fit parameter across genotypes.

    For each genotype in ``fit_results_dict``, plots the parameter estimate and its
    bootstrap confidence interval (see ``docs/data_contracts.md`` §"Fitted curve tuple":
    ``summary_df`` columns ``Estimate``/``CI_lower``/``CI_upper``), shading the Control
    CI band when requested.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into.
    fit_results_dict : dict
        Maps genotype label -> fit-results tuple ``(bs, ds, summary_df, _)``.
    param_name : str, optional
        Parameter row to plot, e.g. ``"D_infty"`` (duration, seconds) or
        ``"epsilon"`` (turn-error decay rate, per traverse).
    ylim : tuple of float, optional
        ``(low, high)`` y-axis limits in the parameter's units.
    colordict : dict, optional
        Maps genotype label -> color.
    latex_str : str, optional
        LaTeX y-axis label; defaults to ``f"${param_name}$"``.
    width : float, optional
        Half-width of the Control CI shade band, in x-axis (category) units.
    plot_shade : bool, optional
        If True, shade the Control genotype's CI band.
    per_animal_dict : dict, optional
        Maps ``param_name -> 1-D array of per-animal parameter values``. When given,
        the Control genotype is drawn as jittered per-animal points (no estimate/CI,
        no shade) instead of a bootstrap estimate — the small control cohort's bootstrap
        CI is degenerate, so it is shown honestly as individual points. Other genotypes
        are unaffected. No manuscript panel passes this any more -- the First-Mask-A panels
        dropped their n=2 control arm -- but ``defense_plots.py`` still relies on it.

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
        # small-n control: individual per-animal parameter points, not a degenerate
        # bootstrap CI/shade (see per_animal_dict above).
        if per_animal_dict is not None and gt == "Sibling":
            ys = np.asarray(per_animal_dict[param_name], dtype=float)
            lo, hi = ylim
            in_range = ys[(ys >= lo) & (ys <= hi)]
            if in_range.size:
                plot_utils.plot_jittered_scatter(ax, label_index, in_range, color=color)
            above, below = ys[ys > hi], ys[ys < lo]
            if above.size:
                plot_utils.plot_jittered_scatter(ax, label_index, np.full(above.size, hi),
                                                 color=color, marker="^", clip_on=False)
            if below.size:
                plot_utils.plot_jittered_scatter(ax, label_index, np.full(below.size, lo),
                                                 color=color, marker="v", clip_on=False)
            continue
        _, ci_lower, ci_upper = plot_utils.plot_param_estimate_with_ci(
            ax, label_index, summary_df, param_name, color, ylim, markersize=config.MS_PT_DEFAULT, capsize=config.CAPSIZE)
        # add fill_with for control
        if gt == "Sibling" and plot_shade:
            plot_utils.plot_ci_shade(ax, label_index, ci_lower, ci_upper, color, width=width, alpha=0.3)


    # format axes:
    ax.set_xticks(range(len(name_list)))
    ax.set_xticklabels(name_list, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim([-0.4, len(name_list)-1+0.4])
    ax.axhline(0, color="black", linestyle="--", linewidth=config.LW_HAIRLINE, zorder=config.Z_REFERENCE)
    ax.set_ylim(ylim)
    ax.set_ylabel(latex_str)

# Panels A-B: Acortical vs the merged Control reference (n=27)
duration_fit_results = {**utils.select_by_prefix(figure_data_dict, ["Acortical"], "A duration fit results"),
                        config.POOLED_CONTROL_LABEL:
                            figure_data_dict[f"{config.POOLED_CONTROL_KEY} A duration fit results"]}
d_axes = [FIG.add_subplot(gs00[0, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(d_params):
    plot_param_comparisons_with_ci(d_axes[k], duration_fit_results, param_name, ylim=ylim, latex_str=latex_str)
    # hide x ticks
    d_axes[k].set_xticklabels([])
plot_utils.add_panel_title(d_axes[0], "First (Mask A)", anchor=config.PARAM_ANNOTATION_Y)

error_fit_results = {**utils.select_by_prefix(figure_data_dict, ["Acortical"], "A turn error rate fit results"),
                     config.POOLED_CONTROL_LABEL:
                         figure_data_dict[f"{config.POOLED_CONTROL_KEY} A turn error rate fit results"]}
e_axes = [FIG.add_subplot(gs00[1, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(e_params):
    plot_param_comparisons_with_ci(e_axes[k], error_fit_results, param_name, ylim=ylim, latex_str=latex_str)


mask_color_dict = {"Repeat A": plot_utils.mask_colors["A"],
                    "Mask B": plot_utils.mask_colors["B"],
                   "Mask C": plot_utils.mask_colors["C"],}
# add shades of control for comparison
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


# add generalization results (panels C, D); Mask D (panel E) gets its own block, gs20.
gs10 = outer[1].subgridspec(2, 5, hspace=0.05, width_ratios=_RATIO_W)
gs20 = outer[2].subgridspec(1, 5, width_ratios=_RATIO_W)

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


gen_duration_results = gen_fit_dict("Acortical", "duration")
ct_duration_results = reference_gen_fit_dict("duration")

gen_d_axes = [FIG.add_subplot(gs10[0, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(d_params):
    if param_name == "D_0":
        ylim = (0, 200) # use the new one for generalization

    plot_param_comparisons_with_ci(gen_d_axes[k], gen_duration_results, param_name, ylim=ylim, latex_str=latex_str, colordict=mask_color_dict)
    plot_control_ci_shade(gen_d_axes[k], ct_duration_results, param_name, name_list= list(gen_duration_results.keys())),
    gen_d_axes[k].set_xticklabels([])

# turn error rate
gen_error_results = gen_fit_dict("Acortical", "turn error rate")
ct_error_results = reference_gen_fit_dict("turn error rate")

gen_e_axes = [FIG.add_subplot(gs10[1, i]) for i in range(3)]
for k, (param_name, latex_str, ylim) in enumerate(e_params):
    plot_param_comparisons_with_ci(gen_e_axes[k], gen_error_results, param_name, ylim=ylim, latex_str=latex_str, colordict=mask_color_dict)
    plot_control_ci_shade(gen_e_axes[k], ct_error_results, param_name, name_list= list(gen_error_results.keys()))

# Mask D duration fits (panel E), last left-column row so the block order matches the Results text.
maskd_duration_axes = [FIG.add_subplot(gs20[0, i]) for i in range(3)]
maskd_duration_results = {"Acortical": figure_data_dict["Acortical D Gen duration fit results"],
                          "Sibling": figure_data_dict["Sibling D duration fit results"],
                          "Wildtype": figure_data_dict["Wildtype D duration fit results"]}
for k, (param_name, latex_str, ylim) in enumerate(d_params):
    if param_name == "D_0":
        ylim = (0, 500) # use the new one for generalization
    elif param_name == "delta":
        ylim = (0, 0.5)
    else:
        ylim = (0, 80)
    plot_param_comparisons_with_ci(maskd_duration_axes[k], maskd_duration_results, param_name, ylim=ylim, latex_str=latex_str,
                                   plot_shade=False)
plot_utils.add_panel_title(maskd_duration_axes[0], "Mask D",  # see note at panel A
                           anchor=config.PARAM_ANNOTATION_Y)
# Forest panels of the fitted-parameter ratios between cohorts. Colors match the left-block
def plot_ratio_panel(ax, ratio_df, series, title, xlabel=""):
    """Draw one ratio forest panel; ``series`` is a list of ``(Comparison, color)``."""
    for i, (comp, color) in enumerate(series):
        sub = ratio_df[ratio_df.Comparison == comp]
        plot_utils.plot_ci_ratios(ax, sub, param_latex=config.PARAM_LATEX, color=color,
                                  offset=0.22 * (i - (len(series) - 1) / 2), xlabel=xlabel)
    ax.set_xlim(0, 1.1)  # forest-plot cutoff (see note above)
    plot_utils.add_panel_title(ax, title)

maskd_ratios = figure_data_dict["Mask D genotype param ratios"]                      # Control/WT, Acortical/WT
control_gen_ratios = figure_data_dict[f"{config.POOLED_CONTROL_KEY} generalization genotype param ratios"]
maskd_series = [("Sibling/Wildtype", plot_utils.genotype_colors["Sibling"]),
                ("Acortical/Wildtype", plot_utils.genotype_colors["Acortical"])]
gen_mask_series = [("Repeat A", plot_utils.mask_colors["A"]),
                   ("Mask B", plot_utils.mask_colors["B"]),
                   ("Mask C", plot_utils.mask_colors["C"])]
ax_gen_ratio = FIG.add_subplot(gs10[:, 4])
plot_ratio_panel(ax_gen_ratio, control_gen_ratios, gen_mask_series,
                 "Generalization\nControl $\\div$ Acortical")
ax_maskd_ratio = FIG.add_subplot(gs20[0, 4])
plot_ratio_panel(ax_maskd_ratio, maskd_ratios, maskd_series, "Mask D\n$\\div$ Wildtype",
                 xlabel="Ratio")

FIG.canvas.draw()  # constrained layout must settle before positions can be read
_renderer = FIG.canvas.get_renderer()

def row_extent(axes_row, include_labels=True, extra=()):
    """
    Figure-fraction (bottom, top) of a row of axes.

    Parameters
    ----------
    axes_row : sequence of matplotlib.axes.Axes
        The axes making up one visual row.
    include_labels : bool, default True
        Use each axes' tight bbox (so tick labels, axis labels and any text above the axes
        count) rather than just the axes rectangle.
    extra : sequence of matplotlib.artist.Artist, default ()
        Artists that belong to the row visually but are not children of its axes, so no
        axes tight bbox reports them. In practice: headings drawn with
        ``add_floating_panel_title``, which are parented to the figure precisely so the
        layout solver ignores them -- and which the section rules must nonetheless clear.

    Returns
    -------
    tuple of float
        ``(bottom, top)`` in figure coordinates.
    """
    to_fig = FIG.transFigure.inverted()
    boxes = [(ax.get_tightbbox(_renderer).transformed(to_fig) if include_labels
              else ax.get_position()) for ax in axes_row]
    boxes += [a.get_window_extent(_renderer).transformed(to_fig) for a in extra]
    return min(b.y0 for b in boxes), max(b.y1 for b in boxes)


# Reading order across the new grid: each section's parameter rows, then its ratio panel.
_letter_rows = [d_axes, e_axes, gen_d_axes, gen_e_axes, [ax_gen_ratio],
                maskd_duration_axes, [ax_maskd_ratio]]
_LETTER_PAD = 0.015
_to_fig = FIG.transFigure.inverted()


def row_left(axes_row):
    """Figure-fraction x just left of a row's leftmost ink."""
    x0 = min(ax.get_tightbbox(_renderer).transformed(_to_fig).x0 for ax in axes_row)
    return max(x0 - 0.035, 0.005)


plot_utils.add_letter_labels(
    FIG, [(row_left(row), row_extent(row, include_labels=False)[1] + _LETTER_PAD)
          for row in _letter_rows])

_gen_heading = plot_utils.add_floating_panel_title(
    FIG, gen_d_axes[0], "Generalization: A, B, C", anchor=config.PARAM_ANNOTATION_Y)

_RULE_LINEWIDTH = config.LW_HAIRLINE

_device_rows = fig_height * 300
for _upper, _lower, _lower_extra in [(e_axes, gen_d_axes + [ax_gen_ratio], [_gen_heading]),
                                     (gen_e_axes, maskd_duration_axes + [ax_maskd_ratio], [])]:
    _rule_y = (row_extent(_upper)[0] + row_extent(_lower, extra=_lower_extra)[1]) / 2
    _rule_y = round(_rule_y * _device_rows) / _device_rows
    FIG.add_artist(Line2D([0.01, 0.99], [_rule_y, _rule_y], linestyle='--', color="black",
                          linewidth=_RULE_LINEWIDTH))
config.save_figure(FIG, "ac_curve_fit_supp.pdf", save_path)