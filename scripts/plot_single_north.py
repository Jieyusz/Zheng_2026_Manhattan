import numpy as np
from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt

import config
config.set_plot_style()  # apply manuscript matplotlib style
save_path = config.parse_save_path()

## data loading (eventually will use the same for all files);
figure_data_dict = utils.load_all_figure_data()
mask_colors = plot_utils.mask_colors


fig_width = 5.8
fig_height = 3.8
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(2, 1, height_ratios=[1, 1.1], hspace=0)
gs00 = gs0[0].subgridspec(1, 5, width_ratios=[0.8, 0.05, 0.8, 1.1, 1.1])

# Row 1, Panel A: cage-relocation schematic (boxes drawn around each "Cage" label).
axes_a = [FIG.add_subplot(gs00[i]) for i in range(3)]
plot_utils.plot_schematic_cage_swap(axes_a, arrow_color="darkviolet", arrow_zorder=25,
                                    arrow_width_scale=1.1, arrow_length_scale=0.75,
                                    arrow_head_width=2, arrow_head_length=1.2)

sortie_panels = [
    ("Mask A (West)", "Wildtype A sortie count by direction", mask_colors["A"], ["H-H (cage)", "O-O"]),
    ("North (pooled)", "Single north pooled sortie count by direction", "black", ["H-H", "O-O (cage)"]),
]
sortie_markers = {"H-H": "^", "O-O": "v"}  # H-H filled up-, O-O open down-triangle
for j, (title, key, color, xticklabels) in enumerate(sortie_panels):
    ax = FIG.add_subplot(gs00[3 + j])
    arr = figure_data_dict[key]
    arr = arr[~np.isnan(arr).any(axis=1)]  # listwise deletion for the paired test
    data_dict = {"H-H": arr[:, 0], "O-O": arr[:, 1]}
    results = utils.friedman_with_pairwise_wilcoxon(data_dict)
    plot_utils.plot_group_scatter_box_comparison(
        ax, data_dict, results, colordict=color, markerdict=sortie_markers,
        open_markers={"O-O"}, markersize=config.MS_AREA_LARGE,
        # One stroke width for every triangle in this figure. Left on the default these
        # per-animal triangles take the dot-cloud tiers (0.7 hollow / 0.4 filled), which
        # read heavier than the row-2 group means that plot_direction_mean strokes at
        # LW_HAIRLINE -- two weights for one glyph inside a single figure.
        scatter_linewidth=config.LW_HAIRLINE,
        ylabel="Sorties per journey" if j == 0 else "", plot_ns=True, upper_y=10)
    ax.set_xticklabels(xticklabels, fontsize=plot_utils.TICK_SIZE)  # annotate the cage-side port
    plot_utils.add_panel_title(ax, title, color=color)

# Row 2: Mask A turn error rate
gs10 = gs0[1].subgridspec(1, 2, hspace=0.01)
axes_turns = [FIG.add_subplot(gs10[j]) for j in range(2)]
turn_panels = [("West", "Wildtype A turn error rate", ["Outbound", "Homebound (cage)"]),
               ("North", "Single north Day 2 A traverse turn error rate", ["To H", "To O (cage)"])]
max_traverses = 40  # cap the shared x-range so West (50 traverses) matches North (extracted to 40)
for j, (cond, key, dir_labels) in enumerate(turn_panels):
    ax = axes_turns[j]
    error_array = figure_data_dict[key][:, :max_traverses]
    out_array, home_array = error_array[:, ::2], error_array[:, 1::2]
    xs_out = np.arange(out_array.shape[1]) * 2 + 1   # odd traverse numbers
    xs_home = np.arange(home_array.shape[1]) * 2 + 2  # even traverse numbers
    color = mask_colors["A"]
    h_out = plot_utils.plot_direction_mean(ax, out_array, "outbound", color, xs=xs_out, markersize=config.MS_AREA_EMPHASIS, connect=True, label=dir_labels[0])
    h_home = plot_utils.plot_direction_mean(ax, home_array, "homebound", color, xs=xs_home, markersize=config.MS_AREA_EMPHASIS, connect=True, label=dir_labels[1])
    plot_utils.format_xs_ys(ax, utils.to_traverse_number(np.arange(error_array.shape[1])), xlabel="Traverse #", ylabel="Turn error rate", ylim=config.ERROR_RATE_YLIM)
    plot_utils.plot_chance_line(ax, config.TURN_ERROR_CHANCE)
    plot_utils.add_panel_title(ax, f"Mask A ({cond})", color=color)
    ax.legend(handles=[h_out, h_home], labels=dir_labels,
              loc="upper right", bbox_to_anchor=(1, 1), fontsize=plot_utils.TICK_SIZE)
    if j == 1:  # share the West y-axis
        ax.set_yticklabels([])
        ax.set_ylabel("")

plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.45, 0.99), (0.73, 0.99),
                                   (0.01, 0.51), (0.52, 0.51)])

config.save_figure(FIG, "north_supp.pdf", save_path)
