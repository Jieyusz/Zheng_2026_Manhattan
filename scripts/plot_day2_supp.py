import matplotlib.pyplot as plt

from manhattan_maze import plot_utils, random_walk, utils
import config
config.set_plot_style()  # apply manuscript matplotlib style

# Argument parsing
save_path = config.parse_save_path()

# Constants
fig_width, fig_height = 5.8, 6
n_sessions = 4
# Data loading
figure_data_dict = utils.load_all_figure_data()

# Figure setup
FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(1, 1,)
gs00 = gs0[0].subgridspec(7, n_sessions, height_ratios=[1]*7, wspace=0)
# Axes initialization
axes_list = [[FIG.add_subplot(gs00[i, j]) for j in range(n_sessions)] for i in range(7)]


# Metric specifications
# `chance`: a random_walk unit, "turn" for the constant 0.5, or None for a row with no null.
metrics = [ # (unit, axes, stat, ylim, xlabel, ylabel, chance)
    ("reward intervals", axes_list[0], "mean", 10*60, "Reward #", "Interval (s)", None),
    ("sortie counts", axes_list[1], "mean", 10, "Reward #", "N(sorties)", None),
    ("speed", axes_list[2], "mean", 4, "Traverse #", "Speed (tiles/s)", None),
    ("duration", axes_list[3], "mean", 150, "Traverse #", "Duration (s)", None),
    ("turn error rate", axes_list[4], "mean", config.ERROR_RATE_YLIM, "Traverse #", "Turn\nerror rate", "turn"),
    # per-step error RATES ([0,1]) replacing the unbounded counts. Two-line y-labels so the
    # long "... error rate" text does not overlap the neighbouring panel.
    ("tile error rate", axes_list[5], "mean", config.ERROR_RATE_YLIM, "Traverse #", "Tile\nerror rate", "tile"),
    ("corridor error rate", axes_list[6], "mean", config.ERROR_RATE_YLIM, "Traverse #", "Corridor\nerror rate", "corridor"),
]

for session_idx in range(n_sessions): # each figure panel
    for i, (unit, axes, stat, ylim, xlabel, ylabel, chance) in enumerate(metrics):
        plot_objects = []
        mask_data_dict, _ = figure_data_dict[f"Day 2 {unit}"][session_idx] # saved by each session
        shade_alpha = 1
        for mask_idx, mask_name in enumerate(["A", "B", "C"]): # each line group
            color = plot_utils.mask_colors[mask_name] # plot the data in each group
            _, _, line, shade_obj = plot_utils.plot_array_data(
                axes[session_idx], mask_data_dict[mask_name], stats_type=stat, scatter_colors=[color],
                line_color=color, plot_shade=True, plot_scatter=False,
                connect_scatters=True, linewidth=config.LW_DATA, ylim=ylim,shade_alpha=shade_alpha,
                xlabel=xlabel, ylabel=ylabel,
                bar_displacement=0.25*(mask_idx-1)
            )
            plot_objects.append((line, shade_obj))
        if chance is not None:
            plot_utils.plot_chance_line(
                axes[session_idx], config.TURN_ERROR_CHANCE if chance == "turn"
                else random_walk.walker_error_rate(figure_data_dict["masks"]["A"], unit=chance))
    # format axes
    plot_utils.add_panel_title(axes_list[0][session_idx], f"Day 2.{session_idx + 1}")
    for k, ax_row in enumerate(axes_list):
        if k != 1 and k != 6:  # keep the x tick marks but drop the numbers/label
            ax_row[session_idx].tick_params(axis="x", labelbottom=False)
            ax_row[session_idx].set_xlabel("")

axes_list[0][-1].legend(handles=plot_objects, labels=[f"Mask {m}" for m in ["A", "B", "C"]], loc="upper right", fontsize=plot_utils.TICK_SIZE)
for i, (_unit, _axes, _stat, _ylim, _xlabel, ylabel, _chance) in enumerate(metrics):
    for j in range(n_sessions):
        axes_list[i][j].set_ylabel("")  # plot_array_data set a label on every column
        left = j == 0
        axes_list[i][j].tick_params(axis="y", left=True, labelleft=left,
                                    right=False, labelright=False)
    axes_list[i][0].set_ylabel(ylabel)

# Reserve a thin strip at the far left for the panel letters, nudging every axis (and its
# y-label) rightwards so the letters do not collide with the left-column labels.

FIG.get_layout_engine().set(rect=(0.01, 0.0, 1.0, 1.0))
plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.01, 0.86), (0.01, 0.69), (0.01, 0.56),
                                   (0.01, 0.43), (0.01, 0.30), (0.01, 0.18)])
config.save_figure(FIG, "day2_supp.pdf", save_path)
