from manhattan_maze import plot_utils, utils
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import config
config.set_plot_style()  # apply manuscript matplotlib style
save_path = config.parse_save_path()
fig_width = 5.8
fig_height = 4
TRAVERSE_CAP = 10  # panel B: single-count bins 0..9, then everything >= 10 pooled
SPEED_MASKS = ["A", "D"]  # panels C-E: first session per mouse, masks kept apart (generalization)
SPEED_EDGES_S = np.r_[np.arange(0, 2000, 300), 2000]  # in-maze time bins (s), truncated at 2000 s
MIN_BIN_S = 60  # a mouse contributes to a bin only with >= 60 s of in-maze time in it
MIN_MICE = 3  # mean +/- SEM drawn only where >= 3 mice contribute

# data loading
figure_data_dict = utils.load_all_figure_data()
sessions = figure_data_dict["Acortical full group sessions"]
# (Mask, Animal) -> traversed (>= 1 traverse in any session on the mask, 0 cutoff); from gen_ac_full_group.py
traversed = (figure_data_dict["Acortical full group mask outcome"]
             .set_index(["Mask", "Animal"]).Traversed.astype(bool).sort_index())
step_times = figure_data_dict["Acortical full group first session step times"]

FIG = plt.figure(layout="constrained", figsize=(fig_width, fig_height))
gs0 = FIG.add_gridspec(2, 1)
gs00 = gs0[0].subgridspec(1, 4, width_ratios=[1, 1.05, 0.65, 0.6])

# === Panel A: traversed vs failed per mask ===
n_seen = traversed.groupby(level="Mask").size().reindex(config.NAMED_MASKS)
n_traversed = traversed.groupby(level="Mask").sum().reindex(config.NAMED_MASKS)
colors = [plot_utils.mask_colors[m] for m in config.NAMED_MASKS]

ax_a = FIG.add_subplot(gs00[0])
x = np.arange(len(config.NAMED_MASKS))
# same edge line on both segments so the colored and white bars are equally wide
ax_a.bar(x, n_traversed, width=0.7, color=colors, edgecolor=colors, lw=config.LW_HAIRLINE)
ax_a.bar(x, n_seen - n_traversed, bottom=n_traversed, width=0.7, color="white", edgecolor=config.FAILED_COLOR,
         lw=config.LW_HAIRLINE)
for xi, (n_t, n, color) in enumerate(zip(n_traversed, n_seen, colors)):
    ax_a.text(xi, n + 0.3, f"{np.floor(100 * n_t / n + 0.5):.0f}%", ha="center", va="bottom",
              fontsize=plot_utils.TICK_SIZE, color=color)
ax_a.set_xticks(x, config.NAMED_MASKS)
ax_a.set_xlabel("Mask")
ax_a.set_ylabel("Acortical mice")
ax_a.set_ylim(0, n_seen.max() + 6)
ax_a.yaxis.set_major_locator(MaxNLocator(integer=True))
# one "Traversed" entry showing every mask color, one "Failed" entry
traversed_handle = tuple(Patch(facecolor=c, edgecolor=c, lw=config.LW_HAIRLINE) for c in colors)
failed_handle = Patch(facecolor="white", edgecolor=config.FAILED_COLOR, lw=config.LW_HAIRLINE)
ax_a.legend([traversed_handle, failed_handle], ["Traversed", "Failed"], loc="upper right",
            fontsize=plot_utils.TICK_SIZE, frameon=False, ncol=2, columnspacing=0.8,
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})

# === Panel B: traverses per session, Masks A-D (all sessions, all mice) ===
ax_b = FIG.add_subplot(gs00[1])
bins = np.arange(TRAVERSE_CAP + 1)
for mask in config.MAIN_MASKS:
    n_traverse = sessions[sessions.Mask == mask].N_traverse.to_numpy()
    fraction = np.bincount(np.minimum(n_traverse, TRAVERSE_CAP), minlength=TRAVERSE_CAP + 1) / len(n_traverse)
    ax_b.plot(bins, fraction, "-o", color=plot_utils.mask_colors[mask], lw=config.LW_DATA,
              ms=np.sqrt(plot_utils.MS_AREA_DEFAULT), label=f"{mask} (n={len(n_traverse)})")
ticks = list(range(0, TRAVERSE_CAP, 2)) + [TRAVERSE_CAP]
ax_b.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{TRAVERSE_CAP}+"])
ax_b.set_xlim(-0.5, TRAVERSE_CAP + 0.5)
ax_b.set_ylim(-0.03, 1.05)
ax_b.set_xlabel("Traverses")
ax_b.set_ylabel("Fraction of sessions")
ax_b.legend(loc="upper center", fontsize=plot_utils.TICK_SIZE, frameon=False)

# === Panel C: corridor coverage up to the first reward, one session per mouse, Masks A and D ===
# one session per mouse, up until its first reward on the mask: traversed mice = the session with
# their first traverse, coverage up to the end of that traverse (first arrival at the reward); failed
# mice (never rewarded) = their first session on the mask, whole session. Mann-Whitney U within mask.
coverage_sessions = sessions[sessions.Mask.isin(SPEED_MASKS)]
first_traverse_rank = (coverage_sessions.Rank_on_mask.where(coverage_sessions.N_traverse > 0)
                       .groupby([coverage_sessions.Mask, coverage_sessions.Animal]).transform("min").fillna(1))
mouse_coverage = (coverage_sessions[coverage_sessions.Rank_on_mask == first_traverse_rank]
                  .set_index(["Mask", "Animal"]).Corridor_coverage_to_first_traverse)
for k, mask in enumerate(SPEED_MASKS):
    ax = FIG.add_subplot(gs00[2 + k])
    color = plot_utils.mask_colors[mask]
    coverage = {label: 100 * mouse_coverage[mask][traversed[mask] == is_traversed].dropna().to_numpy()
                for label, is_traversed in [("Traversed", True), ("Failed", False)]}  # percent; NaN = no trajectory
    plot_utils.plot_group_scatter_box_comparison(
        ax, coverage, utils.kruskal_with_pairwise_mann_whitney(coverage), colordict=color,
        open_markers={"Failed"}, ylabel="Explored corridors (%)" if k == 0 else "", plot_ns=True,
        upper_y=120, bracket_base=0.88)  # bracket at ~106 %, clears the 100 % ceiling
    ax.set_yticks(np.arange(0, 101, 20))
    plot_utils.add_panel_title(ax, f"Mask {mask}", color=color)
    if k > 0:
        ax.yaxis.set_visible(False)

# === Panels D, E: in-maze speed vs time in maze, first session, traversed vs failed ===
gs01 = gs0[1].subgridspec(1, 2)
first_sessions = sessions[sessions.Rank_on_mask == 1].set_index(["Mask", "Animal"])
bin_centers = (SPEED_EDGES_S[:-1] + SPEED_EDGES_S[1:]) / 2
for k, mask in enumerate(SPEED_MASKS):
    ax = FIG.add_subplot(gs01[k])
    for label, is_traversed in [("Traversed", True), ("Failed", False)]:
        animals = [a for (m, a), t in traversed.items() if m == mask and t == is_traversed]
        speed = []
        for animal in animals:
            t_steps = step_times[(step_times.Mask == mask) & (step_times.Animal == animal)].Step_time_s
            n_steps, _ = np.histogram(t_steps, SPEED_EDGES_S)
            covered = np.clip(first_sessions.loc[(mask, animal), "Inmaze_raw_s"] - SPEED_EDGES_S[:-1],
                              0, np.diff(SPEED_EDGES_S))  # in-maze s the mouse actually spent in each bin
            speed.append(np.where(covered >= MIN_BIN_S, n_steps / np.maximum(covered, 1), np.nan))
        speed = np.array(speed)
        n_mice = np.sum(~np.isnan(speed), axis=0)
        ok = n_mice >= MIN_MICE
        mean = np.where(ok, np.nanmean(np.where(ok, speed, 0), axis=0), np.nan)
        sem = np.where(ok, np.nanstd(np.where(ok, speed, 0), axis=0, ddof=1) / np.sqrt(np.maximum(n_mice, 1)), np.nan)
        color = plot_utils.mask_colors[mask] if is_traversed else "black"
        ax.errorbar(bin_centers, mean, yerr=sem, fmt="-o", color=color, lw=config.LW_DATA,
                    ms=np.sqrt(plot_utils.MS_AREA_DEFAULT), elinewidth=config.LW_HAIRLINE, capsize=1.5,
                    label=f"{label} (n={len(animals)})")
    ax.set_xlim(0, SPEED_EDGES_S[-1])
    ax.set_xticks(np.arange(0, SPEED_EDGES_S[-1] + 1, 500))
    ax.set_ylim(0, 3)
    ax.set_xlabel("Time in maze (s)")
    ax.set_ylabel("Speed (tiles/s)")
    plot_utils.add_panel_title(ax, f"Mask {mask}", color=plot_utils.mask_colors[mask])
    ax.legend(loc="lower left", fontsize=plot_utils.TICK_SIZE, frameon=False)

plot_utils.add_letter_labels(FIG, [(0.01, 0.99), (0.30, 0.99), (0.62, 0.99), (0.01, 0.48), (0.50, 0.48)])
config.save_figure(FIG, "ac_full_group.pdf", save_path)
