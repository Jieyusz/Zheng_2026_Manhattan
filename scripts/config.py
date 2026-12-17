"""
Centralised path, DataLoader, and curve-fitting configuration for all scripts.

Usage
-----
    import config
    config.set_plot_style()                      # manuscript matplotlib style
    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    utils.save_modular_data(key, value, output_dir=config.SAVE_DIR)
    plt.savefig(config.FIGURES_DIR / "my_figure.pdf")
    for data_type, params_name, params_latex, p0, lb, ub in config.CURVE_FIT_SPECS:
        ...
"""
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent
import manhattan_maze as _manhattan_maze

_PACKAGE_ROOT = Path(_manhattan_maze.__file__).resolve().parent.parent
if _PACKAGE_ROOT != _REPO_ROOT.resolve():
    raise RuntimeError(
        f"manhattan_maze was imported from {_PACKAGE_ROOT}, but these scripts live in "
        f"{_REPO_ROOT.resolve()}.\n"
        "PYTHONPATH is pointing at a different checkout of this project (e.g. the "
        "publication export), so the scripts and the library are out of sync -- this "
        "silently produces a half-updated figure_data cache.\n"
        f"Fix: PYTHONPATH={_REPO_ROOT.resolve()}")

MAZE_SIZE = 11  # grid dimension of one floor; all tile/corridor indices scale with this

# Canonical genotype order for the acortical-vs-control(-vs-wildtype) comparison plots.
GENOTYPES = ["Acortical", "Sibling", "Wildtype"]

# --- Mask sets ------------------------------------------------------------------------
NAMED_MASKS = ["O", "E", "F", "A", "B", "C", "D"]  # every named mask in the study, presentation order
MAIN_MASKS = ["A", "B", "C", "D"]  # main-figure masks

# --- Merged control group -----------------------------------------------------------
POOLED_CONTROL_KEY = "Control"     # figure_data key prefix for the pooled group
POOLED_CONTROL_LABEL = "Control"   # display label; identical to the key by construction
POOLED_CONTROL_SOURCES = ["Sibling", "Wildtype"]  # concatenation order; fixes point colours

# --- Error-rate panels ----------------------------------------------------------------
ERROR_RATE_YLIM = 0.52
# Turn-error null on every mask: one correct turn out of two reachable (main.tex:579).
# Graph-level nulls are mask-dependent -- use random_walk.walker_error_rate.
TURN_ERROR_CHANCE = 0.5

# --- Inter-session day-gap bins ------------------------------------------------------
MASK_A_DAY_GAPS = [(1, 2), (2, 15), (15, 61)]
MASK_O_DAY_GAPS = [(1, 2), (2, 8), (8, 61)]

# The Day-1 Mask-A example sessions, pinned BY ANIMAL NICKNAME
MASK_A_EXAMPLE_ANIMALS = ("H2_a1", "V2_a1", "F1_a1")
# The Day-2.1 example sessions for the overnight-retention comparison (plot_day2.py panel C),
DAY21_EXAMPLE_ANIMALS = ("E2_t1", "E1_t1", "V2_t1")
MASK_A_EXAMPLE_ID = 0
MASK_O_EXAMPLE_NICKNAME = "D3_a1"
MASK_A_SEGMENT_BOUTS = 29
# Traverse indices (0-based, into the example session's traverses) drawn as the
# example-traverse strip in plot_first_mask.py (panel F) and plot_d_full.py (panel B):
EXAMPLE_TRAVERSE_INDICES = [0, 1, 18, 19]
# The acortical Mask-A example sessions, pinned BY ANIMAL NAME and exported in this order by
ACORTICAL_A_EXAMPLE_ANIMALS = ("655_a1", "585_a1")
# The control arm of the same producer (gen_acortical_learning.py), pinned for the same reason.
SIBLING_A_EXAMPLE_ANIMALS = ("721_a1", "658_a1")
ACORTICAL_A_EXAMPLE_ID = 0
ACORTICAL_A_SEGMENT_BOUTS = (91, 188)
# THE per-mouse palette for example-animal rasters and traces, as indices into plt.cm.Dark2.
EXAMPLE_PALETTE_DARK2 = (3, 7, 4)
# The reference mouse drawn alongside the acortical example in plot_ac_rapid.py
AC_RAPID_REF_DARK2 = EXAMPLE_PALETTE_DARK2[0]
# Number of round trips (outbound/homebound pairs) of the acortical example drawn as the
# traverse strip in plot_ac_rapid.py Panel D. `traverse_idx` alternates H-O (even) / O-H
# (odd), so round trip k is the pair (2k, 2k+1) and the panel spans traverse_idx 0..2N-1.
AC_RAPID_N_ROUND_TRIPS = 10
AC_RAPID_REF_TRAVERSE_INDICES = (2 * AC_RAPID_N_ROUND_TRIPS - 2, 2 * AC_RAPID_N_ROUND_TRIPS - 1)

# The Mask-D example sessions, pinned BY ANIMAL NICKNAME.
MASK_D_EXAMPLE_ANIMALS = ("W1_a1", "T3_a1", "T2_a1")
MASK_D_EXAMPLE_ID = 1
# The six consecutive (late, most-learned) traverse indices shown in the Mask D motif
MASK_D_MOTIF_TRAVERSES = [96, 97, 98, 99, 100, 101]

ACORTICAL_E_EXAMPLE_MOUSE = "076_a1"
ACORTICAL_E_EXAMPLE_TRAVERSES = [0, 1, 10, 11]

DATA_DIR  = _REPO_ROOT / "data"
SAVE_DIR  = DATA_DIR / "figure_data"
FIGURES_DIR = _REPO_ROOT / "figures" / "pdf"
PAPER_FIGURES_DIR = _REPO_ROOT / "figures" / "paper_figures"

# DataLoader keyword arguments shared by every gen_*.py script.
DATALOADER_KWARGS = dict(
    metadata_filename="manhattan_metadata_published.csv",
    manual_fixes_path="manual_fixes/manual_fixes.json",
    manual_fixes=True,
    force_reprocess=False,
)

# Curve-fitting specifications for the two learning-curve models (Eqs. 1 and 2).
# Each entry: (data_type, params_name, params_latex, p0, lower_bounds, upper_bounds).
# delta (δ): duration learning rate; epsilon (ε): turn-error learning rate
CURVE_FIT_SPECS = [
    ("duration",        ["D_infty", "D_0", "delta"],   [r"$D_\infty$", r"$D_0$", r"$\delta$"],   [20,  200, 0.1], [2,     5,   0.01], [60,  800, 1]),
    ("turn error rate", ["E_infty", "E_0", "epsilon"], [r"$E_\infty$", r"$E_0$", r"$\epsilon$"], [0.1, 0.5, 0.1], [0.001, 0.1, 0.01], [0.5, 1,   1]),
]

# Parameter name -> manuscript LaTeX label, derived from CURVE_FIT_SPECS so the
PARAM_LATEX = {
    name: latex
    for _data_type, names, latexes, *_bounds in CURVE_FIT_SPECS
    for name, latex in zip(names, latexes)
}
PARAM_LATEX["D_late"] = r"$D_{\mathrm{late}}$"
PARAM_LATEX["E_late"] = r"$E_{\mathrm{late}}$"
SIMILARITY_LATEX = {
    "J(O, O)":  r"$J_{\mathrm{O, O}}$",
    "J(H, H)":  r"$J_{\mathrm{H, H}}$",
    "J(O, H')": r"$J_{\mathrm{O, H'}}$",
}
TRAVERSE_LATEX = {
    "H-O":  r"$\mathrm{H{-}O}$",
    "O-H":  r"$\mathrm{O{-}H}$",
    "O-H'": r"$\mathrm{O{-}H'}$",
}

# Endotaxis model configuration (used by gen_endotaxis.py).
# Learning parameters passed to endotaxis.Learn_Mouse_tr, in order:
#   (gain, threshold, alpha [learning rate], decay).
ENDOTAXIS_LEARNING_PARAMETERS = (0.21, 0.2, 0.2, 0)
# Goal / port corridor indices for the endotaxis demonstrations.
ENDOTAXIS_MASK_A_GOAL_CORRIDOR = 9   # linear-track (Mask A) goal corridor index
ENDOTAXIS_MASK_D_HOME_CORRIDOR = 4   # Mask D home corridor in the reduced 9x9 frame (outskirts removed)
ENDOTAXIS_MASK_D_OUT_CORRIDOR = 13   # Mask D out/goal corridor in the reduced 9x9 frame
# Seed of the memoryless random walk driving the fig:algo Mask-D endotaxis schematic (C-E).
# Chosen so both journeys match the beta=0.5 expected first-passage times on the reduced
# corridor graph (Home->Out 166.75, Out->Home 104.5 steps): this seed walks 169 + 103 steps
# with 16 Home sorties. The walk depends on the display-order labelling of the graph.
ENDOTAXIS_MASK_D_RANDOM_WALK_SEED = 5165


def __getattr__(name):
    """
    Expose the figure style constants as ``config.LW_DATA``, ``config.FONT_SIZE``, etc.

    Forwards any unknown attribute to :mod:`manhattan_maze.plot_constants`, which is the
    single definition site for font sizes and the line-width / marker-size tiers (also
    re-exported as ``plot_utils.X``). Resolved lazily via PEP 562 rather than imported at
    module level: importing anything from the ``manhattan_maze`` package executes its
    ``__init__``, which pulls in matplotlib -- and keeping ``import config`` free of
    matplotlib for path-only callers is deliberate (see :func:`set_plot_style`).
    """
    from manhattan_maze import plot_constants
    try:
        return getattr(plot_constants, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def set_plot_style():
    """
    Apply the manuscript-wide matplotlib style (sans-serif annotation, 300 dpi).

    Single entry point for figure scripts: call once at the top of any plot_*.py
    before plotting. Delegates to :func:`manhattan_maze.plot_utils.set_style`,
    which holds the actual rcParams (kept in the package so the style lives with
    the plotting code). Imported lazily so that using ``config`` only for paths
    or DataLoader kwargs does not pull in matplotlib.
    """
    from manhattan_maze import plot_utils
    plot_utils.set_style()


def parse_save_path(default=None):
    """
    Parse the ``-s/--save_path`` CLI argument shared by every figure script.

    Centralises the argparse boilerplate that was duplicated verbatim across all
    ``scripts/plot_*.py`` so the output directory lives in one place.

    Parameters
    ----------
    default : str or pathlib.Path, optional
        Directory used when ``-s`` is omitted. Defaults to :data:`FIGURES_DIR`
        (the manuscript ``figures/pdf`` directory).

    Returns
    -------
    str
        Directory in which the figure PDF will be written.
    """
    import argparse
    if default is None:
        default = FIGURES_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--save_path", type=str, default=str(default),
                        help="Directory to save the figure PDF")
    return parser.parse_args().save_path


def save_figure(fig, filename, save_path=None):
    """
    Write a manuscript figure PDF with the standard, figure-wide settings.

    Every figure is saved with ``transparent=True``, ``dpi=300`` and
    ``bbox_inches="tight"`` so the export settings match across the manuscript.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to write.
    filename : str
        PDF basename (e.g. ``"first_mask.pdf"``); joined onto ``save_path``.
    save_path : str or pathlib.Path, optional
        Output directory; defaults to :data:`FIGURES_DIR`.
    """
    if save_path is None:
        save_path = FIGURES_DIR
    fig.savefig(Path(save_path) / filename, transparent=True, dpi=300, bbox_inches="tight")


def bottleneck_transition_colors():
    """
    Return ``(goal_color, control_colors)`` for the Mask-D bottleneck-transition plots.

    The goal (bottleneck) color and the three control-node colors, sampled from the
    ``PiYG`` colormap. Shared by the transition figures (``plot_d_full``,
    ``plot_d_supp``, ``plot_algorithm``) so the palette lives in one place; the
    ``add_biclique_arrows`` helper carries the same values as its own fallback
    defaults. Matplotlib is imported lazily so that importing ``config`` only for
    paths stays matplotlib-free.
    """
    import matplotlib.pyplot as plt
    goal_color = plt.cm.PiYG(0.1)
    control_colors = [plt.cm.PiYG(0.99), plt.cm.PiYG(0.9), plt.cm.PiYG(0.8), plt.cm.PiYG(0.7)]
    return goal_color, control_colors


# Raw Mask-D index of the bottleneck corridor.
BOTTLENECK_CORRIDOR = 1

def bottleneck_transition_specs():
    """
    Return the Mask-D bottleneck corridor-transition specs (raw corridor indices).

    Each spec is one ``start`` corridor contrasted against the bottleneck ``goal`` and its
    ``controls`` arms, in **raw** Mask-D corridor indices. Single source of truth for the
    biclique/bottleneck transition set: ``plot_d_full`` draws both specs (schematic +
    choice-ratio panels) and ``plot_algorithm`` reuses the outbound spec for the endotaxis
    biclique-fan arrows and its goal-signal selection. Map a raw index to its display
    position with ``list(mask_d.MaskDSpec().plot_corridor_order).index(raw)`` (the
    reduced display order shared by the transition matrices and ``node_position``). Kept as
    pure raw-index data so ``config`` stays matplotlib/mask-free (as with
    :func:`bottleneck_transition_colors`).
    """
    return [
        {"label": "Outbound",  "start": 19, "goal": BOTTLENECK_CORRIDOR,
         "controls": [5, 3, 7, 9], "outbound": True},
        {"label": "Homebound", "start": 12, "goal": BOTTLENECK_CORRIDOR,
         "controls": [2, 4, 6, 8], "outbound": False},
    ]
