"""
Generate figure data for the Mask-D model-comparison row of the main algorithm figure (fig:algo,
Panels A-D of ``plot_algorithm.py``): model-free Q-learning vs. Endotaxis, on corridor
error and bottleneck choice, per direction (outbound H-O / homebound O-H).

Only the SIMULATED model (Q-learning self-play) is produced here. The Endotaxis
prediction is a parameter-free analytic step and is computed inline in ``plot_algorithm.py`` (its map
is learned in one pass, independent of biclique routing — no simulation needed). The Q-learning ramp,
by contrast, has no closed form (TD's max is nonlinear and the biclique splits reward propagation
across parallel arms, so the propagation speed is a Monte-Carlo statistic), hence the self-play
simulation here. See ``manhattan_maze/rl_model.py`` (self-play corridor agent) for the algorithm; the
same self-play is explored/validated in ``notebooks/mask_d_q_learning.ipynb``.

Saved key
---------
"Mask D model comparison"
    dict ``{"H-O": {...}, "O-H": {...}, "meta": {...}}``. Per direction:
      ``q_err``     (n_seeds, L)      self-play Q corridor error per traverse (mean over rollouts)
      ``q_bn``      (n_seeds, L)      self-play Q bottleneck choice per traverse: the MOUSE
                                      estimator (per-journey fraction of gateway exits into the
                                      bottleneck, ``rl_model.journey_choice_ratio``), averaged over
                                      the same N_WALKS greedy rollouts that score ``q_err``
    ``meta``: L, BN_SIZE, n_seeds, gamma, alpha, gateway, bottleneck, e_half (the beta=0.5 corridor
    error null per direction, ``random_walk.expected_error_rate``: 0.467 outbound / 0.445 homebound -- the shared traverse-1 anchor the plot uses to build the Endotaxis
    step) and bn_half (the beta=0.5 per-journey bottleneck-choice null,
    ``random_walk.mask_d_bottleneck_null``: 0.30 outbound / 0.32 homebound, not 1/deg = 0.2).

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_maskd_model_comparison.py --overwrite [--seed 0]
"""
import argparse

import numpy as np

import manhattan_maze as mm
from manhattan_maze import rl_model, random_walk, utils
import config

DIRECTIONS = ["H-O", "O-H"]
L = 25                       # traverses/direction (matches the empirical Mask-D keys)
BN_SIZE = 10                 # rewards/direction shown for bottleneck choice (main figure's 20, split)
N_SEEDS = 20                 # independent self-play agents; SE band is across seeds #TODO: Change this to be the same as the number of animal =6
N_WALKS = 300                # readout rollouts per traverse checkpoint
MAX_STEPS = 5000
GAMMA, ALPHA = 0.9, 0.5      # same as Mask A; gamma<1 gives the backward value gradient
BOTTLENECK = 1               # Mask-D bottleneck corridor (manhattan_maze/mask_d.py)
GATEWAY = {"H-O": 19, "O-H": 12}   # gateway->bottleneck start node (out_/home_node_set)


def main():
    parser = argparse.ArgumentParser(description="Generate Mask-D model-comparison figure data")
    parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed for the self-play agents.")
    args = parser.parse_args()

    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    sessions = utils.get_wildtype_d_sessions(data, data.metadata)
    if not sessions:
        raise SystemExit("No Day-1 Mask-D sessions found.")
    mask = sessions[0].mask
    adj = mask.corridors_adj_mat
    start = {"H-O": mask.home_corridor, "O-H": mask.out_corridor}
    goal = {"H-O": mask.out_corridor, "O-H": mask.home_corridor}
    print(f"Mask D comparison: n_sessions={len(sessions)} home={mask.home_corridor} out={mask.out_corridor}")

    comparison = {"meta": {"L": L, "BN_SIZE": BN_SIZE, "n_seeds": N_SEEDS, "gamma": GAMMA,
                           "alpha": ALPHA, "gateway": GATEWAY, "bottleneck": BOTTLENECK, "e_half": {},
                           "bn_half": {}}}
    for d in DIRECTIONS:
        dist = mask.corridors_shortest_distance[:, goal[d]]
        # Memoryless (beta=0.5) null as the expected PER-TRAVERSE rate E[e/tau] -- the same
        # mean-of-ratios estimator the Q rollouts and the mice are scored with. Not E/(2E+L), the
        # ratio of expectations (0.485 vs 0.467 outbound; changed 2026-11-27). This is the
        # traverse-1 anchor for the Q/endotaxis rates and the chance line of fig:algo A,B.
        e_half = random_walk.expected_error_rate(adj, dist, start[d], goal[d], beta=0.5)
        q_err, q_bn = rl_model.cohort_selfplay(
            start[d], goal[d], GATEWAY[d], BOTTLENECK, adj, dist, L, N_WALKS,
            n_seeds=N_SEEDS, seed=args.seed, gamma=GAMMA, alpha=ALPHA, max_steps=MAX_STEPS,
            error_type="rate")
        # Guardrail: before any reward the agent IS the memoryless walker, so its traverse-1
        # per-journey bottleneck ratio must reproduce the analytic walker null (MC SE ~0.005).
        bn_half = random_walk.mask_d_bottleneck_null(mask, outbound=(d == "H-O"))
        # Same for the corridor error rate: untrained traverse 1 == the walker's E[e/tau].
        assert abs(q_err[:, 0].mean() - e_half) < 0.01, \
            f"[{d}] untrained q_err {q_err[:, 0].mean():.4f} != walker null {e_half:.4f}"
        assert abs(q_bn[:, 0].mean() - bn_half) < 0.02, \
            f"[{d}] untrained q_bn {q_bn[:, 0].mean():.3f} != walker null {bn_half:.3f}"
        comparison[d] = {"q_err": q_err, "q_bn": q_bn}
        comparison["meta"]["e_half"][d] = float(e_half)
        comparison["meta"]["bn_half"][d] = float(bn_half)
        print(f"  [{d}] gateway={GATEWAY[d]} e_half_rate={e_half:.3f}  q_err0={q_err[:,0].mean():.3f} "
              f"bn_half={bn_half:.3f} "
              f"q_bn[1,3,5,10]={np.round(q_bn.mean(0)[[0,2,4,9]],2)}")

    utils.save_modular_data("Mask D model comparison", comparison, config.SAVE_DIR,
                            overwrite=args.overwrite)


if __name__ == "__main__":
    main()
