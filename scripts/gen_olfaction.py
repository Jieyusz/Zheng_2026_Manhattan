"""
Generate the olfactory landmark-swap figure data (fig:swap).

Compares turn error across the pre-swap vs post-swap sessions to test whether a massive
landmark change resets turn learning, and stores the paired swap sessions.

Saved keys
----------
"Wildtype {condition} turn error rate {direction}"       : per-animal turn-error-rate arrays per condition and travel direction.
"Wildtype swap turn error rate post-pre difference" / "... gap data points" : first 10 post-swap minus last 10
                                                           pre-swap traverses + per-animal points.
"Swap example {bout meta|manifest}"                      : per-bout scalars + session manifest for the
                                                           pre/post-swap sessions (.parquet); `pair_idx`
                                                           gives the shared raster row and `segment` is
                                                           "pre"/"post".
See docs/data_contracts.md §12.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_olfaction.py --overwrite [--seed 0]
"""
import manhattan_maze as mm
from manhattan_maze import utils
import pandas as pd
import argparse
import config


def main():
    parser = argparse.ArgumentParser(description="Generate figure data")
    parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for the relative-performance bootstrap CIs; any seed gives "
                             "qualitatively identical figures. Without it the CIs move every run.")
    args = parser.parse_args()
    overwrite = args.overwrite

    ## shared paths and DataLoader configuration (see scripts/config.py)
    save_dir = config.SAVE_DIR
    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    mdf = data.metadata
    bl6j_mdf = mdf[mdf.Genotype=="BL6J"]

    # === Mask-A swap experiment: pre- vs post-swap learning curves (BL6J "O, A, A" animals) ===
    # The swap cohort runs Mask O (session 0) then two Mask A sessions with the maze
    # entrance/exit swapped between them: session 1 = pre-swap, session 2 = post-swap.
    n_dir_traverses = 20  # per-direction traverses shown for the turn-error panels
    # Traverse direction -> Bout.bout_type criterion (see Session.filter / Bout.satisfy).
    directions = [("outbound", "H-O"), ("homebound", "O-H")]

    nicknames_swap = bl6j_mdf[bl6j_mdf["Config_label_list"].str.contains("A, A")].Nickname.tolist()
    preswap_sessions = [data[nickname][1] for nickname in nicknames_swap]
    postswap_sessions = [data[nickname][2] for nickname in nicknames_swap]

    # fig:olfaction is a turn-error story: the swap changes which turns are correct, not how
    # fast the animal runs, so the per-condition duration arrays and their curve fits were
    # never plotted and are no longer produced.
    for condition, sessions in zip(["Pre-swap", "Post-swap"], [preswap_sessions, postswap_sessions]):
        for direction, criterion in directions:
            dir_sessions = [s.filter(criterion) for s in sessions]
            err_array = utils.extract_array([s.get_bout_stats(unit="turn error rate") for s in dir_sessions],
                                            size=n_dir_traverses)
            utils.save_modular_data(f"Wildtype {condition} turn error rate {direction}", err_array, save_dir, overwrite=overwrite)
            err_df = utils.get_traverse_data_df(dir_sessions, "turn error rate")
            utils.save_curve_fit_input(f"Wildtype {condition} turn error rate {direction}", err_df,
                                       "turn error rate", n_dir_traverses, save_dir, overwrite=overwrite)

    swap_index, swap_sessions = [], []
    for pair_idx, (pre_session, post_session) in enumerate(zip(preswap_sessions, postswap_sessions)):
        for segment, session in (("pre", pre_session), ("post", post_session)):
            swap_index.append({"example": len(swap_sessions), "pair_idx": pair_idx,
                               "segment": segment})
            swap_sessions.append(session)
    swap_index = pd.DataFrame(swap_index)
    # fig:olfaction identifies the swap sessions from the manifest and draws per-bout
    # scalars from the meta table; it never walks the step or tile paths, which together
    # were by far the largest thing in the figure cache.
    for suffix, table in utils.get_example_session_tables(swap_sessions, cache="Swap example",
                                                         subset=("bout meta", "manifest")).items():
        if suffix in ("bout meta", "manifest"):
            table = table.merge(swap_index, on="example", how="left")
        utils.save_modular_data(f"Swap example {suffix}", table, save_dir, overwrite=overwrite)

    # === Swap turn-error post-pre difference (first 10 post-swap - last 10 pre-swap), by direction ===
    n_window = 10
    swap_gap = (0, 1)
    diff_dict = {}
    gap_points_dict = {}
    for direction, criterion in directions:
        rows = []
        for pre_session, post_session in zip(preswap_sessions, postswap_sessions):
            animal = pre_session.name.split("_")[0]
            pre_values = pre_session.filter(criterion).get_bout_stats("turn error rate")[-n_window:]
            post_values = post_session.filter(criterion).get_bout_stats("turn error rate")[:n_window]
            if len(pre_values) == 0 or len(post_values) == 0:
                # Paired animals only: a mouse that never traversed after the swap has no
                # post value, and its pre values would bias the pre mean.
                print(f"  {direction}: {animal} skipped (no traverses on one side of the swap)")
                continue
            # Estimator contract: Day 0 = pre rows, Day 1 = post rows
            rows += [(animal, 0, value, "Wildtype") for value in pre_values]
            rows += [(animal, 1, value, "Wildtype") for value in post_values]
        diff_df = pd.DataFrame(rows, columns=["Animal", "Day", "Value", "Genotype"])
        observed_diff, (low, high) = utils.post_pre_difference(diff_df, n_iterations=1000, seed=args.seed)
        diff_dict[direction.capitalize()] = [(swap_gap, observed_diff, low, high)]
        animal_means = diff_df.pivot_table(index="Animal", columns="Day", values="Value",
                                           aggfunc="mean").rename(columns={0: "PreMean", 1: "PostMean"})
        animal_means = animal_means.reset_index().rename_axis(columns=None)
        animal_means["Day"] = 1
        animal_means["SessionDiff"] = animal_means.PostMean - animal_means.PreMean
        animal_means["Genotype"] = "Wildtype"
        gap_points_dict[direction.capitalize()] = [
            (swap_gap, animal_means[["Animal", "Day", "PreMean", "PostMean", "SessionDiff", "Genotype"]])]

    utils.save_modular_data("Wildtype swap turn error rate post-pre difference", diff_dict, save_dir, overwrite=overwrite)
    utils.save_modular_data("Wildtype swap turn error rate gap data points", gap_points_dict, save_dir, overwrite=overwrite)

if __name__ == "__main__":
    main()
