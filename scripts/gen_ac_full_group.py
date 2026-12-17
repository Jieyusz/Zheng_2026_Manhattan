"""
Generate the full-group acortical tables: the PREREQUISITE for every acortical producer.

Every acortical session on a named mask (O, E, F, A, B, C, D) in recording order, with the
trajectory traverse count and the LED reward count, plus the per-(animal, mask) grouping that the
acortical analyses select cohorts from. The learning label is traverse-based with a 0 cutoff:
an (animal, mask) pair is "traversed" if ANY session on that mask has >= 1 traverse (H-O/O-H),
otherwise "failed". No animal is dropped here. Runs FIRST/serially in
``batch_generate_figure_data.py``; ``gen_acortical_learning.py``, ``gen_ac_generalization.py``
and ``gen_ac_mem.py`` read ``Acortical_learning_count_df.csv`` back.

Saved keys
----------
"Acortical full group sessions" : DataFrame (.parquet), one row per session. Columns:
    Animal (str), Mask (str), Order (int, 0-based recording order within the animal, named masks
    only), Day (int), Nickname (str), Session_idx (int), Rank_on_mask (int, 1-based session count
    on that mask), N_traverse (int, ``Session._n_traverse``: H-O + O-H bouts), N_rewards (int,
    ``Session._n_rewards``: LED events, both channels), Traversed (int 0/1, N_traverse > 0),
    Prior_experience (int 0/1, ``analysis.prior_experience_flags``: >= 1 traverse in an EARLIER segment on
    any layout except Mask O -- named masks AND variant layouts (AO, DT), which get no row here
    but are scanned for this flag; a mirrored copy of the row's own mask, e.g. D_flipped for D,
    does not count). Consumer: gen_ac_generalization.py (generalization cohorts, a lookup).
    Inmaze_raw_s (float, total raw in-maze time in s: summed bout durations,
    ``get_bout_stats("duration", sleep_threshold=None)``; same clock as the step times below),
    Corridor_coverage_to_first_traverse (float,
    fraction of the mask's open corridors entered up to the END of the session's first traverse
    bout (H-O or O-H, i.e. the first arrival at the reward), that traverse included; whole session
    if it has no traverse; teleport/handling bouts are not traverses and are counted; rows in
    mask-closed corridors are tracking artifacts and are ignored; NaN for a session with no bouts,
    i.e. no trajectory, e.g. 073_m1[2]).
    Consumer: plot_ac_full_group.py.
"Acortical full group first session step times" : DataFrame (.parquet), one row per tile step in
    each animal's FIRST session on Masks A-D. Columns: Animal (str), Mask (str), Step_time_s
    (float, step-completion time on the raw in-maze clock, ``utils.get_step_times_data``: bout
    time laid end to end, time in the cage between bouts excluded, no sleep threshold, since
    resting in the maze is part of the motivation readout). Binned into speed (steps / in-maze s) at render time. Consumer: plot_ac_full_group.py.
"Acortical full group mask outcome" : DataFrame (.parquet; mirrored to
    Acortical_full_group_mask_outcome.csv), one row per (animal, mask) pair the animal saw, in
    recording order of first exposure. Columns: Animal (str), Mask (str), N_sessions (int),
    N_traversed_sessions (int, sessions with >= 1 traverse), Traversed (int 0/1, any session
    traversed), Long_term (int 0/1, > 1 traversed session on the mask), N_experienced_sessions
    (int, sessions with Prior_experience), N_traversed_experienced_sessions (int, of those with
    >= 1 traverse), Experienced (int 0/1, any session after prior experience),
    Traversed_after_experience (int 0/1, any such session traversed). The reusable traversed /
    failed grouping. Consumers: plot_ac_full_group.py; the count df below.
"Acortical learning count df" : DataFrame (.parquet; mirrored to Acortical_learning_count_df.csv,
    which the acortical producers read), one row per mask, from
    ``analysis.get_mask_traverse_count_df``: Mask, Total_sessions, Animal_list, Num_animals,
    Traversed_animal_list, Num_traversed_animals, Long_term_animal_list, Num_long_term_animals,
    Experienced_animal_list, Num_experienced_animals,
    Experienced_traversed_animal_list, Num_experienced_traversed_animals. For Mask D these ARE
    the generalization cohort (introduced after prior experience) and its traversed subset.
Acortical_animal_learned_masks_df.csv : traversed / failed / unseen masks per animal (CSV only;
    read by people, not by the figure pipeline). See docs/data_contracts.md.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_ac_full_group.py --overwrite
"""
import argparse
import numpy as np
import pandas as pd
import manhattan_maze as mm
from manhattan_maze import analysis, utils
import config


def corridor_coverage_to_first_traverse(session):
    """Fraction of the mask's open corridors (adjacency degree > 0) entered up to the first traverse.

    Bouts are counted up to and including the session's first traverse (H-O or O-H), so the window
    ends at the first arrival at the reward. A session without a traverse counts every bout.
    NaN for a session with no bouts (no trajectory to measure).
    """
    if not session.bouts:
        return np.nan
    open_corridors = set(np.flatnonzero(np.asarray(session.mask.corridors_adj_mat).sum(axis=1) > 0).tolist())
    visited = set()
    for bout in session.bouts:
        visited |= set(bout.corridors_df.corridor.tolist())
        if str(bout.bout_type) in ("H-O", "O-H"):
            break
    return len(visited & open_corridors) / len(open_corridors)


def main():
    parser = argparse.ArgumentParser(description="Generate figure data")
    parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()

    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    mdf = data.metadata
    acortical_mdf = mdf[mdf.Genotype == "HO"]

    rows, step_frames = [], []
    for animal in acortical_mdf.Animal.unique():
        # ALL layout segments, sorted by (Day, Session_idx): variant layouts (AO, DT, D_flipped)
        # get no row of their own but their traverses count as prior experience.
        animal_df = analysis.get_animal_df(acortical_mdf, animal)
        segments = [(row, data[row.Nickname][row.Session_idx]) for row in animal_df.itertuples()]
        prior_flags = analysis.prior_experience_flags([row.Mask for row, _ in segments],
                                                      [s._n_traverse for _, s in segments])
        seen_masks = set()
        order = 0
        for (row, session), prior in zip(segments, prior_flags):
            if row.Mask not in config.NAMED_MASKS:
                continue
            # raw in-maze clock (no sleep threshold) for BOTH the end time and the step times, so
            # the speed denominator and the step point process share one clock
            inmaze_s = float(np.sum(session.get_bout_stats(unit="duration", sleep_threshold=None)))
            rows.append(dict(Animal=animal, Mask=row.Mask, Order=order, Day=int(row.Day),
                             Nickname=row.Nickname, Session_idx=int(row.Session_idx),
                             N_traverse=int(session._n_traverse), N_rewards=int(session._n_rewards),
                             Traversed=int(session._n_traverse > 0), Prior_experience=int(prior),
                             Inmaze_raw_s=inmaze_s,
                             Corridor_coverage_to_first_traverse=corridor_coverage_to_first_traverse(session)))
            order += 1
            if row.Mask in config.MAIN_MASKS and row.Mask not in seen_masks:  # first session on mask
                step_times = utils.get_step_times_data(session, unit="tile").step_time_s.to_numpy()
                step_frames.append(pd.DataFrame(dict(Animal=animal, Mask=row.Mask, Step_time_s=step_times)))
            seen_masks.add(row.Mask)
    session_df = pd.DataFrame(rows)
    session_df.insert(6, "Rank_on_mask", session_df.groupby(["Animal", "Mask"]).cumcount() + 1)
    step_df = pd.concat(step_frames, ignore_index=True)
    print(f"Acortical full group: {session_df.Animal.nunique()} animals, {len(session_df)} sessions, "
          f"{len(step_df)} first-session steps on Masks {config.MAIN_MASKS}")

    # (animal, mask) grouping: traversed = any session on the mask with >= 1 traverse (0 cutoff)
    outcome_df = (session_df.groupby(["Animal", "Mask"], sort=False)
                  .agg(N_sessions=("Traversed", "size"), N_traversed_sessions=("Traversed", "sum"))
                  .reset_index())
    outcome_df["Traversed"] = (outcome_df.N_traversed_sessions > 0).astype(int)
    outcome_df["Long_term"] = (outcome_df.N_traversed_sessions > 1).astype(int)
    # prior-experience grouping (generalization cohorts; see analysis.prior_experience_flags)
    session_df["_trav_exp"] = session_df.Traversed * session_df.Prior_experience
    exp_agg = (session_df.groupby(["Animal", "Mask"], sort=False)
               .agg(N_experienced_sessions=("Prior_experience", "sum"),
                    N_traversed_experienced_sessions=("_trav_exp", "sum")).reset_index())
    session_df = session_df.drop(columns="_trav_exp")
    outcome_df = outcome_df.merge(exp_agg, on=["Animal", "Mask"], how="left", validate="one_to_one")
    outcome_df["Experienced"] = (outcome_df.N_experienced_sessions > 0).astype(int)
    outcome_df["Traversed_after_experience"] = (outcome_df.N_traversed_experienced_sessions > 0).astype(int)
    count_df = analysis.get_mask_traverse_count_df(outcome_df, config.NAMED_MASKS)
    print(count_df[["Mask", "Num_animals", "Num_traversed_animals", "Num_long_term_animals",
                    "Num_experienced_animals", "Num_experienced_traversed_animals"]].to_string(index=False))

    save_dir = config.SAVE_DIR
    for key, table in [("Acortical full group sessions", session_df),
                       ("Acortical full group first session step times", step_df),
                       ("Acortical full group mask outcome", outcome_df),
                       ("Acortical learning count df", count_df)]:
        utils.save_modular_data(key, table, save_dir, overwrite=args.overwrite)
    # plain-CSV mirrors (same overwrite rule as the modular copies)
    for name, table in [("Acortical_full_group_mask_outcome", outcome_df),
                        ("Acortical_learning_count_df", count_df),
                        ("Acortical_animal_learned_masks_df", analysis.get_animal_learning_masks_df(count_df))]:
        csv_path = save_dir / f"{name}.csv"
        if args.overwrite or not csv_path.exists():
            table.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
