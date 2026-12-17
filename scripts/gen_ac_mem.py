"""
Generate the acortical over-days memory figure data (fig:ac_mem_gen, fig:ac_mem_supp).

Computes the across-day retention metrics for acortical mice on Masks A/D/O and the
example-animal memory traces shown in the memory panels.

Saved keys
----------
"Control Mask A {metric} post-pre difference|gap data points" : MERGED Control+Wildtype cohort (difference re-estimated over pooled sessions; gap-data Genotype column keeps the source cohort).
"{gt} Mask A {duration|turn error rate} post-pre difference" / "... gap data points" : first 10 traverses after a gap minus
                                                        the last 10 of the session before it + one point per gap; gaps
                                                        with < 10 traverses on either side are left out
                                                        (gt = Acortical, Sibling, Wildtype, Control).
"{gt} Mask A {duration|turn error rate|speed} relative ratio" / "... relative ratio data points" : Acortical and pooled
                                                        Control only; first 10 traverses of each post-gap session /
                                                        first 10 of the animal's Day-1 session (fig:ac_mem_supp C, E).
"Acortical Mask A example memory duration|speed|turn error rate|days" : example-animal Mask-A memory traces.
"Acortical mem traverse example {bout steps|bout meta}" : flat per-bout tables
                                                                       for the first-traverse examples
                                                                       (.parquet); `label` is the *day*.
"Acortical Mask O memory intervals"                                   : Mask-O baseline memory summaries.
See docs/data_contracts.md §12.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_ac_mem.py --overwrite [--seed 0]
"""
import manhattan_maze as mm
from manhattan_maze import utils
from manhattan_maze import mask_d
import argparse
import pandas as pd
import numpy as np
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
    acortical_mdf = mdf[mdf.Genotype=="HO"]
    control_mdf = mdf[mdf.Genotype=="WT"]
    maskd_special_params = mask_d.MaskDSpec()
    n_rewards = 20
    n_window = 10  # traverses on each side of a gap: last 10 before, first 10 after
    OTHER_PATH_GRAPH_MASKS = ("B", "C")
    bl6j_mdf = mdf[mdf.Genotype=="BL6J"]

    # === Example acortical animal: Mask A memory across repeated days (animal 683) ===
    # Per-session traverse duration and turn-error arrays across the repeated Mask-A
    # days for the example memory-retention panel, with the day index of each session.
    # Example animal for memory of Mask A:
    a_memory_sessions, a_days = utils.get_animal_repeated_mask_sessions(data, acortical_mdf, animal="683", mask_name="A")
    # get duration array:
    a_memory_durations = [s.filter("traverse").get_bout_stats("duration") for s in a_memory_sessions]
    a_memory_turns = [s.filter("traverse").get_bout_stats("turn error rate") for s in a_memory_sessions]
    a_memory_speed = [s.filter("traverse").get_bout_stats("speed") for s in a_memory_sessions]
    a_memory_duration_array = utils.extract_array(a_memory_durations, size=n_rewards)
    a_memory_turn_array = utils.extract_array(a_memory_turns, size=n_rewards)
    a_memory_speed_array = utils.extract_array(a_memory_speed, size=n_rewards)
    utils.save_modular_data("Acortical Mask A example memory duration", a_memory_duration_array,  save_dir, overwrite=overwrite)
    utils.save_modular_data("Acortical Mask A example memory turn error rate", a_memory_turn_array, save_dir, overwrite=overwrite)
    utils.save_modular_data("Acortical Mask A example memory days", a_days, save_dir, overwrite=overwrite)
    utils.save_modular_data("Acortical Mask A example memory speed", a_memory_speed_array, save_dir, overwrite=overwrite)

    # Get trends for first hour reward over days.
    control_animals = control_mdf.Animal.unique()
    acortical_animals = acortical_mdf.Animal.unique()

    # === Example first-traverse trajectories across day ranges (memory illustration) ===
    # Pick the first traverse of a couple of sessions in each day-gap range to show
    # how the retained path looks immediately, after ~weeks, and after ~months.
    # generate traverse examples for visualization
    a_first_traverses = []
    a_day_ranges = [(1, 2), (7, 28), (28, 100)]
    for day_range in a_day_ranges:
        # find the first index of a_days in this range
        indices = np.where((a_days >= day_range[0]) & (a_days < day_range[1]))[0]
        # get the corresponding session and the first traverse
        # pick the first two:
        for idx in indices[:2]:
            session = a_memory_sessions[idx]
            first_traverse = session.filter("traverse")[0]
            a_first_traverses.append((a_days[idx], first_traverse))

    # add day 1:
    memory_example_traverses = [(a_days[0], a_memory_sessions[0].filter("traverse")[0])]+a_first_traverses
    # The same traverses as flat per-bout/per-tile tables. Here the meta
    # table's `label` column holds the *day* each traverse came from, not a traverse index
    # -- which is why the column is generically named.
    for suffix, table in utils.get_example_bout_tables(
            memory_example_traverses, cache="Acortical mem traverse example",
            subset=("bout steps", "bout meta")).items():
        utils.save_modular_data(f"Acortical mem traverse example {suffix}", table, save_dir,
                                overwrite=overwrite)

    # === Cohorts for the Mask-A memory-vs-gap analysis (acortical / control / wildtype) ===
    count_df = pd.read_csv(f"{save_dir}/Acortical_learning_count_df.csv")
    # Long_term = > 1 session on Mask A with >= 1 traverse (gen_ac_full_group.py)
    acortical_a_repeated = count_df[count_df.Mask=="A"].Long_term_animal_list.values[0].split(", ")
    t1_df = utils.create_t1_df(bl6j_mdf)
    wildtype_a_nicknames = t1_df[t1_df[0]=="A"].Nickname.tolist()
    wildtype_a_animals = [string.split("_")[0] for string in wildtype_a_nicknames]

    def get_gap_event_df(animal_sessions, animal_df, animal, metric):
        """Per-traverse rows around every gap: last ``n_window`` traverses of the session
        before it (Side "pre") and first ``n_window`` of the session after it (Side "post").
        ``Day`` is the post-gap session's day; same-day session pairs (Gap 0) are not gaps.
        A gap counts only if both sessions have at least ``n_window`` traverses, so each side
        is a full ``n_window``-traverse mean rather than a few traverses of a short session."""
        rows = []
        for k in range(1, len(animal_df)):
            gap = int(animal_df.Gap.iloc[k])
            if gap < 1:
                continue
            pre_all = animal_sessions[k - 1].filter("traverse").get_bout_stats(metric)
            post_all = animal_sessions[k].filter("traverse").get_bout_stats(metric)
            if len(pre_all) < n_window or len(post_all) < n_window:
                if metric == "duration":  # report once per gap, not once per metric
                    print(f"  skipped gap {animal} day {int(animal_df.Day.iloc[k - 1])}->"
                          f"{int(animal_df.Day.iloc[k])}: {len(pre_all)} pre / {len(post_all)} post "
                          f"traverses (< {n_window})")
                continue
            pre, post = pre_all[-n_window:], post_all[:n_window]
            day = int(animal_df.Day.iloc[k])
            rows += [(animal, day, gap, "pre", value) for value in pre]
            rows += [(animal, day, gap, "post", value) for value in post]
        return pd.DataFrame(rows, columns=["Animal", "Day", "Gap", "Side", "Value"])

    def get_first_n_df(animal_sessions, animal_df, animal, metric):
        """First ``n_window`` traverses of every session, for the Day-1 relative ratio."""
        metric_tuple_list = []
        for k, row in animal_df.iterrows():
            sub_data_list = animal_sessions[k].filter("traverse").get_bout_stats(metric)[:n_window]
            for bout, value in enumerate(sub_data_list):
                metric_tuple_list.append((animal, int(row.Day), int(row.Gap), bout+1, value))
        return pd.DataFrame(metric_tuple_list, columns=["Animal", "Day", "Gap", "Bout", "Value"])


    day_gaps = config.MASK_A_DAY_GAPS

    # Merged reference cohort: the Control and Wildtype arms analysed as one group.
    pooled_animals = list(control_animals) + list(wildtype_a_animals)
    assert len(pooled_animals) == len(set(pooled_animals)), "an animal is in both control arms"
    pooled_source = {**{a: "Sibling" for a in control_animals},
                     **{a: "Wildtype" for a in wildtype_a_animals}}

    # === Build per-animal metric dataframe cache (duration, turn error) ===
    print("Building metric dataframe cache...")
    metric_df_cache = {}
    first_n_cache = {}  # first n_window traverses per session, for the Day-1 relative ratio
    DIFF_METRICS = ("duration", "turn error rate")
    RATIO_METRICS = ("duration", "turn error rate", "speed")
    for animal in list(acortical_a_repeated) + list(control_animals) + list(wildtype_a_animals):
        animal_slots = utils.get_animal_df(mdf, animal)
        animal_df = animal_slots[animal_slots.Mask=="A"].reset_index(drop=True)
        if animal_df.empty:
            continue
        # Start the animal's Mask-A history at its first session that produced traverses.
        animal_sessions = utils.get_session_list_from_df(data, animal_df)
        n_traverses = [len(animal_sessions[k].filter("traverse").get_bout_stats("duration"))
                       for k in animal_df.index]
        first_with_data = next((i for i, n in enumerate(n_traverses) if n > 0), None)
        if first_with_data is None:
            continue  # never traversed Mask A; no gaps to compare across
        if first_with_data:
            animal_df = animal_df.iloc[first_with_data:].reset_index(drop=True)
            animal_sessions = animal_sessions[first_with_data:]
            print(f"  {animal}: skipped {first_with_data} leading session(s) with no traverses")
        # Cohort filter: the animal's first traversed Mask A must be path-graph naive
        baseline_row = animal_df.iloc[0]
        ordered_slots = animal_slots.sort_values(["Day", "Session_idx"]).reset_index(drop=True)
        baseline_pos = ordered_slots.index[(ordered_slots.Nickname == baseline_row.Nickname)
                                           & (ordered_slots.Mask == "A")
                                           & (ordered_slots.Day == baseline_row.Day)]
        if len(baseline_pos):
            prior_path_graph = [m for m in ordered_slots.iloc[:baseline_pos[0]].Mask
                                if m in OTHER_PATH_GRAPH_MASKS]
            if prior_path_graph:
                print(f"  EXCLUDED {animal}: learned {sorted(set(prior_path_graph))} before its "
                      f"first traversed Mask A ({baseline_row.Nickname}, day "
                      f"{int(baseline_row.Day)}), so its baseline is not path-graph naive")
                continue
        animal_df["Day"] = animal_df.Day - animal_df.Day.iloc[0]  # day count starts at 0
        animal_df["Gap"] = animal_df["Day"].diff().fillna(0)
        metric_df_cache[animal] = {}
        for metric in DIFF_METRICS:
            metric_df_cache[animal][metric] = get_gap_event_df(animal_sessions, animal_df, animal, metric)
        first_n_cache[animal] = {metric: get_first_n_df(animal_sessions, animal_df, animal, metric)
                                 for metric in RATIO_METRICS}

    # === Memory-vs-gap post-pre difference (bootstrap CIs) per metric and genotype ===
    # The Sibling and Wildtype arms are the *sources* of the pooled Control cohort, and the
    # manuscript panels plot Acortical against that pooled arm.
    POOLED_ARMS = ("Acortical", config.POOLED_CONTROL_KEY)
    for metric in DIFF_METRICS:
        for gt, animal_list in zip(["Acortical", "Sibling", "Wildtype", config.POOLED_CONTROL_KEY],
                                   [acortical_a_repeated, control_animals, wildtype_a_animals,
                                    pooled_animals]):
            diff_list = []

            # Build combined metric dataframe for this genotype
            metric_list = []
            for animal in animal_list:
                if animal in metric_df_cache and metric in metric_df_cache[animal]:
                    animal_metric_df = metric_df_cache[animal][metric].copy()
                    animal_metric_df["Genotype"] = (pooled_source[animal]
                                                    if gt == config.POOLED_CONTROL_KEY else gt)
                    metric_list.append(animal_metric_df)

            if not metric_list:
                continue

            metric_full_df = pd.concat(metric_list, ignore_index=True)

            # Bootstrap for each gap range
            gap_data_list = []
            for gap in day_gaps:
                sub_df = metric_full_df[(metric_full_df.Gap>=gap[0]) & (metric_full_df.Gap<gap[1])]
                if sub_df.empty:
                    continue
                # Estimator contract: Day 0 = pre rows. Every pre-gap session is its own
                # resampling unit, keyed by the post-gap day it precedes.
                is_pre = sub_df.Side == "pre"
                boot_df = pd.DataFrame({
                    "Animal": sub_df.Animal.where(~is_pre, sub_df.Animal + "|pre" + sub_df.Day.astype(str)),
                    "Day": sub_df.Day.where(~is_pre, 0),
                    "Value": sub_df.Value})
                # Estimator lives in manhattan_maze.bootstrap, re-exported via utils
                observed_diff, (low, high) = utils.post_pre_difference(boot_df, n_iterations=1000,
                                                                       seed=args.seed)
                diff_list.append((gap, observed_diff, low, high))

                # One point per gap: post-gap mean minus the pre-gap mean of the same animal
                session_means = sub_df.pivot_table(index=["Animal", "Day"], columns="Side",
                                                   values="Value", aggfunc="mean").reset_index()
                session_means = session_means.rename(columns={"pre": "PreMean", "post": "PostMean"})
                session_means["SessionDiff"] = session_means.PostMean - session_means.PreMean
                genotype = sub_df.drop_duplicates(["Animal", "Day"])[["Animal", "Day", "Genotype"]]
                session_means = session_means.merge(genotype, on=["Animal", "Day"], how="left")
                gap_data_list.append((gap, session_means[["Animal", "Day", "PreMean", "PostMean",
                                                          "SessionDiff", "Genotype"]]))
            # Save both the difference results and the individual data points
            utils.save_modular_data(f"{gt} Mask A {metric} post-pre difference", diff_list, save_dir, overwrite=overwrite)
            utils.save_modular_data(f"{gt} Mask A {metric} gap data points", gap_data_list, save_dir, overwrite=overwrite)


    # === Supplementary: Day-1 relative ratio (fig:ac_mem_supp C speed, E duration + turn error) ===
    # mean(first 10 traverses of a post-gap session) / mean(first 10 of the animal's Day-1
    # session): shows that later sessions start far from naive performance.
    for metric in RATIO_METRICS:
        for gt, animal_list in zip(POOLED_ARMS, [acortical_a_repeated, pooled_animals]):
            ratio_list = []
            metric_list = []
            for animal in animal_list:
                if animal in first_n_cache:
                    animal_metric_df = first_n_cache[animal][metric].copy()
                    animal_metric_df["Genotype"] = (pooled_source[animal]
                                                    if gt == config.POOLED_CONTROL_KEY else gt)
                    metric_list.append(animal_metric_df)
            if not metric_list:
                continue
            metric_full_df = pd.concat(metric_list, ignore_index=True)
            baseline_df = metric_full_df[metric_full_df.Day==0]

            gap_data_list = []
            for gap in day_gaps:
                sub_df = metric_full_df[(metric_full_df.Gap>=gap[0]) & (metric_full_df.Gap<gap[1])]
                if sub_df.empty:
                    continue
                ratio_data_df = pd.concat([baseline_df, sub_df], ignore_index=True)
                observed_ratio, (low, high) = utils.relative_performance(ratio_data_df, n_iterations=1000,
                                                                         seed=args.seed)
                ratio_list.append((gap, observed_ratio, low, high))

                # Per-session points: each session's mean over the animal's Day-1 mean
                session_means = ratio_data_df.groupby(['Animal', 'Day', 'Gap']).agg({
                    'Value': 'mean',
                    'Genotype': 'first'
                }).reset_index().rename(columns={'Value': 'SessionMean'})
                baseline_by_animal = ratio_data_df[ratio_data_df.Day == 0].groupby('Animal').agg({
                    'Value': 'mean'
                }).reset_index().rename(columns={'Value': 'BaselineMean'})
                session_means = session_means.merge(baseline_by_animal, on='Animal', how='left')
                session_means['SessionRatio'] = session_means['SessionMean'] / session_means['BaselineMean']
                gap_data_list.append((gap, session_means[['Animal', 'Day', 'SessionMean', 'BaselineMean', 'SessionRatio', 'Genotype']]))
            utils.save_modular_data(f"{gt} Mask A {metric} relative ratio", ratio_list, save_dir, overwrite=overwrite)
            utils.save_modular_data(f"{gt} Mask A {metric} relative ratio data points", gap_data_list, save_dir, overwrite=overwrite)

    # === Supplementary: Mask O overnight memory (reward intervals by gap) ===
    day_gaps = config.MASK_O_DAY_GAPS
    o_memory_intervals = []
    for gap in day_gaps:
        _, post_session_df = utils.get_session_df_by_gap_size(acortical_mdf, "O", gap_size=gap)
        # print(f"Acortical sessions: {len(acortical_df)}")
        session_list = utils.get_session_list_from_df(data, post_session_df)
        int_list = []
        for session in session_list:
            # Require a COMPLETE reward record. A session with fewer than
            # n_rewards rewards has no retention curve to plot, and its few
            # intervals are not comparable to a full one. This is what excludes
            # 830_a3: its four reward LED flashes were experimenter assistance in
            # the Mask O maze rather than rewards the animal earned, and the
            # experiment was stopped that day. Every other post-gap Mask-O
            # session has a full 20-reward record, so nothing else is affected.
            intervals = session.reward_interval_seconds
            if len(intervals) < n_rewards:
                print(f"  EXCLUDED {session.name}: incomplete Mask O reward record "
                      f"({len(intervals)} < {n_rewards} rewards)")
                continue
            int_list.append(intervals)
        array = utils.extract_array(int_list, size=n_rewards) # only take the first 10 rewards
        o_memory_intervals.append((gap, array))
    utils.save_modular_data("Acortical Mask O memory intervals", o_memory_intervals, save_dir, overwrite=overwrite)

if __name__ == "__main__":
    main()
