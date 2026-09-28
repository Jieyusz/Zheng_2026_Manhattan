"""
Generate the acortical over-days memory figure data (fig:ac_mem_gen, fig:ac_mem_supp).

Computes the across-day retention metrics for acortical mice on Masks A/D/O and the
example-animal memory traces shown in the memory panels.

Saved keys
----------
"Control Mask A {metric} relative ratio|gap data points" : MERGED Control+Wildtype cohort (ratio re-estimated over pooled sessions; gap-data Genotype column keeps the source cohort).
"{gt} Mask A {metric} relative ratio" / "{gt} Mask A {metric} gap data points" : across-day retention ratios + per-animal points
                                                        (un-pooled arms only where a consumer reads them; see UNPOOLED_* below).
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
    n_first_traverses = 10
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
    acortical_a_repeated = count_df[count_df.Mask=="A"].Long_term_animal_list.values[0].split(", ")
    t1_df = utils.create_t1_df(bl6j_mdf)
    wildtype_a_nicknames = t1_df[t1_df[0]=="A"].Nickname.tolist()
    wildtype_a_animals = [string.split("_")[0] for string in wildtype_a_nicknames]

    # get the duration array stored:
    def get_metric_df(animal_df, animal, metric, n_rewards=n_first_traverses):
        animal_sessions = utils.get_session_list_from_df(data, animal_df)
        # use the average of the first five as baseline:
        metric_tuple_list = []
        animal_df["Day"] = animal_df.Day - animal_df.Day.iloc[0] # reset day count to start from day 1
        for k, row in animal_df.iterrows():
            s = animal_sessions[k]
            day = row.Day
            gap = row.Gap
            sub_data_list = s.filter("traverse").get_bout_stats(metric)[:n_rewards]
            for bout, value in enumerate(sub_data_list):
                metric_tuple_list.append((animal, int(day), int(gap), bout+1, value))
        metric_df = pd.DataFrame(metric_tuple_list, columns=["Animal", "Day", "Gap", "Bout", "Value"])
        return metric_df


    day_gaps = config.MASK_A_DAY_GAPS

    # Merged reference cohort: the Control and Wildtype arms analysed as one group.
    pooled_animals = list(control_animals) + list(wildtype_a_animals)
    assert len(pooled_animals) == len(set(pooled_animals)), "an animal is in both control arms"
    pooled_source = {**{a: "Sibling" for a in control_animals},
                     **{a: "Wildtype" for a in wildtype_a_animals}}

    # === Build per-animal metric dataframe cache (duration, turn error) ===
    print("Building metric dataframe cache...")
    metric_df_cache = {}
    for animal in list(acortical_a_repeated) + list(control_animals) + list(wildtype_a_animals):
        animal_slots = utils.get_animal_df(mdf, animal)
        animal_df = animal_slots[animal_slots.Mask=="A"].reset_index(drop=True)
        if animal_df.empty:
            continue
        # Anchor the baseline on the animal's first session that actually produced traverses.
        animal_sessions = utils.get_session_list_from_df(data, animal_df)
        n_traverses = [len(animal_sessions[k].filter("traverse").get_bout_stats("duration"))
                       for k in animal_df.index]
        first_with_data = next((i for i, n in enumerate(n_traverses) if n > 0), None)
        if first_with_data is None:
            continue  # never traversed Mask A; no baseline to compare against
        if first_with_data:
            animal_df = animal_df.iloc[first_with_data:].reset_index(drop=True)
            n_traverses = n_traverses[first_with_data:]
            print(f"  {animal}: skipped {first_with_data} leading session(s) with no traverses; "
                  f"baseline is the first {n_first_traverses} traverses of the next session")
        if n_traverses[0] < n_first_traverses:
            print(f"  note: {animal} baseline session has only {n_traverses[0]} traverses "
                  f"(< {n_first_traverses}); baseline is shorter than the nominal window")
        # The retention ratio is normalised to the animal's *first encounter* with Mask A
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
        animal_df["Gap"] = animal_df["Day"].diff().fillna(0)
        metric_df_cache[animal] = {}
        for metric in ["duration", "turn error rate", "speed"]:
            metric_df_cache[animal][metric] = get_metric_df(animal_df, animal, metric)

    # === Memory-vs-gap relative ratio (bootstrap CIs) per metric and genotype ===
    # The Sibling and Wildtype arms are the *sources* of the pooled Control cohort, and the
    # manuscript panels plot Acortical against that pooled arm.
    UNPOOLED_RATIO_METRICS = {"duration", "turn error rate"}        # scripts/defense_plots.py
    UNPOOLED_GAP_METRICS = {"Wildtype": {"duration", "speed"}}      # scripts/report_panel_n.py
    POOLED_ARMS = ("Acortical", config.POOLED_CONTROL_KEY)
    for metric in ["duration", "turn error rate", "speed"]:
        for gt, animal_list in zip(["Acortical", "Sibling", "Wildtype", config.POOLED_CONTROL_KEY],
                                   [acortical_a_repeated, control_animals, wildtype_a_animals,
                                    pooled_animals]):
            ratio_list = []
            metric_list = []

            # Build combined metric dataframe for this genotype
            for animal in animal_list:
                if animal in metric_df_cache and metric in metric_df_cache[animal]:
                    animal_metric_df = metric_df_cache[animal][metric].copy()
                    animal_metric_df["Genotype"] = (pooled_source[animal]
                                                    if gt == config.POOLED_CONTROL_KEY else gt)
                    metric_list.append(animal_metric_df)

            if not metric_list:
                continue

            metric_full_df = pd.concat(metric_list, ignore_index=True)
            baseline_df = metric_full_df[metric_full_df.Day==0]

            # Bootstrap for each gap range
            gap_data_list = []
            for gap in day_gaps:
                sub_df = metric_full_df[(metric_full_df.Gap>=gap[0]) & (metric_full_df.Gap<gap[1])]
                if sub_df.empty:
                    continue
                ratio_data_df = pd.concat([baseline_df, sub_df], ignore_index=True)

                # Perform bootstrap (estimator lives in manhattan_maze.bootstrap, re-exported via utils)
                observed_ratio, (low, high) = utils.relative_performance(ratio_data_df, n_iterations=1000,
                                                                         seed=args.seed)
                ratio_list.append((gap, observed_ratio, low, high))

                # Calculate raw per-session data: for each session, divide its mean by the animal's baseline mean
                session_means = ratio_data_df.groupby(['Animal', 'Day', 'Gap']).agg({
                    'Value': 'mean',
                    'Genotype': 'first'
                }).reset_index().rename(columns={'Value': 'SessionMean'})

                # Get baseline mean for each animal
                baseline_by_animal = ratio_data_df[ratio_data_df.Day == 0].groupby('Animal').agg({
                    'Value': 'mean'
                }).reset_index().rename(columns={'Value': 'BaselineMean'})

                # Merge and calculate per-session ratios
                session_means = session_means.merge(baseline_by_animal, on='Animal', how='left')
                session_means['SessionRatio'] = session_means['SessionMean'] / session_means['BaselineMean']

                # Save aggregated session data for this gap
                gap_data_list.append((gap, session_means[['Animal', 'Day', 'SessionMean', 'BaselineMean', 'SessionRatio', 'Genotype']]))
            # Save both the ratio results and the individual data points
            if gt in POOLED_ARMS or metric in UNPOOLED_RATIO_METRICS:
                utils.save_modular_data(f"{gt} Mask A {metric} relative ratio", ratio_list, save_dir, overwrite=overwrite)
            if gt in POOLED_ARMS or metric in UNPOOLED_GAP_METRICS.get(gt, ()):
                utils.save_modular_data(f"{gt} Mask A {metric} gap data points", gap_data_list, save_dir, overwrite=overwrite)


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
            # intervals are not comparable to a full one.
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
