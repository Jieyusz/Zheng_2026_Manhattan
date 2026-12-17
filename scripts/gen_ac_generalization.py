"""
Generate the acortical/control generalization figure data (fig:ac_mem_gen, fig:ac_bc_supp, fig:ac_d_supp, fig:ac_ef_supp).

Covers generalization to new masks: the repeat-A sessions and the intermediate masks
(B/C/D/E/F). Reads two tables written by ``gen_ac_full_group.py``: the learning-count table
(Mask E/F, the Mask-D cohort = ``Experienced_animal_list``, the tiles-per-corridor learner tag)
and "Acortical full group sessions" (the per-session ``Prior_experience`` flag, a lookup).

Acortical generalization cohort (repeat A, B, C, D) = PRIOR EXPERIENCE, order-aware: a mouse
enters a mask's cohort only if it made >= 1 traverse on some layout other than Mask O -- a named
mask or a variant layout such as AO/DT -- in a segment recorded strictly BEFORE the analysed
session (``Prior_experience``; a mirrored copy of the target, ``D_flipped`` for Mask D, does not
count). The analysed session is the 2nd Mask-A session (repeat A), the first B/C session, and for
Mask D the first D session after experience that has a traverse (else the first D session after
experience: an all-NaN row that still counts the mouse as introduced to Mask D).

Only the (cohort, mask, metric) combinations a panel draws are cached -- Mask B/C are an
Acortical-only story, Mask D is a duration curve for both cohorts, and Mask E/F are
summarised by their reward-rate panels and fitted curves.

Saved keys
----------
"{gt} Mask {mask} traverse {metric}|reward intervals|sortie counts" : per-genotype per-mask summaries (gt in {Acortical, Sibling}; mask in B/C/D/E/F).
"Acortical Mask A repeat {metric}|repeat traverse {metric}"         : repeat-A within-animal comparison.
"Acortical {Mask A repeat|Mask B|Mask C} first journey forward bias" : (3, 18) first-journey beta_hat curve
                                             (x, mean, SE), same estimator as the First A curve; fig:ac_bc_supp F.
"{gt} D average traverse similarity" / "Acortical D similarity matrices" : Mask-D path-similarity (adjusted Jaccard).
"{gt} Mask D goal transition array" / "{gt} Mask D tiles per corridor" : Mask-D per-reward bottleneck-choice series + tiles-per-corridor
                                             (first journey, whole session if no traverse; the Acortical arm is the
                                             ENTIRE Mask-D cohort, rows = (traversed 0/1, tpc)).
"Acortical E traverse example {bout steps|bout meta}"            : flat per-bout tables
                                             for the Mask-E example traverses (.parquet); `label` holds the
                                             config.ACORTICAL_E_EXAMPLE_TRAVERSES index.
"Acortical Mask F reward intervals|sortie counts"                : Mask-F summaries.
"{gt} {mask} Gen {data_type}" / "Sibling D {data_type}" fit inputs : curve-fit payloads for gen_curve_fits.py.
See docs/data_contracts.md §12.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_ac_generalization.py --overwrite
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
    count_df = pd.read_csv(f"{save_dir}/Acortical_learning_count_df.csv")


    # === Generalization cohorts: mask-learning order for later masks (A..E) ===
    # Per-animal mask-order dataframes (Mask_order>0 = a later, non-first mask) for both groups.
    # Acortical rows are further restricted to PRIOR EXPERIENCE (module docstring): >= 1 traverse
    # on a non-O layout recorded strictly before the analysed session.
    control_names = control_mdf.Animal.unique().tolist()
    ac_names = sorted(acortical_mdf.Animal.unique())  # deterministic order
    # Session-level prior-experience flags, computed once by gen_ac_full_group.py (which scans every
    # layout segment, variant layouts included). A missing key raises: the table is stale.
    full_sessions = pd.read_parquet(save_dir / "Acortical full group sessions.parquet")
    prior_experience = {(n, int(i)): bool(p) for n, i, p in
                        zip(full_sessions.Nickname, full_sessions.Session_idx, full_sessions.Prior_experience)}

    def has_prior_experience(nickname, session_idx):
        return prior_experience[(nickname, int(session_idx))]

    ac_gen_df = utils.create_mask_learn_seq_df(acortical_mdf, ac_names, mask_list=["A", "B", "C", "D", "E"])
    ac_gen_df = ac_gen_df[ac_gen_df.Mask_order>0]
    # B/C are analysed at their FIRST session, so experience must precede it. Mask D's cohort comes
    # from the count df below (it may analyse a LATER D session, e.g. 780), so its rows pass through.
    ac_gen_df = ac_gen_df[[r.Mask == "D" or has_prior_experience(r.Nickname, r.Session_idx)
                           for r in ac_gen_df.itertuples()]]
    ct_gen_df = utils.create_mask_learn_seq_df(control_mdf, control_names, mask_list=["A", "B", "C", "D", "E"])
    ct_gen_df = ct_gen_df[ct_gen_df.Mask_order>0]

    # get the ones where these animals repeated Mask A the second time
    def get_a_repeat_sessions(data, m_df, animal_names, require_experience=False):
        """2nd Mask-A session per animal; with `require_experience`, only if prior experience precedes it."""
        repeat_sessions = []
        for animal in animal_names:
            repeat_df = utils.get_animal_repeated_mask_df(m_df, animal, "A").reset_index(drop=True)
            if len(repeat_df) <=1:
                continue
            if require_experience and not has_prior_experience(repeat_df.Nickname[1], repeat_df.Session_idx[1]):
                continue
            # only use the ones with more sessions
            sub_sessions = utils.get_session_list_from_df(data, repeat_df)
            repeat_sessions.append(sub_sessions[1]) # get the second session where A was repeated
        return repeat_sessions

    ac_repeat_sessions = get_a_repeat_sessions(data, acortical_mdf, ac_names, require_experience=True)
    ct_repeat_sessions = get_a_repeat_sessions(data, control_mdf, control_names)
    print(f"Acortical repeat-A cohort (prior experience): {[s.name for s in ac_repeat_sessions]}")

    # Mask-A repeat metrics: only the Acortical arm reaches a panel (fig:bc_gen_supp).  The
    # Control arm still repeats Mask A and still gets a curve-fit input below (the
    # cross-genotype ratios need it), but no figure plots its per-traverse arrays.
    for metric in ["duration", "turn error rate", "corridor error rate"]:  # rate = per-step non-progress fraction
        metric_array = utils.extract_array([s.filter("traverse").get_bout_stats(unit=metric) for s in ac_repeat_sessions], size=n_rewards)
        utils.save_modular_data(f"Acortical Mask A repeat traverse {metric}", metric_array, save_dir, overwrite=overwrite)
    for metric in ["reward intervals", "sortie counts"]:
        metric_array = utils.extract_array([s.get_slice_stats(unit=metric) for s in ac_repeat_sessions], size=n_rewards)
        utils.save_modular_data(f"Acortical Mask A repeat {metric}", metric_array, save_dir, overwrite=overwrite)

    # extract list of traverse duration
    ac_bcd_session_list = []
    ct_bcd_session_list = []
    for mask in ["B", "C", "D"]:
        session_df = ac_gen_df[ac_gen_df.Mask == mask]
        print(session_df)
        sessions = utils.get_session_list_from_df(data, session_df)
        ac_bcd_session_list.append(sessions)
        ct_sessions = utils.get_session_list_from_df(data, ct_gen_df[ct_gen_df.Mask==mask])
        ct_bcd_session_list.append(ct_sessions)

    # === Acortical Mask-D cohort: introduced to D after prior experience ===
    def maskd_session_after_experience(animal):
        """The Mask-D session analysed for `animal`: its first D session preceded by prior
        experience that has >= 1 traverse, else its first D session preceded by experience
        (an all-NaN row: the mouse was introduced to Mask D but never traversed it); None if no
        D session follows experience."""
        d_df = utils.get_animal_repeated_mask_df(acortical_mdf, animal, "D").reset_index(drop=True)
        d_df = d_df[[has_prior_experience(r.Nickname, r.Session_idx) for r in d_df.itertuples()]]
        if d_df.empty:
            return None
        sessions = utils.get_session_list_from_df(data, d_df)
        return next((s for s in sessions if len(s.filter("traverse")) > 0), sessions[0])

    # Cohort = count-df Mask-D Experienced list (>= 1 D session after prior experience), sorted.
    maskd_cohort = sorted(count_df[count_df.Mask == "D"].Experienced_animal_list.values[0].split(", "))
    ac_bcd_session_list[-1] = [maskd_session_after_experience(a) for a in maskd_cohort]
    missing = [a for a, s in zip(maskd_cohort, ac_bcd_session_list[-1]) if s is None]
    assert not missing, f"count df lists {missing} as Mask-D experienced but no first-in-day D session follows experience"
    # Duration-fit / bottleneck cohort: the mice that traversed Mask D after experience.
    ac_maskd_fit_sessions = [s for s in ac_bcd_session_list[-1] if len(s.filter("traverse")) > 0]
    # guardrail: the session choice must agree with the count df's traversed-after-experience list
    maskd_traversed = set(count_df[count_df.Mask == "D"].Experienced_traversed_animal_list.values[0].split(", "))
    assert {s.name.split("_")[0] for s in ac_maskd_fit_sessions} == maskd_traversed, \
        "Mask-D fit cohort disagrees with count df Experienced_traversed_animal_list"
    print(f"Acortical Mask D cohort (prior experience): {[s.name for s in ac_bcd_session_list[-1]]}; "
          f"traversed: {len(ac_maskd_fit_sessions)} of {len(ac_bcd_session_list[-1])}")
    for mask, sessions in zip(["B", "C"], ac_bcd_session_list[:2]):
        print(f"Acortical Mask {mask} cohort (prior experience): {[s.name for s in sessions]}")

    # === Acortical first-journey forward bias on repeat A, B, C (fig:ac_bc_supp F) ===
    # Same estimator and defaults as the First A curve ("Acortical A first journey forward
    # bias", gen_acortical_learning.py), so the four curves are directly comparable. A session
    # without a traverse has no first journey and drops out inside the estimator, so each
    # curve's n is the with-traverse part of its cohort.
    for label, sessions in (("Mask A repeat", ac_repeat_sessions),
                            ("Mask B", ac_bcd_session_list[0]),
                            ("Mask C", ac_bcd_session_list[1])):
        beta_curve = utils.first_journey_forward_bias_curve(sessions)
        utils.save_modular_data(f"Acortical {label} first journey forward bias", beta_curve,
                                save_dir, overwrite=overwrite)
        n_traversed = sum(len(s.filter("traverse")) > 0 for s in sessions)
        print(f"Acortical {label} first-journey beta_hat: "
              f"{np.nanmean(beta_curve[1]):.3f} mean over x ({n_traversed}/{len(sessions)} with a traverse)")

    def first_maskd_session_with_traverses(animal):
        """First Mask-D session for `animal` containing >=1 traverse (skips an empty first
        exposure), regardless of prior experience; falls back to the first session if none has
        traverses. Used only by the entire-cohort tiles per corridor below (no criterion)."""
        sessions, _days = utils.get_animal_repeated_mask_sessions(data, acortical_mdf, animal=animal, mask_name="D")
        for s in sessions:
            if len(s.filter("traverse")) > 0:
                return s
        return sessions[0]

    for gt, session_list in zip(["Acortical", "Sibling"], [ac_bcd_session_list, ct_bcd_session_list]):
        for mask, sessions in zip(["B", "C", "D"], session_list):
            if gt == "Acortical" and mask == "D":
                sessions = ac_maskd_fit_sessions
            # Per-traverse metrics, restricted to the (cohort, mask) pairs a panel draws:
            # Mask B/C are an Acortical-only generalization story (fig:bc_gen_supp), while
            # Mask D is plotted for both cohorts but only as a duration curve
            # (fig:d_gen_supp) -- it has no scored turn-error map.
            if mask == "D":
                metrics = ["duration"]
            elif gt == "Acortical":
                metrics = ["duration", "turn error rate", "corridor error rate"]
            else:
                metrics = []
            for metric in metrics:
                metric_array = utils.extract_array([s.filter("traverse").get_bout_stats(unit=metric) for s in sessions], size=n_rewards)
                utils.save_modular_data(f"{gt} Mask {mask} traverse {metric}", metric_array, save_dir, overwrite=overwrite)
            # reward dependent arrays -- plotted for Acortical B/C/D and for Control on D only
            if gt == "Acortical" or mask == "D":
                sortie_array = utils.extract_array([s.get_slice_stats(unit="sortie counts") for s in sessions], size=n_rewards)
                utils.save_modular_data(f"{gt} Mask {mask} sortie counts", sortie_array, save_dir, overwrite=overwrite)
                interval_array = utils.extract_array([s.get_slice_stats(unit="reward intervals") for s in sessions], size=n_rewards)
                utils.save_modular_data(f"{gt} Mask {mask} reward intervals", interval_array, save_dir, overwrite=overwrite)
            # "<gt> Mask D tiles per corridor" is (re)written by the Mask-D block below, which
            # tags each row with learner status; B and C tiles-per-corridor reach no panel.
    # curve fit for all
    ac_fit_session_list = [ac_repeat_sessions] + ac_bcd_session_list[:-1] + [ac_maskd_fit_sessions]
    for gt, session_list in zip(["Acortical", "Sibling"], [ac_fit_session_list, [ct_repeat_sessions]+ct_bcd_session_list]):
        for mask, sessions in zip(["A repeat", "B", "C", "D"], session_list):
            for sub_tuple in config.CURVE_FIT_SPECS:
                data_type, params_name, _params_latex, p0, lower_bounds, upper_bounds = sub_tuple
                if data_type == "turn error rate" and mask=="D":
                    continue
                # The Mask-D genotype ratio uses "Acortical D Gen" against "Sibling D"
                # (saved in the Mask-D block below), so a "Sibling D Gen" fit has no consumer.
                if gt == "Sibling" and mask == "D":
                    continue
                td_df = utils.get_traverse_data_df(sessions, data_type)
                utils.save_curve_fit_input(f"{gt} {mask} Gen {data_type}", td_df, data_type, n_rewards, save_dir, overwrite=overwrite)

    print("Processing Mask D learning data...")
    # bias towards the bottleneck
    for gt, sessions in zip(["Acortical", "Sibling"], [ac_bcd_session_list[-1], ct_bcd_session_list[-1]]):
        choice_sessions = ac_maskd_fit_sessions if gt == "Acortical" else sessions
        bottleneck_choice = utils.extract_array([s.get_slice_stats(unit="bottleneck choice") for s in choice_sessions], size=n_rewards)
        utils.save_modular_data(f"{gt} Mask D goal transition array", bottleneck_choice, save_dir, overwrite=overwrite)
        # Tiles per corridor over the first journey (whole session if it has no traverse).
        # The Acortical arm scores the ENTIRE Mask-D cohort -- every acortical mouse that met
        # Mask D after another of Masks A-E, no learning criterion -- each by its first
        # traverse-bearing Mask-D session (else its first), the rule the learners get above.
        if gt == "Acortical":
            ac_entire_df = utils.create_mask_learn_seq_df(
                acortical_mdf, sorted(acortical_mdf.Animal.unique()), mask_list=["A", "B", "C", "D", "E"])
            ac_entire_d = ac_entire_df[(ac_entire_df.Mask == "D") & (ac_entire_df.Mask_order > 0)]
            tpc_sessions = [first_maskd_session_with_traverses(a) for a in ac_entire_d.Animal.unique()]
            print(f"Number of acortical animals in the Mask D tiles-per-corridor cohort "
                  f"(no criterion): {len(tpc_sessions)}")
        else:
            tpc_sessions = sessions
        tpc_list = [s.slice_by_traverse_idx(None, 0).get_tiles_per_corridor() for s in tpc_sessions]
        # Tag each acortical mouse with its learning label (1 = traversed Mask D, 0 = never did):
        if gt == "Acortical" and mask == "D":
            learned_animals = count_df[count_df.Mask==mask].Traversed_animal_list.values[0].split(", ")
            tpc_list =[(1, tpc) if s.name.split("_")[0] in learned_animals else (0, tpc) for tpc, s in zip(tpc_list, tpc_sessions)]
        utils.save_modular_data(f"{gt} Mask D tiles per corridor", np.array(tpc_list), save_dir, overwrite=overwrite)
        # traverse fit:
        data_type = config.CURVE_FIT_SPECS[0][0]  # only fit duration
        if gt != "Acortical":
            td_df = utils.get_traverse_data_df(sessions, data_type)
            utils.save_curve_fit_input(f"{gt} {mask} {data_type}", td_df, data_type, n_rewards, save_dir, overwrite=overwrite)

        # similarity list
        similarity_list = []
        for session in sessions:
            if len(session.filter("traverse")) == 0:
                continue
            similarity_list.append(session.get_three_traverse_similarity_matrix())
        # Only the Acortical matrices are read (report_panel_n.py); both cohorts still need
        # the list to derive the average-similarity scalar below.
        if gt == "Acortical":
            utils.save_modular_data(f"{gt} D similarity matrices", similarity_list, save_dir, overwrite=overwrite)
        # average traverse similarity:
        avg_sims = []
        for sim_tuple in similarity_list:
            avg_sims.append(utils.get_average_traverse_similarity(*sim_tuple))
        utils.save_modular_data(f"{gt} D average traverse similarity", np.array(avg_sims), save_dir, overwrite=overwrite)

    # Supplementary: Mask E and F
    # count first hour reward for mask O:
    print("Processing Mask E Supplementary data...")
    # acortical e
    acortical_e_names = count_df[count_df.Mask=="E"].Traversed_animal_list.values[0].split(", ")
    e_sub_df = acortical_mdf[acortical_mdf.Animal.isin(acortical_e_names)]
    acortical_first_e = utils.get_first_learning_session(data, e_sub_df, mask_name="E", strict_first=True,)
    control_first_e = utils.get_first_learning_session(data, control_mdf, mask_name="E", strict_first=True,)
    for gt, sessions in zip(["Acortical", "Sibling"], [acortical_first_e, control_first_e]):
        if gt == "Acortical":  # only the Acortical arm of these two summaries is plotted
            reward_ints = [s.reward_interval_seconds for s in sessions]
            # utils.drop_empty_rows: report effective n (animals with reward data), not sessions that entered E
            utils.save_modular_data(f"{gt} Mask E reward intervals", utils.drop_empty_rows(utils.extract_array(reward_ints, size=n_rewards)), save_dir, overwrite=overwrite)
            sortie_array = utils.drop_empty_rows(utils.extract_array([s.get_slice_stats(unit="sortie counts") for s in sessions], size=n_rewards))
            utils.save_modular_data(f"{gt} Mask E sortie counts", sortie_array, save_dir, overwrite=overwrite)
        # Mask E is summarised by its reward-rate panels and its fitted curve; the raw
        # per-traverse arrays and tiles-per-corridor reach no panel.
        # curve fits
        for sub_tuple in config.CURVE_FIT_SPECS:
            data_type, params_name, _params_latex, p0, lower_bounds, upper_bounds = sub_tuple
            td_df = utils.get_traverse_data_df(sessions, data_type)
            utils.save_curve_fit_input(f"{gt} Mask E Gen {data_type}", td_df, data_type, n_rewards*2, save_dir, overwrite=overwrite)

    acortical_first_f = utils.get_first_learning_session(data, e_sub_df, mask_name="F", strict_first=False, e_trained="Yes")

    # save the same thing for acortical first f
    reward_ints = [s.reward_interval_seconds for s in acortical_first_f]
    utils.save_modular_data(f"Acortical Mask F reward intervals", utils.drop_empty_rows(utils.extract_array(reward_ints, size=n_rewards)), save_dir,
                            overwrite=overwrite)
    sortie_array = utils.drop_empty_rows(utils.extract_array([s.get_slice_stats(unit="sortie counts") for s in acortical_first_f], size=n_rewards))
    utils.save_modular_data(f"Acortical Mask F sortie counts", sortie_array, save_dir, overwrite=overwrite)
    # As for Mask E: the reward-rate summaries and the fitted curve are what fig:ef_gen_supp
    # draws, so the raw per-traverse arrays and tiles-per-corridor are not cached.

    for sub_tuple in config.CURVE_FIT_SPECS:
        data_type, params_name, _params_latex, p0, lower_bounds, upper_bounds = sub_tuple
        td_df = utils.get_traverse_data_df(acortical_first_f, data_type)
        utils.save_curve_fit_input(f"Acortical F Gen {data_type}", td_df, data_type, n_rewards*2, save_dir, overwrite=overwrite)

    example_e_traverses = [(k, data[config.ACORTICAL_E_EXAMPLE_MOUSE][1].filter("traverse")[k]) for k in config.ACORTICAL_E_EXAMPLE_TRAVERSES]
    # fig:ef_gen_supp draws these traverses as paths from "bout steps", labelled from
    # "bout meta"; it needs neither the per-tile expansion nor the reload manifest.
    for suffix, table in utils.get_example_bout_tables(
            example_e_traverses, cache="Acortical E traverse example",
            subset=("bout steps", "bout meta")).items():
        utils.save_modular_data(f"Acortical E traverse example {suffix}", table, save_dir,
                                overwrite=overwrite)

if __name__ == "__main__":
    main()
