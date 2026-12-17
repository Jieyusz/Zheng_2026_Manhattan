"""
Generate the acortical/control Mask-A rapid-learning figure data (fig:ac_rapid, fig:ac_oa_supp).

Computes per-genotype (Acortical / Control) Mask-A learning metrics and the Mask-O baseline,
and stores the example sessions used for the raster/traverse panels. Bootstrap curve fitting is
deferred to ``gen_curve_fits.py`` (this script writes the ``"<base> fit input"`` payloads).

Saved keys
----------
"{gt} Mask A {data_type}"                    : per-animal Mask-A metric arrays (duration / turn error rate / speed / per-step error rates), gt in {Acortical, Sibling}.
"{gt} Mask A sortie counts|tiles per corridor" / "Acortical Mask A reward intervals" : per-animal Mask-A behavioral summaries.
                                             Tiles per corridor = first journey (whole session if no
                                             traverse); its Acortical arm is the ENTIRE strict-first
                                             cohort (no learning criterion), unlike the other arrays.
"Acortical A first journey forward bias"                         : pre-reward beta_hat curve (Acortical arm).
"Control A first journey forward bias"                           : pre-reward beta_hat curve for the MERGED (sibling + wildtype) control cohort.
"{gt} Mask O reward intervals|sortie counts|tiles per corridor" : Mask-O baseline summaries (tiles per corridor = first journey).
"Acortical A example {tile steps|bout meta|manifest}" / "Sibling A example manifest" : flat per-bout/per-tile
                                                                 tables for the raster/traverse panels
                                                                 (.parquet); the manifest's `cohort_row`
                                                                 gives each example's row in the
                                                                 whole-cohort metric arrays.
See docs/data_contracts.md §12.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_acortical_learning.py --overwrite [--seed 0]
"""
import pandas as pd
import manhattan_maze as mm
from manhattan_maze import utils
import argparse
import numpy as np
import config

# Session index of the Mask-A recording within a BL6J "a1" animal's session list. Mirrors
# a_sidx in gen_wildtype_two_day_data.py, which builds its Day-1 Mask-A sessions the same way.
WILDTYPE_A_SESSION_IDX = 1


def main():
    parser = argparse.ArgumentParser(description="Generate figure data")
    parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int, default=0,
                        help="Global numpy RNG seed. Kept for the batch-runner contract and "
                             "for reproducibility of anything downstream that draws")
    args = parser.parse_args()
    overwrite = args.overwrite
    np.random.seed(args.seed)  # global RNG only; example selection is pinned, not drawn

    ## shared paths and DataLoader configuration (see scripts/config.py)
    save_dir = config.SAVE_DIR
    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    mdf = data.metadata
    acortical_mdf = mdf[mdf.Genotype=="HO"]
    control_mdf = mdf[mdf.Genotype=="WT"]
    a_roundtrips= 10 # minimum number of roundtrips to be included in figure 2, default 15
    oe_roundtrips = 10

    print("Processing Acortical learning data...")
    # === Acortical learning summary table (which masks each animal learned) ===
    count_df = pd.read_csv(f"{save_dir}/Acortical_learning_count_df.csv")

    print("Processing Mask A learning data...")
    # === Mask A first-exposure cohorts and example sessions (acortical vs control) ===
    acortical_a_animals = count_df[count_df.Mask=="A"].Traversed_animal_list.values[0].split(", ")
    # get their first sessions
    acortical_a_sub_df = acortical_mdf[acortical_mdf.Animal.isin(acortical_a_animals)]

    acortical_first_a = utils.get_first_learning_session(data, acortical_a_sub_df, mask_name="A", strict_first=True, e_trained="No") # using the strict first a for main figure

    def learned_before_other_masks(animal, mask_name="A"):
        """Did `animal` traverse `mask_name` before meeting any other mask?

        Parameters
        ----------
        animal : str
            Animal id, as in ``acortical_mdf.Animal``.
        mask_name : str, default "A"
            Mask whose first-exposure learning is being scored.

        Returns
        -------
        bool
            True if some ``mask_name`` session before the animal's first other mask had
            >= 1 traverse (the traverse-based learning label, 0 cutoff; see gen_ac_full_group.py).
        """
        animal_df = utils.get_animal_df(acortical_mdf, animal)
        mask_seq = animal_df.Mask.to_list()
        cutoff = next((i for i, m in enumerate(mask_seq) if m not in ("O", mask_name)),
                      len(mask_seq))
        for i in range(cutoff):
            if mask_seq[i] != mask_name:
                continue
            row = animal_df.iloc[i]
            if data[row.Nickname][row.Session_idx]._n_traverse > 0:
                return True
        return False

    clean_learner = {s.name.split("_")[0]: learned_before_other_masks(s.name.split("_")[0])
                     for s in acortical_first_a}
    dropped = [a for a, ok in clean_learner.items() if not ok]
    if dropped:
        print(f"  EXCLUDED {sorted(dropped)} from the Mask-A first-exposure cohort: "
              f"traversed Mask A only after other masks")
    acortical_first_a = [s for s in acortical_first_a if clean_learner[s.name.split("_")[0]]]

    print(f"Number of acortical animals in Mask A: {len(acortical_first_a)}")
    [print(s.name) for s in acortical_first_a]

    # Tiles per corridor (fig:ac_rapid C) scores the ENTIRE first-exposure cohort -- every
    # acortical mouse that met Mask A directly after Mask O, with no learning criterion --
    # because it measures exploration before the first reward, which is defined for every
    # mouse: one that never traverses is still on its first journey when the session ends.
    acortical_first_a_entire = utils.get_first_learning_session(
        data, acortical_mdf, mask_name="A", strict_first=True, e_trained="No")
    print(f"Number of acortical animals in the Mask A tiles-per-corridor cohort (no criterion): "
          f"{len(acortical_first_a_entire)}")

    control_first_a = utils.get_first_learning_session(data, control_mdf, mask_name="A", strict_first=True, e_trained="No")
    print(f"Number of control animals in Mask A: {len(control_first_a)}")
    [print(s.name) for s in control_first_a]

    # Example sessions are pinned by ANIMAL NAME, not drawn: the cohort grows as recovered
    acortical_example_indices = utils.pin_example_rows(
        [s.name for s in acortical_first_a], config.ACORTICAL_A_EXAMPLE_ANIMALS, "Acortical A")
    acortical_a_examples = [acortical_first_a[i] for i in acortical_example_indices]
    control_example_indices = utils.pin_example_rows(
        [s.name for s in control_first_a], config.SIBLING_A_EXAMPLE_ANIMALS, "Sibling A")
    control_a_examples = [control_first_a[i] for i in control_example_indices]
    # Per-family table subsets: the Acortical examples are drawn as trajectories
    # (fig:ac_rapid) and reloaded live by the supplementary-video script, while the Control
    # examples are only ever used to colour cohort traces by example identity -- which is a
    # manifest lookup.
    for base, sessions, cohort_rows, subset in (
            ("Acortical A example", acortical_a_examples, acortical_example_indices,
             ("tile steps", "bout meta", "manifest")),
            ("Sibling A example", control_a_examples, control_example_indices,
             ("manifest",))):
        for suffix, table in utils.get_example_session_tables(sessions, cache=base,
                                                             cohort_rows=cohort_rows,
                                                             subset=subset).items():
            utils.save_modular_data(f"{base} {suffix}", table, save_dir, overwrite=overwrite)

    # === Mask A per-traverse learning curves (acortical vs control) ===
    # For each metric, build an (n_animals x n_traverses) NaN-padded array of the
    # per-traverse values; these feed the Mask-A learning-curve panels.
    # get the traverse duration and turn error data for Mask A for both groups
    # "tile/corridor error rate" = per-step non-progress fraction ([0,1], chance ~0.5).  The
    # unbounded plain-count versions these replaced are no longer written.
    # The Control arm has no corridor-error-rate panel: the corridor curve is an
    # Acortical-only comparison (fig:bc_gen_supp), while the tile-error-rate curve is
    # pooled Control+Wildtype (fig:ac_oa_supp) and so needs the Control array.
    ACORTICAL_ONLY_METRICS = {"corridor error rate"}
    for data_type in ["duration", "turn error rate", "speed",
                      "tile error rate", "corridor error rate"]:
        for gt, sessions in zip(["Acortical", "Sibling"], [acortical_first_a, control_first_a]):
            if gt != "Acortical" and data_type in ACORTICAL_ONLY_METRICS:
                continue
            traverse_data = utils.extract_array([s.filter("traverse").get_bout_stats(unit=data_type) for s in sessions], size=a_roundtrips * 2)
            utils.save_modular_data(f"{gt} Mask A {data_type}", traverse_data, save_dir, overwrite=overwrite)

    # === Mask A per-reward (journey-sliced) metrics: sorties, reward intervals, tiles/corridor ===
    # Quantities measured per reward/journey rather than per traverse, plus the
    # tiles-per-corridor scanning metric on the first journey.
    # sliced data
    for gt, sessions in zip(["Acortical", "Sibling"], [acortical_first_a, control_first_a]):
        sortie_array = utils.extract_array([s.get_slice_stats(unit="sortie counts") for s in sessions], size=a_roundtrips * 2)
        utils.save_modular_data(f"{gt} Mask A sortie counts", sortie_array, save_dir, overwrite=overwrite)
        if gt == "Acortical":  # only the Acortical reward-interval curve is plotted
            interval_array = utils.extract_array([s.get_slice_stats(unit="reward intervals") for s in sessions], size=a_roundtrips * 2)
            utils.save_modular_data(f"{gt} Mask A reward intervals", interval_array, save_dir, overwrite=overwrite)
        # tiles per corridor over the first journey (whole session if it has no traverse);
        # the Acortical arm uses the entire first-exposure cohort, not the traversed subset
        tpc_sessions = acortical_first_a_entire if gt == "Acortical" else sessions
        tpc_list = [s.slice_by_traverse_idx(None, 0).get_tiles_per_corridor() for s in tpc_sessions]
        utils.save_modular_data(f"{gt} Mask A tiles per corridor", np.array(tpc_list), save_dir, overwrite=overwrite)
        # Pre-reward first-journey directional persistence.  fig:ac_oa_supp plots Acortical
        # against the *pooled* Control+Wildtype curve computed below, not the Control-only
        # one, so the Control curve is printed as a diagnostic but not cached.
        beta_curve = utils.first_journey_forward_bias_curve(sessions)
        if gt == "Acortical":
            utils.save_modular_data(f"{gt} A first journey forward bias", beta_curve, save_dir, overwrite=overwrite)
        _beta_ok = beta_curve[1][~np.isnan(beta_curve[1])]
        print(f"{gt} Mask A first-journey beta_hat: "
              + (f"{_beta_ok[0]:.3f} -> {_beta_ok[-1]:.3f}" if _beta_ok.size else "all points empty")
              + f" ({_beta_ok.size}/{beta_curve.shape[1]} points populated, cohort n={len(sessions)})")

    # === Merged Wildtype/control Mask-A first-journey forward bias ===
    wildtype_a_sessions = [data[nn][WILDTYPE_A_SESSION_IDX]
                           for nn in utils.get_wildtype_mask_a_nicknames(mdf)]
    pooled_a_sessions = list(control_first_a) + wildtype_a_sessions
    pooled_beta = utils.first_journey_forward_bias_curve(pooled_a_sessions)
    utils.save_modular_data(f"{config.POOLED_CONTROL_KEY} A first journey forward bias",
                            pooled_beta, save_dir, overwrite=overwrite)
    _pooled_ok = pooled_beta[1][~np.isnan(pooled_beta[1])]
    print(f"{config.POOLED_CONTROL_LABEL} Mask A first-journey beta_hat: "
          + (f"{_pooled_ok[0]:.3f} -> {_pooled_ok[-1]:.3f}" if _pooled_ok.size else "all points empty")
          + f" ({_pooled_ok.size}/{pooled_beta.shape[1]} points populated, cohort "
          + f"n={len(pooled_a_sessions)} = {len(control_first_a)} Control "
          + f"+ {len(wildtype_a_sessions)} Wildtype)")

    # === Mask A exponential curve-fit results (bootstrap CIs) for duration & turn error ===
    # data_type, params_name, p0, lower_bounds, upper_bounds
    for sub_tuple in config.CURVE_FIT_SPECS:
        data_type, params_name, _params_latex, p0, lower_bounds, upper_bounds = sub_tuple
        for gt, sessions in zip(["Acortical", "Sibling"], [acortical_first_a, control_first_a]):
            data_df = utils.get_traverse_data_df(sessions, data_type)
            data_df["Genotype"] = gt
            utils.save_curve_fit_input(f"{gt} A {data_type}", data_df, data_type, a_roundtrips*2, save_dir, overwrite=overwrite)


    print("Processing Mask O Supplementary data...")
    # === Mask O supplementary: reward intervals, first-hour reward count, sorties, tiles/corridor ===
    acortical_o_sessions = utils.get_first_learning_session(data, sub_mdf=acortical_mdf[acortical_mdf.Nickname.str.contains("a1")], mask_name="O", strict_first=True)
    control_o_sessions = utils.get_first_learning_session(data, sub_mdf=control_mdf[control_mdf.Nickname.str.contains("a1")], mask_name="O", strict_first=True)

    for gt, sessions in zip(["Acortical", "Sibling"], [acortical_o_sessions, control_o_sessions]):
        int_list = [s.reward_interval_seconds for s in sessions]
        utils.save_modular_data(f"{gt} Mask O reward intervals", utils.extract_array(int_list, size=oe_roundtrips * 2),
                                save_dir, overwrite=overwrite)
        sortie_list = [s.get_slice_stats("sortie counts") for s in sessions]
        utils.save_modular_data(f"{gt} Mask O sortie counts", utils.extract_array(sortie_list, size=oe_roundtrips * 2), save_dir, overwrite=overwrite)
        # tiles per corridor over the first journey (whole session if it has no traverse)
        tpc_list = [s.slice_by_traverse_idx(None, 0).get_tiles_per_corridor() for s in sessions]
        utils.save_modular_data(f"{gt} Mask O tiles per corridor", np.array(tpc_list), save_dir, overwrite=overwrite)

if __name__ == "__main__":
    main()
