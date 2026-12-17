"""
Generate the endotaxis-model figure data for the algorithm figure (fig:algo) and the
Mask-D bottleneck-transition panels (fig:maskd / fig:maskd_supp).

Runs the endotaxis navigation model along the example animals' first-journey corridor
sequences (Mask A linear track and Mask D), and builds the outskirt-removed Mask-D
corridor-transition matrices / adjacency used as the schematic index space. Consumes the
``"Mask A example manifest"`` written by ``gen_wildtype_two_day_data.py``, so it runs after
the producers (``batch_generate_figure_data.py`` phase 3, alongside ``gen_curve_fits.py``).

Saved keys
----------
"Wildtype A example corridor seq"          : (T,) graph-distance-ordered corridor sequence, example Mask-A first journey.
"Wildtype A example learned adjacency Out" : list of learned corridor adjacency matrices over learning (Mask A, Out goal).
"Wildtype A example learned signal Out"    : log goal-signal over learning (Mask A, Out goal).
"Wildtype D endotaxis corridor order"      : (corridor_index_order, order_operator) for the outskirt-removed 18-corridor display space.
"Wildtype D corridor transition matrices"  : (n_sessions, size, 18, 18) directional P(start->end) in display order.
"Wildtype D {biclique 1,2} offpath choice ratios" : off-shortest-path within-biclique transitions, normalized over the 4 choices.
"Wildtype D example corridor seq"          : example Mask-D first-journey corridor sequence in display order.
"Wildtype D corridor adjacency"            : (18, 18) static reduced corridor graph in display order.
"Wildtype D example learned signal Out" / "... learned adjacency Out"
                                           : endotaxis learned signal / adjacency over learning (Mask D, Out goal).
"Mask D random walk corridor seq"          : (T,) seeded memoryless random walk Home->Out->Home on the reduced
                                             corridor graph, display order (config.ENDOTAXIS_MASK_D_RANDOM_WALK_SEED).
"Mask D random walk learned signal Out" / "... learned adjacency Out"
                                           : endotaxis learned log goal signal / adjacency along that walk
                                             (fig:algo C-E), display order.
See docs/data_contracts.md §12 for shapes/units and the consuming plot scripts.

Run (m_maze env, from scripts/, repo on PYTHONPATH):
    python gen_endotaxis.py --overwrite
Also picked up automatically by ``batch_generate_figure_data.py`` (phase 3).
"""
import manhattan_maze as mm
from manhattan_maze import utils, endotaxis
from manhattan_maze import mask_d
import argparse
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
    bl6j_mdf = mdf[mdf.Genotype=="BL6J"]
    figure_data_dict = utils.load_all_figure_data()

    # === Endotaxis model on Mask A (example animal) ===
    # Run the endotaxis learning model along the example animal's first-journey
    # corridor sequence and save the learned adjacency matrix and goal signal over
    # learning, used to illustrate the model's solution on the simple linear track.
    print("Learning Mask A")

    example_id = config.MASK_A_EXAMPLE_ID
    a_manifest = figure_data_dict["Mask A example manifest"]
    a_row = a_manifest[a_manifest.example == example_id].iloc[0]
    a_session = data[a_row.animal_name][int(a_row.session_idx)]
    a_slice = a_session.slice_by_traverse_idx(None, 1)
    a_corridor_seq = [b.get_corridor_distance_seq(goal_corridor=a_session.mask.home_corridor) for b in a_slice] # order based on graph distance
    # flatten nested list
    a_corridor_seq = np.concatenate(a_corridor_seq)
    utils.save_modular_data("Wildtype A example corridor seq", a_corridor_seq, save_dir, overwrite=overwrite)
    ga, th, endotaxis_alpha, de = config.ENDOTAXIS_LEARNING_PARAMETERS # gain, threshold, endotaxis_alpha (learning rate), decay
    a_adjcency_matrix = np.eye(10, k=-1) + np.eye(10, k=1) # adjacency matrix only for corridors
    Nsa, Msa, Gsa = endotaxis.Learn_Mouse_tr(a_adjcency_matrix, a_corridor_seq, ga, th, endotaxis_alpha, de, bi=True,
                                              goal=config.ENDOTAXIS_MASK_A_GOAL_CORRIDOR)
    utils.save_modular_data("Wildtype A example learned adjacency Out", Msa, save_dir, overwrite=overwrite)

    Ssa = [g[0] @ endotaxis.map_lin(M, ga) for g, M in zip(Gsa, Msa)]  # compute all the goal signals
    Ssa = np.minimum(Ssa, 1.0)  # saturate at 1.0
    Ssa = np.log(Ssa+0.1)
    utils.save_modular_data("Wildtype A example learned signal Out", Ssa, save_dir, overwrite=overwrite)

    # === Endotaxis model on Mask D (example animal, Out and Home goals) ===
    print("Learning Mask D")
    d_example_id = config.MASK_D_EXAMPLE_ID
    # Use the Mask D example session (fig:maskd B, fig:maskd_supp H). Resolved by nickname,
    # exactly as gen_wildtype_d_data.py exports it: the `[-3:]` slice this used to take is
    # positional over a cohort that grows with each recovered recording, so the two
    # producers would have silently disagreed about which mouse `example 1` is.
    wildtype_d_sessions = utils.get_wildtype_d_sessions(data, mdf)
    d_example_rows = utils.pin_example_rows([s.name for s in wildtype_d_sessions],
                                            config.MASK_D_EXAMPLE_ANIMALS, "Mask D")
    example_session = wildtype_d_sessions[d_example_rows[d_example_id]]
    example_slice = example_session.slice_by_traverse_idx(None, 1) # get the first two journeys
    corridor_seq = endotaxis.extract_corridor_seq(example_slice)

    maskd_special_params = mask_d.MaskDSpec() # use the corridor to order
    corridor_index_order = endotaxis.remove_out_skirt(maskd_special_params.plot_corridor_order)
    order_operator = np.argsort(corridor_index_order) # use this order operator to sort the results
    utils.save_modular_data("Wildtype D endotaxis corridor order", (corridor_index_order, order_operator), save_dir, overwrite=overwrite)

    d_transition_matrices = utils.get_d_transition_matrices(
        wildtype_d_sessions, size=50, corridor_order=maskd_special_params.plot_corridor_order)
    utils.save_modular_data("Wildtype D corridor transition matrices", d_transition_matrices, save_dir, overwrite=overwrite)
    # Off-shortest-path within-biclique choice ratios (3x3x2 per biclique).  Only the
    # normalized form is cached: the panel reads choice ratios, and the raw transition
    # counts it would be derived from are already in "Wildtype D corridor transition
    # matrices".
    for biclique_name, biclique_groups in [("biclique 1", maskd_special_params.biclique_1_groups),
                                           ("biclique 2", maskd_special_params.biclique_2_groups)]:
        # Choice ratios: transitions normalized over the 4 possible choices from each
        offpath_choice_ratios = utils.select_biclique_offpath_transitions(
            d_transition_matrices, biclique_groups,
            maskd_special_params.shortest_path_corridor_indices, maskd_special_params.plot_corridor_order,
            normalize=True)
        utils.save_modular_data(f"Wildtype D {biclique_name} offpath choice ratios",
                                offpath_choice_ratios, save_dir, overwrite=overwrite)
    utils.save_modular_data("Wildtype D example corridor seq", order_operator[corridor_seq], save_dir, overwrite=overwrite)
    mask_d_wo_skirt = data.masks["D"].remove_outskirts()
    # Static reduced corridor adjacency in display order — backdrop graph for the
    # bottleneck-transition schematic (plot_d_full / plot_d_supp).
    corridor_adjacency = mask_d_wo_skirt.corridors_adj_mat[np.ix_(corridor_index_order, corridor_index_order)]
    utils.save_modular_data("Wildtype D corridor adjacency", corridor_adjacency, save_dir, overwrite=overwrite)

    # === Endotaxis on a seeded memoryless random walk (fig:algo C-E) ===
    # A model-only input in place of a mouse trajectory: one outbound and one homebound journey,
    # sorties included, whose lengths match the beta=0.5 expected first-passage times. Run in
    # display order throughout (endotaxis is label-equivariant; the seed's walk is not).
    rw_home = int(order_operator[config.ENDOTAXIS_MASK_D_HOME_CORRIDOR])
    rw_out = int(order_operator[config.ENDOTAXIS_MASK_D_OUT_CORRIDOR])
    rw_seq = endotaxis.random_walk_journeys(corridor_adjacency, rw_home, rw_out,
                                            seed=config.ENDOTAXIS_MASK_D_RANDOM_WALK_SEED)
    _, rw_Ms, rw_Gs = endotaxis.Learn_Mouse_tr(np.asarray(corridor_adjacency, dtype=float), rw_seq,
                                               ga, th, endotaxis_alpha, de, bi=True, goal=rw_out)
    rw_signal = np.log(np.minimum([g[0] @ endotaxis.map_lin(M, ga) for g, M in zip(rw_Gs, rw_Ms)], 1.0) + 0.1)
    utils.save_modular_data("Mask D random walk corridor seq", rw_seq, save_dir, overwrite=overwrite)
    utils.save_modular_data("Mask D random walk learned signal Out", rw_signal, save_dir, overwrite=overwrite)
    utils.save_modular_data("Mask D random walk learned adjacency Out", np.asarray(rw_Ms),  # (T, 18, 18) -> .npy
                            save_dir, overwrite=overwrite)
    home_corr = config.ENDOTAXIS_MASK_D_HOME_CORRIDOR # when outskirt is removed
    goal_corr = config.ENDOTAXIS_MASK_D_OUT_CORRIDOR
    # learn
    # Only the Out-goal walk is plotted (fig:d_supp).  The Home-goal walk was the mirror
    # condition; running it doubled this script's endotaxis simulation for no figure.
    for goal_name, learning_goals in zip(["Out"], [[home_corr, goal_corr]]):
        start, goal = learning_goals
        Ns, Ms, Gs = endotaxis.Learn_Mouse_tr(mask_d_wo_skirt.corridors_adj_mat, corridor_seq, ga, th, endotaxis_alpha, de, bi=True,
                                              goal=goal)
        Ss=[g[0]@endotaxis.map_lin(M,ga) for g,M in zip(Gs,Ms)] # compute all the goal signals
        Ss=np.minimum(Ss,1.0) # saturate at 1.0
        Ss = Ss[:, corridor_index_order]
        Ss = np.log(Ss+0.1)
        utils.save_modular_data(f"Wildtype D example learned signal {goal_name}", Ss, save_dir, overwrite=overwrite)
        # also save adjacency matrix
        Msd = [M[np.ix_(corridor_index_order, corridor_index_order)] for M in Ms]
        utils.save_modular_data(f"Wildtype D example learned adjacency {goal_name}", Msd, save_dir, overwrite=overwrite)


if __name__ == "__main__":
    main()
