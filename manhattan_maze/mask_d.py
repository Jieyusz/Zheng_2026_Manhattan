"""Hardcoded Mask-D analysis annotations (corridor indices, biclique groups, key
transitions) plus small layout/color helpers.
"""
import numpy as np

class MaskDSpec:
    """
    Hardcoded special parameters for Mask D analysis (corridor topology + layout).
    """
    def __init__(self, bottleneck_corridor_indices = None, biclique_1_corridor_indices = None,
                 biclique_1_groups = None, biclique_2_corridor_indices = None, biclique_2_groups = None, shortest_path_corridor_indices = None,
                 unvisited_corridors = None, out_corridor=None, home_corridor=None, out_key_transitions = None, home_key_transitions=None):
        """
        Initialize the Mask-D special parameters; defaults encode the standard layout.
        """
        if bottleneck_corridor_indices is None:
            bottleneck_corridor_indices = [1]
        if biclique_1_corridor_indices is None:
            biclique_1_corridor_indices = [5, 13, 3, 15, 7, 17, 9, 19, ]
        if biclique_1_groups is None:
            biclique_1_groups = [[5, 3, 7, 9], [ 13, 15, 17, 19,]]
        if biclique_2_corridor_indices is None:
            biclique_2_corridor_indices = [ 12, 4, 18, 6, 20,8, 14, 2] # interleaving corridor for visualization
        if biclique_2_groups is None:
            biclique_2_groups = [[14, 18, 20, 12,], [4, 6, 8, 2],]
        if shortest_path_corridor_indices is None:
            shortest_path_corridor_indices = [5, 19, 1, 12, 2, 16]
        if unvisited_corridors is None:
            unvisited_corridors = [0, 10, 11, 21]
        if out_corridor is None:
            out_corridor = [16]
        if home_corridor is None:
            home_corridor = [5]
        if out_key_transitions is None:
            out_key_transitions = [[19, 1], [1, 12], [2, 16]]
        if home_key_transitions is None:
            home_key_transitions = [[12, 1], [1, 19]]


        self.bottleneck_corridor_indices = bottleneck_corridor_indices
        self.biclique_1_corridor_indices = biclique_1_corridor_indices
        self.biclique_1_groups = biclique_1_groups
        self.biclique_2_corridor_indices = biclique_2_corridor_indices
        self.biclique_2_groups = biclique_2_groups
        self.shortest_path_corridor_indices = shortest_path_corridor_indices
        self.unvisited_corridors = unvisited_corridors
        self.plot_corridor_order = biclique_1_corridor_indices + bottleneck_corridor_indices + biclique_2_corridor_indices + out_corridor # leave out the unvisited corridors
        self.corridor_index_order = self.plot_corridor_order + unvisited_corridors

        self.shortest_path_corridor_order = [self.corridor_index_order.index(i) for i in shortest_path_corridor_indices]
        self.corridor_order_operator_array = np.argsort(self.corridor_index_order)
        self.out_corridor = out_corridor
        self.home_corridor = home_corridor
        self.out_key_transitions = out_key_transitions
        self.home_key_transitions = home_key_transitions

        self.corridor_color_indices_dict = {"Biclique 1": ("tab:blue", np.ravel(self.biclique_1_corridor_indices)),
                                            "Biclique 2": ("tab:orange", np.ravel(self.biclique_2_corridor_indices)),
                                            "Bottleneck": ("black", np.ravel(self.bottleneck_corridor_indices)),
                                            "Unvisited": ("tab:grey", np.ravel(self.unvisited_corridors)),
                                            "Shortest Path": ("black", np.ravel(self.shortest_path_corridor_indices)),
                                            "Out": ("black", np.ravel(out_corridor)),
                                            "Home": ("black", np.ravel(home_corridor))}
        self.out_node_set = (19, 1, [3, 7, 9]) # start node, goal node,  control nodes
        self.home_node_set = (12, 1, [4, 6, 8])

