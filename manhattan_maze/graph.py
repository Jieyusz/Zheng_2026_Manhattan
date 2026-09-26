"""Graph algorithms on the maze: Floyd-Warshall, shortest paths, and Markov-walk models.

Split out of utils.py; see docs.
"""
import numpy as np
from scipy.sparse.csgraph import shortest_path

__all__ = ['floyd_warshall', 'zero_order_average_steps', 'first_order_transition_matrix', 'first_order_average_steps', 'find_shortest_path', 'find_sub_sequences', 'get_average_step_matrix']

def floyd_warshall(adj_mat):
    """
    All-pairs shortest-path distances via the Floyd–Warshall algorithm.

    Parameters
    ----------
    adj_mat : np.ndarray, shape (n, n)
        Directed adjacency matrix. ``adj_mat[i, j] = 1`` encodes a directed
        edge from node j to node i (column → row convention).

    Returns
    -------
    np.ndarray, shape (n, n)
        Shortest-path distance matrix.  ``result[i, j]`` is the minimum
        number of hops from node j to node i.  Unreachable pairs retain
        distance n (the initialisation ceiling).
    """
    n = len(adj_mat)
    shortest_path = (1 - np.eye(n)) * n - adj_mat * (n - 1)
    for node_idx in range(n):
        shortest_path = np.minimum(
            shortest_path,
            np.repeat(shortest_path[:, node_idx][..., None], n, 1)
            + np.repeat(shortest_path[node_idx, :][None, ...], n, 0),
        )
    return shortest_path


def zero_order_average_steps(A):
    """
    Mean first-passage time T[e, s] for a zero-order Markov random walk.

    Computes the expected number of steps for a walker starting at node s to
    first reach node e, assuming uniform random choice among neighbors
    (no memory of the previous step).

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Adjacency matrix of the graph.  Must have no all-zero rows or columns
        (i.e., no isolated nodes).

    Returns
    -------
    np.ndarray, shape (n, n)
        T[e, s] = expected steps from s to e.  Diagonal entries are 0.

    Notes
    -----
    Written by MM. Uses matrix inversion of the sub-transition matrix after
    removing the absorbing end node.
    """
    n=A.shape[0]
    S=A/np.sum(A,axis=0) # transition matrix
    T=[]
    for e in range(n): # index of end node
        R=np.delete(np.delete(S,e,axis=0),e,axis=1) # remove row and column e from the transition matrix
        U=np.linalg.inv(np.identity(n-1)-R.T).dot(np.ones(n-1)) # solve
        U=np.insert(U,e,0) # add the missing row back to the solution
        T+=[U] # add this as a row of T
    return np.array(T) # row index is for end nodes


def first_order_transition_matrix(A, probability=1):
    """
    Build the 2-state (non-reversing) transition matrix for a first-order walk.

    Constructs an extended state space where each state is a directed edge (j→i)
    rather than a node, encoding the constraint that the walker avoids reversing
    unless forced (a dead end).

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Adjacency matrix of the graph.  Must have no isolated nodes.
    probability : float, default 1
        Probability of continuing forward (not reversing) at each step.
        Must be > 0.

    Returns
    -------
    B : np.ndarray, shape (fm, fm)
        Column-stochastic transition matrix for the 2-state graph,
        where fm is the number of directed edges.
    node : np.ndarray, shape (n, n)
        node[i, j] = index of the 2-state node representing the step j→i.
    prec : list of list of int
        prec[i] = list of nodes that have edges into node i.
    succ : list of list of int
        succ[j] = list of nodes reachable from node j.
    pair : list of tuple[int, int]
        pair[r] = (i, j) — the directed edge j→i encoded by 2-state node r.

    Raises
    ------
    ValueError
        If ``probability`` is 0.
    """
    n = A.shape[0]
    prec = [[j for j in range(n) if A[i, j]] for i in range(n)]  # list of precursors for each state
    succ = [[i for i in range(n) if A[i, j]] for j in range(n)]  # list of successors for each state
    pair = []  # pair[r]=(i,j) says that 2-state node r is the step from j to i
    node = np.zeros((n, n), dtype=int)  # node[i,j] is the index of the node corresponding to step (i,j)
    fm = 0  # number of nodes in the 2-state graph (forward)
    if probability == 0:  # if probability is 0, then this does not work
        raise ValueError('probability must be greater than 0')
    for j in range(n):  # compile the list of nodes of the 2-state graph
        for i in succ[j]:
            pair += [(i, j)]
            node[i, j] = fm
            fm += 1
    B = np.zeros((fm, fm))  # make transition matrix for 2-state graph
    for q in range(fm):  # for every node in 2-state graph jik
        i, j = pair[q]  # step from j to i corresponding to that node
        if succ[i] == [j]:  # i is a dead end, have to step back to j
            r = node[j, i]  # node corresponding to return to j
            B[r, q] = 1  # add transition
        else:
            for succ_node in succ[i]:  # if one can go from i to succ_node
                f = node[succ_node, i]  # node corresponding to step from i to succ_node
                if succ_node != j:  # not returning to j
                    B[f, q] = probability  # forward transition (j → i → succ_node)
                if succ_node == j:  # returning to j
                    B[f, q] = 1 - probability  # backward
    B /= np.sum(B, axis=0)  # normalize by number of possible steps
    return B, node, prec, succ, pair # return the transition matrix, node mapping, precursors, successors and pairs of steps


def first_order_average_steps(A, probability=1):
    """
    Mean first-passage time T[e, s] for a first-order (non-reversing) Markov walk.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Adjacency matrix.  Must have no isolated nodes.
    probability : float, default 1
        Forward probability passed to :func:`first_order_transition_matrix`.

    Returns
    -------
    np.ndarray, shape (n, n)
        T[e, s] = expected steps from node s to node e under first-order dynamics.
        Diagonal entries are 0.

    Notes
    -----
    Written by MM. Operates on the 2-state extended graph from
    :func:`first_order_transition_matrix`.
    """
    B, node, prec, _, _ = first_order_transition_matrix(A, probability)  # get the transition matrix for the 2-state graph
    n = A.shape[0]  # number of nodes in the original graph
    T=np.zeros((n,n))
    for e in range(n): # for every end state
        enodes=[node[e,l] for l in prec[e]] # find all the 2-state nodes that are steps into the end state
        R=np.delete(np.delete(B,enodes,axis=0),enodes,axis=1) # remove their rows and columns from the transition matrix
        l=R.shape[0] # number of remaining nodes
        U=np.linalg.inv(np.identity(l)-R.T).dot(np.ones(l)) # solve
        for x in enodes:  # add the missing rows back to the solution
            U=np.insert(U,x,0)
        for s in range(n): # for every start state
            snodes=[node[s,l] for l in prec[s]] # find all the 2-state nodes that are steps into the start state
            T[e,s]=np.mean(U[snodes]) # average the capture time across all those nodes

    return np.array(T) # row index is for end nodes


def find_shortest_path(a_mat, start, end):
    """
    Find the shortest path (minimum hops) between two nodes in an unweighted graph.

    Parameters
    ----------
    a_mat : np.ndarray, shape (n, n)
        Adjacency matrix; 0 = no edge, 1 = edge (treated as undirected).
    start : int
        Index of the start node.
    end : int
        Index of the end node.

    Returns
    -------
    list of int
        Ordered node indices from ``start`` to ``end``, inclusive.
        Returns an empty list if no path exists.
    """
    dist_matrix, predecessors = shortest_path(a_mat, directed=False, unweighted=True, return_predecessors=True)

    # Reconstruct path
    path = []
    at = end
    while at != start:
        if at == -9999:
            return []  # No path
        path.append(at)
        at = predecessors[start, at]
    path.append(start)
    return path[::-1]


def find_sub_sequences(seq, s, e):
    """
    Find all contiguous sub-sequences from node s to node e in a sequence.

    Each sub-sequence starts at an occurrence of ``s`` and ends at the next
    subsequent occurrence of ``e``.

    Parameters
    ----------
    seq : list
        The full node sequence to search.
    s : any
        Start node identifier.
    e : any
        End node identifier.

    Returns
    -------
    list of np.ndarray
        List of sub-arrays, each from an occurrence of ``s`` to the next ``e``
        (inclusive).  Returns an empty list if ``s`` or ``e`` is absent.
    """
    sub_sequences = []
    if s not in seq:
        print(f"s {s} not in sequence")
        return sub_sequences
    if e not in seq:
        print(f"e {e} not in sequence")
        return sub_sequences

    seq = np.array(seq)
    lengths = []
    i = 0
    while i < len(seq):
        if seq[i] == s:
            start = i
            # Find the next B after the first A
            for j in range(i + 1, len(seq)):
                if seq[j] == e:
                    sub_sequences.append(seq[start:j+1])
                    i = j + 1  # move past the B
                    break
            else:
                break  # no B found
        else:
            i += 1
    return sub_sequences


def get_average_step_matrix(seq, node_list=None):
    """
    Compute pairwise mean step counts between all pairs of nodes from observed sequence.

    Parameters
    ----------
    seq : list
        Observed node sequence.
    node_list : list or None, default None
        Nodes to include.  Defaults to all unique nodes in ``seq``.

    Returns
    -------
    np.ndarray, shape (n_nodes, n_nodes)
        average_steps[e, s] = mean number of steps from node s to node e,
        averaged over all sub-sequences in ``seq``.  NaN where no sub-sequence
        was found.  Diagonal is 0.
    """
    if node_list is None:
        node_list = np.unique(seq)

    average_steps = np.full((len(node_list), len(node_list)), np.nan)
    for start_idx, s in enumerate(node_list):
        for end_idx, e in enumerate(node_list):
            if start_idx == end_idx:
                average_steps[end_idx, start_idx] = 0
                continue
            sub_sequences = find_sub_sequences(seq, s, e)
            if not sub_sequences:
                continue
            average_steps[end_idx, start_idx] = np.mean([len(ss) for ss in sub_sequences])
    return average_steps






