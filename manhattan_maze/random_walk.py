"""First-order Markov walker: expected completion time and corridor errors.

Implements the metrics of the manuscript methods subsection "Expected completion steps
by a first-order Markov model" (``sec:walker``): the mean completion time
:math:`\\bar{\\tau}(\\beta)` and the expected number of corridor errors
:math:`\\mathcal{E}(\\beta)` for a walker with a tunable *forward bias* ``beta``.

The walker keeps a one-step memory (its state is a directed edge ``j -> i``): from a node
it continues forward with weight ``beta`` and reverses with weight ``1 - beta``.
``beta = 1/2`` recovers the memoryless (uniform) random walk; ``beta = 1`` never reverses.

The absorbing first-passage solve and the edge-state transition matrix are reused from
:mod:`manhattan_maze.graph`; this module adds the forward-bias convenience layer, the
expected corridor-error computation, and the effective-forward-bias inversion.

See ``docs/notation_guide.md`` (methods + reference values) and ``sec:walker``.
"""
import numpy as np
from scipy.optimize import brentq

from manhattan_maze.graph import (
    first_order_average_steps,
    first_order_transition_matrix,
)

__all__ = [
    "completion_time",
    "expected_corridor_errors",
    "effective_forward_bias",
    "reversal_decisions",
    "forward_bias_mle",
    "reversal_forward_bias",
    "walker_metrics",
    "walker_error_rate",
    "expected_error_rate",
    "walker_choice_ratio",
    "mask_d_bottleneck_null",
    "simulate_traverse_similarity",
    "BETA_CHANCE",
    "BETA_OPTIMAL",
]


def _active_subgraph(adj):
    """
    Restrict an adjacency matrix to its non-isolated nodes.

    The maze adjacency matrices are sized for the full 11x11 assembly (22 corridors,
    242 tiles), but any single mask uses only a subset (e.g. P10 uses 10 of 22 corridors,
    Mask D uses 18). Isolated nodes (all-zero rows/columns) make the transition matrix
    ``S = A / A.sum(axis=0)`` divide by zero, so they must be removed before the
    first-passage solve.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric adjacency matrix; ``adj[i, j] = 1`` when nodes i and j are connected.
        [corridor index 0-21] or [tile index 0-241] depending on the graph.

    Returns
    -------
    sub_adj : np.ndarray, shape (m, m)
        Adjacency matrix over the ``m`` non-isolated nodes only.
    active : np.ndarray, shape (m,)
        Original node indices retained, ascending. ``active[k]`` is the full-graph index
        of row/column ``k`` of ``sub_adj``; use it to map full-graph indices in and out.

    Notes
    -----
    A node is "active" when its column sum is nonzero. The maze graphs are symmetric, so
    column-active and row-active coincide.
    """
    adj = np.asarray(adj)
    active = np.where(adj.sum(axis=0) > 0)[0]
    sub_adj = adj[np.ix_(active, active)]
    return sub_adj, active


def _component_subgraph(adj, start):
    """
    Restrict an adjacency matrix to the connected component containing ``start``.

    Stronger than :func:`_active_subgraph`, which only drops *isolated* nodes. That is
    enough for the corridor graph (an unused corridor has degree 0, so contributes no
    edge states) but not for the tile graph, where an unused corridor is an 11-node chain
    whose states survive, never reach the goal, and make ``(I - Q)`` singular -- which is
    why ``walker_metrics(mask, unit="tile")`` used to raise ``LinAlgError``. A no-op on
    every corridor graph here, so ``tab:walker`` is unaffected.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric adjacency matrix. [corridor index 0-21] or [tile index 0-241].
    start : int
        Full-graph index of the node whose component is kept. [node index]

    Returns
    -------
    sub_adj : np.ndarray, shape (m, m)
        Adjacency matrix over the ``m`` nodes reachable from ``start``.
    keep : np.ndarray, shape (m,)
        Original node indices retained, ascending (same contract as ``active`` from
        :func:`_active_subgraph`, so :func:`_subgraph_index` maps into it).
    """
    from scipy.sparse.csgraph import connected_components

    adj = np.asarray(adj)
    _, labels = connected_components(adj, directed=False)
    keep = np.flatnonzero(labels == labels[start])
    return adj[np.ix_(keep, keep)], keep


def _subgraph_index(active, node_id):
    """
    Map a full-graph node index into the active-subgraph index.

    Parameters
    ----------
    active : np.ndarray, shape (m,)
        Retained full-graph node indices from :func:`_active_subgraph`.
    node_id : int
        Full-graph node index (e.g. home corridor 5, out corridor 16). [node index]

    Returns
    -------
    int
        Position of ``node_id`` within ``active`` (its subgraph index).

    Raises
    ------
    ValueError
        If ``node_id`` is isolated in this mask (absent from ``active``), so no walk to
        or from it is defined.
    """
    hits = np.where(active == node_id)[0]
    if hits.size == 0:
        raise ValueError(
            f"node {node_id} is isolated in this mask graph (not in the connected subgraph)"
        )
    return int(hits[0])


#: Forward bias of the memoryless walk -- the chance level every error panel is read
#: against.  Also the lower endpoint of the :func:`effective_forward_bias` search.
BETA_CHANCE = 0.5

#: Forward bias of the non-backtracking walk -- the optimal-walker floor and the upper
#: endpoint of the :func:`effective_forward_bias` search.
BETA_OPTIMAL = 1.0


def _check_beta(beta):
    """
    Validate the forward bias.

    Parameters
    ----------
    beta : float
        Forward bias; must lie in ``(0, 1]``. Dimensionless. ``beta = 1/2`` is the
        memoryless walk; ``beta = 1`` never reverses. ``beta = 0`` is disallowed because
        a walker that always reverses never reaches the goal.

    Raises
    ------
    ValueError
        If ``beta`` is not in ``(0, 1]``.
    """
    if not 0 < beta <= 1:
        raise ValueError(f"beta must be in (0, 1], got {beta}")


def completion_time(adj, start, goal, beta=0.5):
    """
    Expected number of steps for a first-order Markov walker to reach the goal.

    Computes the mean first-passage (hitting) time :math:`\\bar{\\tau}(\\beta)` of the
    forward-biased walker from ``start`` to ``goal``, treating the goal as an absorbing
    boundary. The absorbing-chain solve is delegated to
    :func:`manhattan_maze.graph.first_order_average_steps`; isolated nodes are dropped
    first so the transition matrix is well posed.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric maze adjacency matrix (corridor or tile graph).
        [corridor index 0-21] or [tile index 0-241].
    start : int
        Start node index in the full graph (e.g. home corridor 5). [node index]
    goal : int
        Goal node index in the full graph (e.g. out corridor 16). [node index]
    beta : float, optional
        Forward bias in ``(0, 1]``, dimensionless. Default 0.5 (memoryless walk).

    Returns
    -------
    float
        Expected number of graph transitions from ``start`` to ``goal``. Units: corridor
        transitions (corridor graph) or tile transitions (tile graph).

    Raises
    ------
    ValueError
        If ``beta`` is outside ``(0, 1]``, or ``start``/``goal`` is isolated in the mask.
    """
    _check_beta(beta)
    sub_adj, active = _active_subgraph(adj)
    start_idx = _subgraph_index(active, start)
    goal_idx = _subgraph_index(active, goal)
    steps = first_order_average_steps(sub_adj, probability=beta)
    return float(steps[goal_idx, start_idx])


def expected_corridor_errors(adj, dist_to_goal, start, goal, beta=0.5):
    """
    Expected number of graph-distance-increasing steps (errors) before reaching the goal.

    A corridor error is a transition into a node farther from the goal in graph distance
    (manuscript Section ``sec:metric``). For the first-order walker this is computed from
    the edge-state chain: the immediate expected error out of each transient state is the
    probability its next step increases the goal distance, and these are propagated to
    absorption by the transient fundamental matrix :math:`(I - Q)^{-1}`. The result is
    :math:`\\mathcal{E}(\\beta)`, averaged over the directed edges entering ``start``
    (the same start convention as :func:`completion_time`).

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric maze adjacency matrix (corridor or tile graph).
        [corridor index 0-21] or [tile index 0-241].
    dist_to_goal : np.ndarray, shape (n,)
        Graph distance (in holes/steps) from every full-graph node to ``goal``, e.g.
        ``mask.corridors_shortest_distance[goal, :]``. [step count]
    start : int
        Start node index in the full graph. [node index]
    goal : int
        Goal node index in the full graph. [node index]
    beta : float, optional
        Forward bias in ``(0, 1]``, dimensionless. Default 0.5 (memoryless walk).

    Returns
    -------
    float
        Expected number of distance-increasing steps from ``start`` to ``goal``. Units:
        corridor errors (corridor graph) or tile errors (tile graph), per traverse.

    Raises
    ------
    ValueError
        If ``beta`` is outside ``(0, 1]``, or ``start``/``goal`` is isolated in the mask.
    """
    _check_beta(beta)
    sub_adj, active = _active_subgraph(adj)
    start_idx = _subgraph_index(active, start)
    goal_idx = _subgraph_index(active, goal)
    dist = np.asarray(dist_to_goal)[active]  # subgraph node -> distance to goal

    # Edge-state chain: state ``state_of[i, j]`` = "at node i, arrived from node j".
    trans_matrix, state_of, precursors, successors, edge = first_order_transition_matrix(
        sub_adj, probability=beta
    )
    n_states = trans_matrix.shape[0]
    transition = trans_matrix.T  # row-stochastic: transition[a, b] = P(state a -> state b)

    goal_states = {int(state_of[goal_idx, p]) for p in precursors[goal_idx]}  # absorbing
    transient = [state for state in range(n_states) if state not in goal_states]
    pos = {state: row for row, state in enumerate(transient)}

    # Immediate expected error out of each transient state: probability the next step
    # moves to a node farther from the goal.
    immediate_error = np.zeros(len(transient))
    for state in transient:
        current = edge[state][0]
        for neighbor in successors[current]:
            if dist[neighbor] > dist[current]:
                immediate_error[pos[state]] += transition[state, int(state_of[neighbor, current])]

    q_sub = transition[np.ix_(transient, transient)]
    errors_from_state = np.linalg.solve(np.eye(len(transient)) - q_sub, immediate_error)

    start_states = [int(state_of[start_idx, p]) for p in precursors[start_idx]]
    per_start = [0.0 if state in goal_states else errors_from_state[pos[state]] for state in start_states]
    return float(np.mean(per_start))


def expected_error_rate(adj, dist_to_goal, start, goal, beta=0.5):
    """
    Expected per-traverse error rate :math:`\\langle\\rho\\rangle(\\beta) = E[e/\\tau]`.

    The mean over walks of each walk's own error rate (errors / steps), the walker
    counterpart of the data's per-animal mean of per-traverse rates. It is *not*
    :math:`\\mathcal{E}/\\bar{\\tau}` (a ratio of expectations): short walks have low rates
    and long walks approach 1/2, and :math:`\\mathcal{E}/\\bar{\\tau}` weights each walk by
    its length (Jensen gap, e.g. P10 at ``beta=1/2``: 0.400 here vs 36/81 = 0.444).

    On a graph where every step changes the goal distance by exactly one (any bipartite
    maze graph with graph-distance ``dist_to_goal``, which covers every corridor and tile
    graph in this study), one walk of :math:`\\tau` steps from distance :math:`L` makes
    :math:`(\\tau-L)/2` errors, so :math:`\\rho = \\tfrac12(1 - L/\\tau)` exactly and

    .. math::
        \\langle\\rho\\rangle = \\tfrac12\\bigl(1 - L\\,E[1/\\tau]\\bigr),\\qquad
        E[1/\\tau] = \\int_0^1 E[x^{\\tau-1}]\\,dx
                   = \\int_0^1 \\mathbf{s}^{\\top}(I - xQ)^{-1}\\mathbf{r}\\,dx,

    with :math:`Q` the transient block of the edge-state chain, :math:`\\mathbf{r}` the
    one-step absorption probabilities, and :math:`\\mathbf{s}` uniform over the edge states
    entering ``start`` (the start convention of :func:`completion_time`). The same
    :math:`1/\\nu = \\int_0^1 x^{\\nu-1}dx` device as :func:`walker_choice_ratio`.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric maze adjacency matrix (corridor or tile graph).
    dist_to_goal : np.ndarray, shape (n,)
        Graph distance from every full-graph node to ``goal``. [step count]
    start, goal : int
        Start and goal node indices in the full graph. [node index]
    beta : float, optional
        Forward bias in ``(0, 1]``, dimensionless. Default 0.5 (memoryless walk).

    Returns
    -------
    float
        Expected per-traverse error rate in ``[0, 0.5)``, dimensionless.

    Raises
    ------
    ValueError
        If ``beta`` is outside ``(0, 1]``, ``start``/``goal`` is isolated, or some edge of
        the start's component does not change ``dist_to_goal`` by exactly one (the
        identity :math:`\\rho = \\tfrac12(1 - L/\\tau)` would not hold).
    """
    from scipy.integrate import quad

    _check_beta(beta)
    sub_adj, active = _active_subgraph(adj)
    start_idx = _subgraph_index(active, start)
    goal_idx = _subgraph_index(active, goal)
    dist = np.asarray(dist_to_goal, dtype=float)[active]
    rows, cols = np.nonzero(sub_adj)
    if not np.all(np.abs(dist[rows] - dist[cols]) == 1):
        raise ValueError("every step must change the goal distance by exactly one "
                         "(bipartite graph with graph-distance dist_to_goal)")

    trans_matrix, state_of, precursors, _successors, _edge = first_order_transition_matrix(
        sub_adj, probability=beta
    )
    transition = trans_matrix.T  # row-stochastic: transition[a, b] = P(state a -> state b)
    goal_states = sorted({int(state_of[goal_idx, p]) for p in precursors[goal_idx]})
    transient = [s for s in range(transition.shape[0]) if s not in set(goal_states)]
    pos = {state: row for row, state in enumerate(transient)}
    q_sub = transition[np.ix_(transient, transient)]
    absorb = transition[np.ix_(transient, goal_states)].sum(axis=1)
    start_vec = np.zeros(len(transient))
    for p in precursors[start_idx]:
        start_vec[pos[int(state_of[start_idx, p])]] += 1.0 / len(precursors[start_idx])
    eye = np.eye(len(transient))

    def generating(x):  # E[x^(tau-1)] from the start distribution
        return float(start_vec @ np.linalg.solve(eye - x * q_sub, absorb))

    mean_inverse_tau, _err = quad(generating, 0.0, 1.0, limit=200, epsabs=1e-12, epsrel=1e-10)
    length = dist[start_idx]
    return float(max(0.0, 0.5 * (1.0 - length * mean_inverse_tau)))  # clip quadrature -0.0


def effective_forward_bias(observed_error, adj, dist_to_goal, start, goal):
    """
    Invert the corridor-error curve to estimate a walker's effective forward bias.

    Solves :math:`\\mathcal{E}(\\hat{\\beta}) = \\text{observed\\_error}` for
    :math:`\\hat{\\beta}` by root-finding on the monotone-decreasing
    :func:`expected_corridor_errors` (manuscript inversion in ``sec:walker``). An animal
    with :math:`\\hat{\\beta} \\approx 1/2` traverses indistinguishably from the memoryless
    walker; :math:`\\hat{\\beta} \\to 1` indicates near-optimal, backtracking-free navigation.

    Parameters
    ----------
    observed_error : float
        Observed mean corridor errors per traverse to match. [error count per traverse]
    adj : np.ndarray, shape (n, n)
        Symmetric maze adjacency matrix (corridor or tile graph).
    dist_to_goal : np.ndarray, shape (n,)
        Graph distance from every full-graph node to ``goal``. [step count]
    start, goal : int
        Start and goal node indices in the full graph. [node index]

    Returns
    -------
    float
        Effective forward bias :math:`\\hat{\\beta}` in
        ``[BETA_CHANCE, BETA_OPTIMAL]``.

    Raises
    ------
    ValueError
        If ``observed_error`` is not bracketed by ``expected_corridor_errors`` on
        ``[BETA_CHANCE, BETA_OPTIMAL]`` (e.g. an animal below the optimal-walker
        error floor).

    Notes
    -----
    :math:`\\mathcal{E}` decreases monotonically in ``beta``, so a solution in the
    interval exists and is unique whenever ``observed_error`` lies between the endpoint
    values ``E(BETA_OPTIMAL) <= observed_error <= E(BETA_CHANCE)``.
    """
    beta_low, beta_high = BETA_CHANCE, BETA_OPTIMAL
    _check_beta(beta_low)
    _check_beta(beta_high)

    def residual(beta):
        return expected_corridor_errors(adj, dist_to_goal, start, goal, beta=beta) - observed_error

    res_low, res_high = residual(beta_low), residual(beta_high)
    if res_low == 0:
        return float(beta_low)
    if res_high == 0:
        return float(beta_high)
    if np.sign(res_low) == np.sign(res_high):
        raise ValueError(
            f"observed_error={observed_error} is not bracketed by E(beta) on "
            f"({beta_low}, {beta_high}): "
            f"E({beta_low})={res_low + observed_error:.4f}, "
            f"E({beta_high})={res_high + observed_error:.4f}"
        )
    return float(brentq(residual, beta_low, beta_high))


def walker_metrics(mask, beta=0.5, unit="corridor"):
    """
    Completion time and expected errors for one mask, from Home to Out.

    Convenience wrapper that reads the graph, distances, and ports from a ``Mask`` object
    and returns both first-order-walker metrics for the outbound (Home to Out) traverse.

    Parameters
    ----------
    mask : Mask
        Mask-like object exposing, for ``unit="corridor"``: ``corridors_adj_mat``,
        ``corridors_shortest_distance``, ``home_corridor``, ``out_corridor``; and for
        ``unit="tile"``: ``tiles_adj_mat``, ``tiles_shortest_distances``, ``home_tile``,
        ``out_tile``. (Duck-typed to avoid an import cycle with ``mask.py``.)
    beta : float, optional
        Forward bias in ``(0, 1]``, dimensionless. Default 0.5 (memoryless walk).
    unit : {"corridor", "tile"}, optional
        Graph on which to compute the walk. Default ``"corridor"``.

    Returns
    -------
    dict
        ``{"completion_time": float, "expected_errors": float}`` — the expected number of
        steps :math:`\\bar{\\tau}(\\beta)` and distance-increasing steps
        :math:`\\mathcal{E}(\\beta)`, in units of the chosen graph (corridor or tile).

    Raises
    ------
    ValueError
        If ``unit`` is not ``"corridor"`` or ``"tile"``, if ``beta`` is outside ``(0, 1]``,
        or if the ports are isolated in the mask graph.

    Notes
    -----
    Reference values (Home to Out): P10 (Mask A) — ``beta=1/2``: 81 steps / 36 errors,
    ``beta=1``: 9 steps / 0 errors; Mask D — ``beta=1/2``: 166.75 / 80.875,
    ``beta=1``: 92.587 / 43.793. See :func:`walker_error_rate` for the per-traverse rate (not
    ``expected_errors / completion_time``).
    """
    if unit == "corridor":
        adj = mask.corridors_adj_mat
        dist_mat = np.asarray(mask.corridors_shortest_distance)
        start, goal = mask.home_corridor, mask.out_corridor
    elif unit == "tile":
        adj = mask.tiles_adj_mat
        dist_mat = np.asarray(mask.tiles_shortest_distances)
        start, goal = mask.home_tile, mask.out_tile
    else:
        raise ValueError(f"unit must be 'corridor' or 'tile', got {unit!r}")

    dist_to_goal = dist_mat[goal, :]  # floyd_warshall: row `goal` = distance to `goal`
    # Required for unit="tile", a no-op for "corridor" -- see _component_subgraph.
    sub_adj, keep = _component_subgraph(adj, start)
    start, goal = _subgraph_index(keep, start), _subgraph_index(keep, goal)
    return {
        "completion_time": completion_time(sub_adj, start, goal, beta=beta),
        "expected_errors": expected_corridor_errors(sub_adj, dist_to_goal[keep], start,
                                                    goal, beta=beta),
    }


def walker_error_rate(mask, beta=BETA_CHANCE, unit="corridor"):
    """
    Expected per-traverse graph error rate of a forward-biased walker: the panel's chance level.

    The null the error-rate panels are read against: the walker's mean over traverses of
    each traverse's own error rate, :math:`\\langle\\rho\\rangle(\\beta) = E[e/\\tau]`
    (:func:`expected_error_rate`). This matches what the panels plot -- the mean across
    animals of per-traverse rates (:func:`analysis.calculate_seq_error_rate`) -- rather than
    the ratio of expectations :math:`\\mathcal{E}/\\bar{\\tau}`, which weights each walk by
    its length and overstates the null (Jensen gap; changed 2026-11-27).

    Parameters
    ----------
    mask : Mask
        Mask-like object; see :func:`walker_metrics` for the attributes read.
    beta : float, optional
        Forward bias in ``(0, 1]``. Default :data:`BETA_CHANCE`, the memoryless walk
        that defines chance.  Every figure call uses that default; the argument is kept
        because :data:`BETA_OPTIMAL` gives the non-backtracking error floor quoted in
        ``sec:walker``, which is the comparison the panels are interpreted against.
    unit : {"corridor", "tile"}, optional
        Graph on which to compute the walk. Default ``"corridor"``.

    Returns
    -------
    float
        Error rate in ``[0, 0.5)``, dimensionless.

    Notes
    -----
    Reference values at ``beta=1/2`` (Home to Out):
    corridor -- A/B/C 0.4007 (isomorphic P10 graphs, so identical), D 0.4673, E/F 0.2397,
    DT 0.3293; tile -- A 0.4921, B 0.4923, C 0.4918, D 0.4945. At ``beta=1``: corridor
    A 0, D 0.4423. The superseded ratio-of-expectations values were corridor A 0.4444,
    D 0.4850 (``beta=1``: 0.4730), tile A 0.4960, D 0.4975. Turn error rate is not a
    graph walk: its chance level is exactly 0.5 for every mask.
    """
    if unit == "corridor":
        adj = mask.corridors_adj_mat
        dist_mat = np.asarray(mask.corridors_shortest_distance)
        start, goal = mask.home_corridor, mask.out_corridor
    elif unit == "tile":
        adj = mask.tiles_adj_mat
        dist_mat = np.asarray(mask.tiles_shortest_distances)
        start, goal = mask.home_tile, mask.out_tile
    else:
        raise ValueError(f"unit must be 'corridor' or 'tile', got {unit!r}")
    sub_adj, keep = _component_subgraph(adj, start)  # see walker_metrics
    return expected_error_rate(sub_adj, dist_mat[goal, :][keep], _subgraph_index(keep, start),
                               _subgraph_index(keep, goal), beta=beta)


def walker_choice_ratio(adj, start, goal, gateway, target, beta=BETA_CHANCE):
    """
    Expected per-journey choice ratio at a gateway for a forward-biased walker.

    The null for the bottleneck choice panels (``sec:bottleneck_null``). A journey is a
    walk from ``start`` until it first reaches ``goal``; its choice ratio is the fraction
    of the walker's exits from ``gateway`` that go into ``target``, counting every exit,
    including retreats. The panel averages that ratio over journeys, excluding journeys
    that never leave the gateway. This is not the
    uniform ``1/deg(gateway)``: a journey's last gateway exit is forced (into the
    bottleneck when the goal lies beyond it), and short journeys count as much as long
    ones, so the per-journey mean exceeds the pooled ratio even for the memoryless walk.

    The journey is described as a chain on gateway arrivals: first arrival from neighbor
    ``j`` (``p_first``), exit to ``k`` given arrival from ``j`` (``C[k, j]``), then either
    a return arrival from ``j'`` (``ret[j', k]``) or the goal (``end[k]``), all from one
    absorbing solve. Using ``1/nu = int_0^1 x**(nu-1) dx`` over the number of exits ``nu``,

    .. math:: \\bar R = \\int_0^1 \\big[g_\\star^\\top Z(x)\\,p + x\\,g^\\top Z(x) M_\\star
              Z(x)\\,p\\big]\\,dx, \\qquad Z(x) = (I - xM)^{-1},

    with ``M = ret @ C``, ``M_star = outer(ret[:, t], C[t])``, ``g = end @ C`` and
    ``g_star = end[t] * C[t]``. When the goal is reachable only through ``target``,
    ``g = g_star`` and this is ``eq:bottleneck_null``.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Symmetric maze adjacency matrix. [corridor index 0-21]
    start : int
        Corridor the journey starts from (home corridor 5 for outbound). [node index]
    goal : int
        Corridor that ends the journey (out corridor 16 for outbound). [node index]
    gateway : int
        Corridor whose exits are scored (19 outbound, 12 homebound on Mask D). [node index]
    target : int
        Neighbor of ``gateway`` whose share of exits is reported (bottleneck 1). [node index]
    beta : float, optional
        Forward bias in ``(0, 1]``. Default :data:`BETA_CHANCE`, the memoryless walk.

    Returns
    -------
    float
        Expected choice ratio in ``[0, 1]``, conditional on the gateway being visited.

    Raises
    ------
    ValueError
        If ``beta`` is outside ``(0, 1]``, a node is isolated, ``gateway`` equals
        ``start`` or ``goal``, or ``target`` is not a neighbor of ``gateway``.

    Notes
    -----
    Mask D reference values (Home 5 to Out 16 at gateway 19; Out to Home at gateway 12;
    target = bottleneck 1): ``beta=1/2`` gives 0.2998 outbound / 0.3233 homebound,
    ``beta=1`` gives 0.3735 / 0.4456. The pooled ratio (total target exits / total exits)
    is exactly ``1/deg(gateway) = 0.2`` at ``beta=1/2``.
    """
    from scipy.integrate import quad

    _check_beta(beta)
    sub_adj, keep = _component_subgraph(adj, start)
    s, g, c, t = (_subgraph_index(keep, n) for n in (start, goal, gateway, target))
    if c in (s, g):
        raise ValueError("gateway must differ from start and goal")
    B, node, prec, _, _ = first_order_transition_matrix(sub_adj, probability=beta)
    nbrs = list(prec[c])
    if t not in nbrs:
        raise ValueError(f"target {target} is not a neighbor of gateway {gateway}")

    arrive = [node[c, j] for j in nbrs]            # states j -> gateway
    leave = [node[k, c] for k in nbrs]             # states gateway -> k
    goal_in = [node[g, j] for j in prec[g]]        # states ... -> goal
    absorbing = set(arrive) | set(goal_in)
    trans = [q for q in range(B.shape[0]) if q not in absorbing]
    col = {q: i for i, q in enumerate(trans)}
    F = np.linalg.inv(np.eye(len(trans)) - B[np.ix_(trans, trans)])

    def absorb(states, weights):
        """Absorption probabilities (per gateway arrival, total goal) from a start mix."""
        if len(states) == 1 and states[0] in goal_in:   # exit lands directly on the goal
            return np.zeros(len(nbrs)), 1.0
        v = np.zeros(len(trans))
        v[[col[q] for q in states]] = weights
        y = B[:, trans] @ (F @ v)
        return y[arrive], y[goal_in].sum()

    start_states = [node[s, j] for j in prec[s]]  # uniform over edges into start
    p_first, _ = absorb(start_states, 1.0 / len(start_states))
    C = B[np.ix_(leave, arrive)]                                  # C[k, j]
    exits = [absorb([e], 1.0) for e in leave]
    ret = np.array([r for r, _ in exits]).T                       # ret[j', k]
    end = np.array([p for _, p in exits])                         # end[k]

    kt = nbrs.index(t)
    M = ret @ C
    M_t = np.outer(ret[:, kt], C[kt])
    g_all = end @ C
    g_t = end[kt] * C[kt]
    eye = np.eye(len(nbrs))

    def integrand(x):
        Z = np.linalg.inv(eye - x * M)
        Zp = Z @ p_first
        return g_t @ Zp + x * (g_all @ Z) @ (M_t @ Zp)

    value, _ = quad(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-10, limit=200)
    return float(value / p_first.sum())


def mask_d_bottleneck_null(mask, outbound, beta=BETA_CHANCE):
    """
    Walker null for the Mask-D bottleneck-choice panels, one direction.

    The single source of the dashed "Random" line under every bottleneck-choice curve
    (mice and models alike): :func:`walker_choice_ratio` at the Mask-D gateway of the
    journey direction (``MaskDSpec.out_node_set`` / ``home_node_set``), target = the
    bottleneck. Every panel scores the same per-journey estimator (fraction of a journey's
    gateway exits that enter the bottleneck, averaged over journeys), so they share this null.

    Parameters
    ----------
    mask : manhattan_maze.mask.Mask
        The Mask-D object (``figure_data["masks"]["D"]`` or a session's ``mask``); supplies
        the corridor adjacency and the home/out corridors.
    outbound : bool
        True for Home->Out journeys (gateway 19), False for Out->Home (gateway 12).
    beta : float, optional
        Forward bias, default :data:`BETA_CHANCE` (memoryless walk).

    Returns
    -------
    float
        0.2998 outbound / 0.3233 homebound at ``beta=1/2``.
    """
    from manhattan_maze.mask_d import MaskDSpec

    if mask.name != "D":
        raise ValueError(f"bottleneck null is defined for Mask D only, got Mask {mask.name}")
    spec = MaskDSpec()
    gateway, bottleneck, _ = spec.out_node_set if outbound else spec.home_node_set
    start, goal = ((mask.home_corridor, mask.out_corridor) if outbound
                   else (mask.out_corridor, mask.home_corridor))
    return walker_choice_ratio(mask.corridors_adj_mat, start, goal, gateway, bottleneck, beta=beta)


def simulate_traverse_similarity(mask, beta=BETA_CHANCE, n_traverses=20000, n_pairs=100000,
                                 seed=0):
    """
    Monte Carlo chance level of the adjusted-Jaccard traverse similarity (``sec:jaccard``).

    Simulates the forward-biased walker on the corridor graph with the home and out ports
    added as dead-end nodes (off ``mask.home_corridor`` and ``mask.out_corridor``). As in
    the data, a bout ends whenever the walker enters a port, so a traverse is a
    port-to-port bout: home to out (outbound) or out to home (homebound), with earlier
    returns to the start port discarded as sorties. Each traverse becomes its set of
    directed corridor transitions (port steps excluded), and pairs of independent
    traverses are scored exactly as :func:`similarity.transition_vec_similarity` does,
    with the mask's mandatory-transition correction.

    Parameters
    ----------
    mask : Mask
        Mask-like object exposing ``corridors_adj_mat``, ``home_corridor``,
        ``out_corridor`` and ``n_guaranteed_transitions_for_adjusted_jaccard``.
    beta : float, optional
        Forward bias in ``(0, 1]``. Default :data:`BETA_CHANCE`, the memoryless walk.
    n_traverses : int, optional
        Traverses simulated per direction. Default 20000.
    n_pairs : int, optional
        Random traverse pairs averaged per comparison. Default 100000 (Monte Carlo SE
        about 0.001 on Mask D).
    seed : int, optional
        Seed for ``np.random.default_rng``; the result is reproducible for a given seed.

    Returns
    -------
    np.ndarray, shape (3,)
        Mean adjusted Jaccard similarity for (outbound-outbound, homebound-homebound,
        outbound vs reversed homebound), the order of ``J_OO, J_HH, J_OH'``.

    Notes
    -----
    The three values are equal in expectation on any graph: a walker path's probability
    depends only on the degrees of the corridors it passes and its number of reversals,
    both unchanged by reversal, so a reversed homebound traverse is distributed as an
    outbound one. Mask D reference (``beta=1/2``): 0.360; ``beta=1``: 0.226 (delta-method
    theory 0.361 / 0.228).
    The exact pooled ratio E|A&B|/E|A|B| (adjusted) is 0.378 and 0.249.
    """
    _check_beta(beta)
    rng = np.random.default_rng(seed)
    home, out = mask.home_corridor, mask.out_corridor
    sub_adj, keep = _component_subgraph(mask.corridors_adj_mat, home)
    n = len(keep)
    adj = np.zeros((n + 2, n + 2))
    adj[:n, :n] = sub_adj
    hp, op = n, n + 1                                    # port nodes
    h, o = _subgraph_index(keep, home), _subgraph_index(keep, out)
    adj[hp, h] = adj[h, hp] = adj[op, o] = adj[o, op] = 1
    B, node, _, _, pair = first_order_transition_matrix(adj, probability=beta)
    succ = [np.flatnonzero(B[:, q]) for q in range(B.shape[0])]
    cum = [np.cumsum(B[s, q]) for q, s in enumerate(succ)]
    # corridor-step label of each state (None for steps into/out of a port)
    label = [None if max(i, j) >= n else (int(keep[j]), int(keep[i])) for (i, j) in pair]

    def traverse(start_state, goal_state, start_port_state):
        steps, q = set(), start_state
        while True:
            q = succ[q][np.searchsorted(cum[q], rng.random() * cum[q][-1])]
            if q == goal_state:
                return frozenset(steps)
            if q == start_port_state:                  # back in the start port: a sortie
                steps, q = set(), start_state
            elif label[q] is not None:
                steps.add(label[q])

    outbound = [traverse(node[h, hp], node[op, o], node[hp, h]) for _ in range(n_traverses)]
    homebound = [traverse(node[o, op], node[hp, h], node[op, o]) for _ in range(n_traverses)]
    reversed_home = [frozenset((b, a) for (a, b) in t) for t in homebound]

    k = mask.n_guaranteed_transitions_for_adjusted_jaccard
    i, j = rng.integers(n_traverses, size=(2, n_pairs))
    distinct = i != j

    def mean_jaccard(set_a, set_b, ia, ib):
        return float(np.mean([(len(set_a[x] & set_b[y]) - k) / (len(set_a[x] | set_b[y]) - k)
                              for x, y in zip(ia, ib)]))

    return np.array([mean_jaccard(outbound, outbound, i[distinct], j[distinct]),
                     mean_jaccard(homebound, homebound, i[distinct], j[distinct]),
                     mean_jaccard(outbound, reversed_home, i, j)])


def reversal_forward_bias(node_seq, degrees):
    """
    Estimate forward bias from observed reversals along a visited-node sequence.

    A second, independent estimator of the same :math:`\\hat{\\beta}` that
    :func:`effective_forward_bias` recovers by inverting the error curve. This one counts
    *reversals* instead: at an interior node of degree :math:`d`, the one-step-memory
    walker returns to the node it came from with probability

    .. math:: p_\\text{rev}(\\beta, d) = \\frac{1-\\beta}{(1-\\beta) + (d-1)\\beta},

    so with :math:`\\varphi = (1-\\beta)/\\beta` the maximum-likelihood estimate solves
    :math:`R/\\varphi = \\sum_t 1/(\\varphi + d_t - 1)` over the scored decisions, and
    :math:`\\hat{\\beta} = 1/(1+\\varphi)` (manuscript ``eq:betahat``). The degree
    correction matters because a reversal is more surprising at a high-degree junction; on
    a path graph where every interior node has :math:`d = 2` this reduces to
    :math:`\\hat{\\beta} = 1 - R/N`, one minus the reversal rate.

    Parameters
    ----------
    node_seq : array_like of int
        Sequence of visited node indices (e.g. a run-length-collapsed corridor sequence).
        Consecutive repeats must already be removed, since a "reversal" is defined as
        ``node_seq[t+1] == node_seq[t-1]``.
    degrees : dict of {int: int}
        Degree of each node in the maze graph. Nodes with degree < 2 (dead ends, where a
        reversal is forced rather than chosen) are excluded from scoring.

    Returns
    -------
    float
        Forward bias :math:`\\hat{\\beta}` in [0, 1], or NaN if the sequence contains no
        scorable interior decision. Returns exactly 1.0 when no reversal occurred and 0.0
        when every decision was a reversal (both are the likelihood's boundary solutions,
        where the root-find would not bracket).

    Notes
    -----
    ``beta = 0.5`` is the memoryless walker, so it is the null this readout is compared
    against; values above it indicate directional persistence.

    A thin convenience wrapper over :func:`reversal_decisions` followed by
    :func:`forward_bias_mle`. Use those two directly when decisions must be *selected*
    before fitting (e.g. by position along a journey), since slicing ``node_seq`` per window
    loses the decision at each slice boundary.
    """
    return forward_bias_mle(*reversal_decisions(node_seq, degrees)[1:])


def reversal_decisions(node_seq, degrees):
    """
    Split a visited-node sequence into its individually scorable reversal decisions.

    Returned as parallel arrays so decisions can be selected by *position* -- e.g. by where
    they fall along a journey -- and only then pooled into a single
    :func:`forward_bias_mle` fit. Selecting decisions is preferable to re-slicing
    ``node_seq`` once per window, because a slice silently discards the decision at each of
    its two ends (scoring needs both a predecessor and a successor), which matters most for
    the short, truncated windows at the ends of a sequence.

    Parameters
    ----------
    node_seq : array_like of int
        Sequence of visited node indices with consecutive repeats already removed, as
        produced by :func:`~manhattan_maze.analysis.first_journey_corridor_seq`.
    degrees : dict of {int: int}
        Degree of each node in the maze graph.

    Returns
    -------
    positions : np.ndarray of int
        Index into ``node_seq`` of each scored decision, in order. Always interior
        (``1 <= t <= len(node_seq) - 2``) and restricted to nodes of degree >= 2, since a
        reversal at a dead end is forced rather than chosen.
    is_reversal : np.ndarray of bool
        Whether each scored decision returned to the previously occupied node,
        ``node_seq[t+1] == node_seq[t-1]``.
    scored_degrees : np.ndarray of float
        Degree of the node at each scored decision.
    """
    node_seq = np.asarray(node_seq, dtype=int)
    scored = [t for t in range(1, len(node_seq) - 1)
              if degrees.get(int(node_seq[t]), 0) >= 2]
    return (np.array(scored, dtype=int),
            np.array([node_seq[t + 1] == node_seq[t - 1] for t in scored], dtype=bool),
            np.array([degrees[int(node_seq[t])] for t in scored], dtype=float))


def forward_bias_mle(is_reversal, scored_degrees):
    """
    Maximum-likelihood forward bias :math:`\\hat{\\beta}` over a set of scored decisions.

    The likelihood of :func:`reversal_forward_bias`, taking the decisions directly (from
    :func:`reversal_decisions`) rather than a node sequence: with
    :math:`\\varphi = (1-\\beta)/\\beta`, solves
    :math:`R/\\varphi = \\sum_t 1/(\\varphi + g_t - 1)` and returns
    :math:`\\hat{\\beta} = 1/(1+\\varphi)` (manuscript ``eq:betahat``).

    Parameters
    ----------
    is_reversal : array_like of bool
        Whether each scored decision was a reversal.
    scored_degrees : array_like of float
        Degree of the node at each scored decision. Must align with ``is_reversal``.

    Returns
    -------
    float
        :math:`\\hat{\\beta}` in [0, 1]; NaN if no decision was supplied. Returns exactly
        1.0 when no reversal occurred and 0.0 when every decision was a reversal (both are
        the likelihood's boundary solutions, where the root-find would not bracket).
    """
    is_reversal = np.asarray(is_reversal, dtype=bool)
    scored_degrees = np.asarray(scored_degrees, dtype=float)
    n_scored = is_reversal.size
    if n_scored == 0:
        return np.nan

    n_reversals = int(np.count_nonzero(is_reversal))
    if n_reversals == 0:         # boundary: never reversed
        return 1.0
    if n_reversals == n_scored:  # boundary: always reversed
        return 0.0

    phi = brentq(lambda p: n_reversals / p - np.sum(1.0 / (p + scored_degrees - 1.0)),
                 1e-9, 1e9)
    return 1.0 / (1.0 + phi)
