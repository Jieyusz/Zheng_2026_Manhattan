# Manhattan Maze — Developer Usage Guide

Reference for working with the analysis package interactively (loading data,
inspecting bouts, applying manual fixes, filtering, and plotting). For input
data schemas and units see [`data_contracts.md`](data_contracts.md); for the
manuscript equations, symbols, and units see
[`notation_guide.md`](notation_guide.md); for the top-level overview and
reproduction instructions see the [README](../README.md).

## Data Loading

This repo contains a `DataLoader` object that can be used to load the preprocessed
mice trajectories in the Manhattan Maze. The figure pipeline builds it from
`scripts/config.py` (`DATA_DIR`, `DATALOADER_KWARGS`), and the same arguments are the
right starting point interactively:
```python
from manhattan_maze import DataLoader
data = DataLoader(data_dir='./data',                     # relative to the working directory
                  metadata_filename='manhattan_metadata_published.csv',
                  manual_fixes_path='manual_fixes/manual_fixes.json',
                  force_reprocess=False,
                  check_trajectories=True,
                  automated_fixes=True)
```
In this example, the parameters mean the following:
* `data_dir`: the directory from which the data will be loaded (all other paths
are relative to it);
* `metadata_filename`: the session metadata CSV. **Always pass it:** the code default,
`manhattan_metadata_wildtype.csv`, is not shipped in `data/`. Use
`manhattan_metadata_published.csv` (the hand-maintained table every figure is built
from); `manhattan_metadata_all.csv` is the full recording ledger, including sessions
that reach no figure;
* `force_reprocess`: whether to reprocess the data even if a processed version
is cached in `data/trajectories/processed/` (slow; only needed after changing the raw
trajectories, the segmentation, or the manual fixes);
* `manual_fixes_path`: path to a JSON file with lists of manual edits to be applied
in the data processing (`manual_fixes/manual_fixes.json` is the one the pipeline uses;
`manual_fixes/example.json` is the schema example shown below; `None` applies no fixes);
* `check_trajectories`: whether to perform the automated checks in the trajectories,
and print inconsistencies. The tests include:
  * whether there are any empty bouts;
  * whether there the trajectories go through tiles that should be unreachable in the
  given mask;
  * whether the first and last tile of all bouts are either the home cage or the
  outbound water port;
  * check whether any tiles are repeated in the trajectory;
  * check whether any tiles are skipped in the trajectory (handles only tiles skipped
  consecutively in the same corridor);
  * check whether bouts begin where the previous bout ended.
* `automated_fixes`: whether to apply automated fixes to the inconsistencies found
by the automated checks, when such fixes are available. Inconsistencies are also
written to `data/traj_errors/<nickname>/errors_for_manual_fixes.csv` (`error_directory`)
to help write manual fixes.

After loading, you can access trajectories, sessions, and bouts in `data` through
indexing. For example, let's look at the following code:

```python
traj_data = data['D4_t1']
session_example = traj_data[1]
bout_sample = session_example[0]
```

* `traj_data` is a `Trajectory` object that contains all the sessions in
experiment `D4_t1`.
* `session_example` is a `Session` object that contains all the bouts in
Session 1 of experiment `D4_t1`. Sessions are indexed from 0, so this is actually
the second session in that day.
* `bout_sample` is a `Bout` object that contains all the tiles, in order
of bout 0 of `session_example`. Bouts are also indexed from 0, so this is
actually the 1st bout in the session

We can plot the selected bout with `bout_sample.plot()`.


We can also see a list of the tiles in `bout` with the `bout.get_xys()` method,
or a full view of its contents as a `DataFrame` (which includes the first of last
frames of the mouse in each tile) with the `bout.to_df()` method.

We can also use the `bout.to_tiles_df()` method to get a `DataFrame` in the tiles
format (x,y,z), which means floor information is also included, as well as the
tiles individual indices. Methods `bout.get_tiles()`, `get_frames()`, and
`get_coords()` are also included to easily access this information **in tiles format**
as `numpy` arrays.

## Manual Edits

Manual edits to the processed trajectory can be passed to the `DataLoader`
through a JSON file. An example file can be seen below:

```json
{
  "A1_e1": [
    {"type": "add_bout", "session": 1, "bout": 253},
    {"type": "remove_bout", "session":  1, "bout": 253},
    {"type": "edit_tile", "session": 1, "bout": 252, "index": 4,
      "new_vals": {"discrete_loc": [3, 4]}
    },
    {"type": "remove_tile", "session": 1, "bout": 252, "index": 4},
    {"type": "add_tile", "session": 1, "bout": 252, "index": 4,
      "new_vals": {"in_frame": 111, "out_frame": 555, "discrete_loc":  [3, 4]}
    }
  ]
}
```

This example file shows the correct structure and all the possible types of manual
fixes. If we interpret the JSON file as a `dict`, it's indexed by experiment names.

For each experiment, we will have a list of operations that will be applied
**in order** to the processed data. It is important to notice the order of the
operations because indices will change dynamically to reflect the updates made.

Each operation is a `dict` that must have the key `type`. The type of the operation
will define the other keys needed. We have the following 7 operation types:

* `"add_bout"`: Adds an empty bout. Extra parameters:
    * `"session"`: the index of the session in which the bout will be added;
    * `"bout"`: the index of the bout after it is inserted. All bouts that had
  indices such that `idx >= bout` will be moved one position further.
* `"remove_bout"`: Removes a bout. Extra parameters:
    * `"session"`: the index of the session from which the bout will be removed;
    * `"bout"`: the index of the removed bout. All bouts that had
  indices such that `idx > bout` will be moved one position back.
* `"merge_bouts"`: Merges a consecutive run of bouts into one. Extra parameters:
    * `"session"`: the index of the session containing the bouts;
    * `"start_bout"`: the index of the first bout in the run;
    * `"end_bout"`: the index of the last bout in the run (must be `> start_bout`).
* `"split_bouts"`: Splits one bout into two at a tile boundary. Extra parameters:
    * `"session"`: the index of the session containing the bout;
    * `"bout"`: the index of the bout to split;
    * `"index"`: the tile index at which the bout is split.
* `"remove_tile"`: Removes a tile in a bout. Extra parameters:
    * `"session"`: the index of the session from which the tile will be removed;
    * `"bout"`: the index of the bout from which the tile will be removed;
    * `"index"`: the index of the removed tile. All tiles that had
  indices such that `idx > index` will be moved one position back.
* `"add_tile"`: Adds a tile in a bout. Extra parameters:
    * `"session"`: the index of the session in which the tile will be added;
    * `"bout"`: the index of the bout in which the tile will be added;
    * `"index"`: the index of the tile after it is inserted. All tiles that had
  indices such that `idx >= index` will be moved one position further.
    * `"new_vals"`: a `dict` with the values of the added tile. It can have the
  following keys (missing keys will have value `None`):
      * `"in_frame"`: the first frame in which the mouse is in the tile;
      * `"out_frame"`: the last frame in which the mouse is in the tile;
      * `"discrete_loc"`: the position of the tile in the maze in the form
      `[column, row]`, in which `column` is indexed from zero, growing from
      left to right, and `row` is indexed from zero, growing from bottom to top.
* `"edit_tile"`: Edits a tile in a bout. Extra parameters:
    * `"session"`: the index of the session in which the tile will be edited;
    * `"bout"`: the index of the bout in which the tile will be edited;
    * `"index"`: the index of the tile that will be edited.
    * `"new_vals"`: a `dict` with the values that will be edited in the tile.
  It can have the following keys (missing keys will be left with original values):
      * `"in_frame"`: the first frame in which the mouse is in the tile;
      * `"out_frame"`: the last frame in which the mouse is in the tile;
      * `"discrete_loc"`: the position of the tile in the maze in the form
      `[column, row]`, in which `column` is indexed from zero, growing from
      left to right, and `row` is indexed from zero, growing from bottom to top.

See also `docs/data_contracts.md` §11 for the canonical `manual_fixes.json`
contract and the load-bearing application order.

## Data Filtering

Trajectories and Sessions can be easily filtered using the `filter(criteria)`
method. `criteria` should be a function or a list of functions that return
`True` if a given bout should be kept by a filter. All criteria must be met
for a bout to be kept.

Criteria can also be `str` with names of pre-implemented criteria. We have the
following available:
* `"outbound"`: keeps only outbound bouts;
* `"homebound"`: keeps only homebound bouts;
* `"traverse"`: keeps only bouts that begin at home cage and end in the outer
water port or vice-versa;
* `"sortie"`: keeps only bouts that are not traverses;
* `"H-O"`, `"O-H"`, `"H-H"`, `"O-O"`: keep only the specific start–end bout type.

For example, we can filter just the outbound traverses from experiment `D4_t1`
and plot bout 12 of session 1 with the following code:
```python
filtered_data = data['D4_t1'].filter(['outbound', 'traverse'])
filtered_data[1][12].plot()
```


## Nomenclature

### Graph representations of masks

1. Corridor graph
    - nodes: all corridors in the mask
    - edges: all holes connecting corridors
    - Mask A, B, C are isomorphic at this level
2. Tile graph
    - nodes: all tiles in the mask
    - edges: all holes and borders between the tiles
    - Mask A, B, C has the same number of nodes

The corridor graph is **bipartite** (horizontal corridors 0–10 ↔ vertical corridors 11–21;
holes connect only across the two sets). Non-learning random-walk baselines on either graph —
expected completion steps and corridor errors for a forward-biased first-order Markov walker —
are provided by `manhattan_maze.random_walk` (`walker_metrics`, `expected_error_rate`,
`walker_choice_ratio`; table below); see
[`data_contracts.md` §13](data_contracts.md#13-random-walk-completion-metrics-random_walkpy).

### Bout naming convention

The two water ports:
- Home port (H): located in the home cage
- Out port (O): located at the end of the maze, central corridor on the top layer

Bout naming format: "starting port - ending port"
1. Basic references
   - "H-H": home port to home port
   - "H-O": home port to out port
   - "O-H": out port to home port
   - "O-O": out port to out port
2. Categories
   - "H*": bouts that start from the home port
   - "O*": bouts that start from the out port ("O-H" homebound traverse or "O-O" sortie)
   - Traverses: "H-O", "O-H" (bouts that end at the opposite port)
     - "H-O": outbound traverse
     - "O-H": homebound traverse
   - Sorties: "H-H", "O-O" (bouts that end at the same port)
   - Note: traverses are most likely rewarded at the end, but not necessarily —
     the mouse might go directly into the home cage.

### Manuscript-aligned accessors

The published per-bout/per-session quantities have descriptive method names that map
directly to the manuscript symbols (full definitions and units in
[`notation_guide.md`](notation_guide.md)):

| Method / attribute | Manuscript symbol | Returns |
|--------------------|-------------------|---------|
| `Bout.get_duration_s(sleep_threshold=5)` | $D_{a,b}$ | Sleep-thresholded traverse/bout duration (seconds) |
| `Bout.get_turn_error_rate()` / `Bout.count_error(unit="turn", error_type="rate")` | $E_{a,b}$ | First-decision-per-hole, approach-conditioned turn error rate in [0, 1]; `error_type="count"` gives the raw count (raises for Mask D) |
| `Bout.get_hole_decisions()` | — | Chosen heading at **every** hole crossing, passes included (the turn-RL input; `get_allocentric_turns` records only direction changes) |
| `Bout.get_graph_error(unit="corridor", error_type="rate")` | $\rho$ | Corridor (or `unit="tile"`) error rate of a bout: fraction of steps that do not reduce the distance to the goal, which defaults to the bout's last node (`goal=-1`). `error_type="count"` gives the count $e$. Per session: `Session.get_bout_stats("corridor error rate")` (also `"corridor error"`, `"tile error rate"`, `"tile error"`) |
| `Bout.get_corridor_transition_matrix(normalize=True)` | $T^{(q)}$ | 22×22 directed corridor transition matrix (row = destination, column = source) |
| `Session.get_bottleneck_choice_ratio(bottleneck_node=1, outbound_bottleneck_neighbor=19, homebound_bottleneck_neighbor=12, rewarded=True)` | $R_{\mathrm{G}\to\star}$ | Per-journey bottleneck choice ratio at the gateway (Mask D; Eq. 8) |
| `Session.get_three_traverse_similarity_matrix()` | $J_{O,O}, J_{H,H}, J_{O,H'}$ | Tuple `(j_oo, j_hh, j_oh_prime)` of adjusted-Jaccard matrices |
| `Session.slice_to_journeys()` | journeys | Sub-sessions split at traverse boundaries (some slices are sortie-only) |
| `Session.reward_interval_seconds` | reward interval | Inter-reward intervals (seconds) |
| `analysis.first_traverse_forward_bias(session)` | $\hat\beta$ | Empirical forward bias over a session's first traverse (Eq. 19; `random_walk.reversal_forward_bias` / `forward_bias_mle` underneath) |
| `random_walk.walker_metrics(mask, beta, unit)` | $\bar\tau(\beta)$, $\mathcal{E}(\beta)$ | Random-walker completion time & expected corridor errors (`sec:walker`; see `data_contracts.md` §13) |
| `random_walk.expected_error_rate(adj, dist_to_goal, start, goal, beta)` | $\langle\rho\rangle(\beta)$ | Walker-expected per-traverse error rate — the corridor/tile chance lines (0.40 A, 0.47 D) |
| `random_walk.walker_choice_ratio(adj, start, goal, gateway, target, beta)` | $\bar R_{\mathrm{G}\to\star}(\beta)$ | Walker-expected bottleneck choice ratio (Eq. 23; 0.30 / 0.32 at $\beta=0.5$) |
| `random_walk.simulate_traverse_similarity(mask, beta)` | — | Simulated walker traverse-similarity null (route-similarity chance line 0.36) |

The exponential learning-curve fits use `delta` ($\delta$, duration) and `epsilon`
($\epsilon$, turn error) as the learning-rate parameters; see
`scripts/config.py` (`CURVE_FIT_SPECS`).

## Supplementary video clips (manuscript preparation only)

> **Not for public use or figure reproduction.** `scripts/video/generate_annotated_videos.py`
> and `scripts/video/generate_supplementary_video_clips.py` render the annotated
> behavioral clips for the manuscript's supplementary videos. They are **not part
> of the reproducible pipeline**, are excluded from the tests and reproducibility
> guarantees, and **cannot be run from a released checkout** — they require raw
> behavioral videos and DeepLabCut tracking that are not distributed with this
> repository and only exist on the acquisition machine.

See [Supplementary video clips](../README.md#supplementary-video-clips-manuscript-preparation-only)
in the README for details. The `Bout`/`Session` API these scripts consume is the
same one documented above.
