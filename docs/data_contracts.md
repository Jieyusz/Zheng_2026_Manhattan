# Data Contracts — Manhattan Maze

This document describes every core data object in the pipeline: its required columns/fields,
units, allowed values, and known failure modes. It is intended as a reference for refactoring,
testing, and onboarding.

---

## Table of Contents

1. [Coordinate System](#coordinate-system)
2. [raw\_trajectory\_df](#1-raw_trajectory_df)
3. [processed\_bout\_df\_list](#2-processed_bout_df_list)
4. [bout\_df](#3-bout_df)
5. [tiles\_df](#4-tiles_df)
6. [corridors\_df](#5-corridors_df)
7. [Mask object](#6-mask-object)
8. [metadata CSV](#7-metadata-csv)
9. [room\_status\_df](#8-room_status_df)
10. [reward\_df](#9-reward_df)
11. [Session.reward\_interval\_seconds](#10-sessionreward_interval_seconds)
12. [manual\_fixes JSON](#11-manual_fixes-json)
13. [figure\_data files](#12-figure_data-files)
14. [Random-walk completion metrics](#13-random-walk-completion-metrics-random_walkpy)

---

## Coordinate System

All maze coordinates follow a 2D (col, row) / (x, y) convention.
The maze is modelled as two logical floors stacked on top of each other.

| Symbol | Meaning | Range (default maze\_size=11) |
|--------|---------|-------------------------------|
| `x` (col) | horizontal position, increases East | 0 – 10 |
| `y` (row) | vertical position, increases North | 0 – 10 |
| `z` (floor) | 0 = bottom floor (horizontal corridors), 1 = top floor (vertical corridors) | 0 or 1 |
| `tile` index | `x + y*size + z*size²` | 0 – 241 |
| `corridor` index | horizontal (z=0): `y` (0–10); vertical (z=1): `x + size` (11–21) | 0 – 21 |

**Home port**: `(x=0, y=5, z=0)` → tile 55, corridor 5.  
**Out port**: `(x=5, y=9, z=1)` → tile 225, corridor 16.

These defaults are set in `DataLoader.__init__` and are propagated to every `Mask`.
Changing them redefines what counts as a traverse and invalidates all learning metrics.

---

## 1. `raw_trajectory_df`

**Source**: `data/trajectories/raw/*cpf_df.pickle` (one file per experiment nickname).  
**Produced by**: DeepLabCut tracking + custom cell-position decoder (external pipeline).  
**Read by**: `DataLoader._load_raw_trajectory`.

### Schema

| Column | dtype | Allowed values | Notes |
|--------|-------|---------------|-------|
| `cell` | `str` | See table below | Label for the maze cell the animal occupies this frame |
| `frame` | `int64` | ≥ 0, monotonically increasing | Absolute frame index in the video; not reset per session |

### `cell` value vocabulary

| Pattern | Meaning                                                                           |
|---------|-----------------------------------------------------------------------------------|
| `"H"` | Animal in home cage chamber (outside maze)                                        |
| `"HtM"` | Home-to-Maze transition chamber (outside maze and connected to entrance corridor) |
| `"col-row"` e.g. `"3-7"` | In-maze tile at column 3, row 7                                                   |
| `"5-10"` | Out port (top of maze)                                                            |
| `"low_likelihood"` | DLC tracking confidence below threshold                                           |
| `"outside_ROIs"` | Animal detected outside all regions of interest                                   |

### Invariants

- `frame` is always non-negative and strictly increases across rows.
- `cell` strings for in-maze tiles always parse as `"int-int"` with both parts in [0, 10].
- `"HtM"` rows are always excluded before segmentation (`exclude_HtM=True` default).
- `"low_likelihood"` and `"outside_ROIs"` are dropped in `generate_cell_sequence_df`
  before condensation into cell-sequence format.

### Failure modes

- Missing or duplicate frame numbers cause incorrect bout timestamps.
- A `cell` value not in the vocabulary above passes silently through `generate_cell_sequence_df`
  (the `-` split will raise `ValueError` only later in `bouts_to_tiles_format`).
- Files from different DLC model versions may have different column names or additional columns;
  `DataLoader._load_raw_trajectory` reads the entire pickle without schema validation.

---

## 2. `processed_bout_df_list`

**Source**: `data/trajectories/processed/{nn}.pickle`.  
**Produced by**: `DataLoader._generate_processed_trajectory` → cached to disk.  
**Read by**: `DataLoader._load_trajectory`.

### Structure

```
List[                         # sessions (one per mask configuration in the experiment)
    List[                     # bouts within the session
        pd.DataFrame          # see bout_df contract (§3)
    ]
]
```

The outer list length equals the number of mask configurations in `Config_label_list` for
that experiment. The inner list length is the number of valid bouts in that session.

### Invariants

- Session order matches the order of entries in the room-status file and `Config_label_list`.
- Every inner `DataFrame` satisfies the `bout_df` contract (§3).
- An empty inner list (zero bouts) is allowed and represents a session with no valid maze runs.
- The file is regenerated when `force_reprocess=True`; cached files are not invalidated
  automatically when fix logic changes.

### Failure modes

- Cache staleness: if the QC pipeline or manual-fixes JSON is updated after caching, the
  on-disk file will contain stale data. Must set `force_reprocess=True` to refresh.
- Pickle protocol version mismatch between Python versions can cause `UnpicklingError`.

---

## 3. `bout_df`

**The fundamental unit of trajectory data.**  
Stored inside `processed_bout_df_list` and also accessible as `Bout.bout_df`.

### Schema

| Column | dtype | Allowed values | Units |
|--------|-------|---------------|-------|
| `in_frame` | `int64` | ≥ 0 | absolute video frame number |
| `out_frame` | `int64` | ≥ `in_frame` | absolute video frame number |
| `discrete_loc` | `tuple(int, int)` | `(col, row)` with col, row ∈ [0, 10] | maze grid position |

### Row semantics

Each row represents the animal occupying a single maze tile continuously.
- `in_frame`: first frame the animal was assigned to this tile.
- `out_frame`: last frame before moving to the next tile.
- `discrete_loc`: `(col, row)` — a Python `tuple` of two Python or NumPy `int`.

**`out_frame` of row k must equal `in_frame` of row k+1 minus 1** (no gaps in frame coverage)
after QC processing. Minor violations (off-by-one) may remain at bout boundaries.

### Minimum length

A valid bout has **≥ 3 rows** (`_check_no_empty_bouts` enforces `min_length=3`).

### Start / end constraints (post-QC)

- Row 0: `discrete_loc` must be `home_pos = (0, 5)` or `out_pos = (5, 9)`.
- Row −1: `discrete_loc` must be `home_pos` or `out_pos`.
- A bout starting and ending at the **same** port is a sortie (H-H or O-O).
- A bout starting at one port and ending at the other is a traverse (H-O or O-H).

### Movement constraints (post-QC)

Between any two consecutive rows, `discrete_loc` must change by exactly 1 in either `col`
or `row`, but not both (no diagonal moves). Changes in both dimensions simultaneously indicate
a turn passing through a hole and should be split into two rows by the QC pipeline.

### Failure modes

- `discrete_loc` stored as a `list` instead of `tuple` in older cached files. The code
  calls `tuple(val)` during manual fixes but `bouts_to_tiles_format` creates tuples natively.
- Frame overlap between consecutive bouts can occur if `_check_first_and_last_coords`
  extends an endpoint by extrapolating with a negative duration.
- NaN-valued `in_frame`/`out_frame` can appear after `_add_coords` if `new_vals` is
  incomplete; downstream `tiles_df` construction will fail with a type error.

---

## 4. `tiles_df`

**Derived from `bout_df` inside `Bout._build_tiles_df`.**  
Accessed as `Bout.tiles_df`.  
Each row represents the animal on a **tile** (a maze cell with explicit floor assignment).

### Schema

| Column | dtype | Allowed values | Units |
|--------|-------|---------------|-------|
| `in_frame` | `int64` | ≥ 0 | absolute video frame |
| `out_frame` | `int64` | ≥ `in_frame` | absolute video frame |
| `tile` | `int64` | 0 – 241 (for size=11) | tile index = `x + y*11 + z*121` |
| `x` | `int64` | 0 – 10 | column (East) |
| `y` | `int64` | 0 – 10 | row (North) |
| `z` | `int64` | 0 or 1 | floor (0=horizontal, 1=vertical) |

### Construction rule

At every hole in the mask, the mouse transitions between floors (z=0 ↔ z=1).
`_build_tiles_df` detects this by comparing the direction of movement before and after each
tile. If the floor changes, the tile is **split at the midpoint frame** into two rows:
one for each floor. This means `len(tiles_df) ≥ len(bout_df)`.

### Invariants

- `tile = x + y*size + z*size²`, consistent with `utils.xyz_to_ti`.
- `x`, `y`, `z` are always derivable from `tile` via `utils.ti_to_xyz`.
- Tile 55 = home tile `(0,5,z=0)`. Tile 225 = out tile `(5,9,z=1)`.
- Row count is `len(bout_df) + n_holes_visited` (each hole adds one split row).

### Failure modes

- If `bout_df` has fewer than 2 rows, `_build_tiles_df` raises `ValueError` ("must have at
  least two tiles"). This should not occur after `_check_no_empty_bouts`.
- `z_xy` infers floor from whether two consecutive positions share the same column (vertical =
  z=1) or the same row (horizontal = z=0). If a bout begins at the first tile, the floor of
  tile 0 is inferred from tile 1 — if the first two tiles are at the same position,
  `z_xy` returns 0 by default.

---

## 5. `corridors_df`

**Derived from `tiles_df` inside `Bout._build_corridors_df`.**  
Accessed as `Bout.corridors_df`.  
Each row represents one continuous run in a single corridor.

### Schema

| Column | dtype | Allowed values | Units |
|--------|-------|---------------|-------|
| `in_frame` | `int64` | ≥ 0 | absolute video frame |
| `out_frame` | `int64` | ≥ `in_frame` | absolute video frame |
| `corridor` | `int64` | 0 – 21 (for size=11) | corridor index |

### Corridor index encoding

| Range | Axis | Formula |
|-------|------|---------|
| 0 – 10 | horizontal (z=0) | `y` value of the corridor |
| 11 – 21 | vertical (z=1) | `x + 11` |

Home corridor = 5. Out corridor = 16.

### Construction rule

Consecutive tiles in the same corridor are condensed into a single row.
The `in_frame` is taken from the first tile in the run; `out_frame` from the last.

### Invariants

- `len(corridors_df) ≤ len(tiles_df)`.
- Consecutive rows always have different `corridor` values (consecutive same-corridor
  runs are merged by `df_condense_consecutive_repeats`).
- Corridors in range 0 – 10 correspond to horizontal traversal (floor z=0).
- Corridors in range 11 – 21 correspond to vertical traversal (floor z=1).

### Failure modes

- A `bout_idx` column is added dynamically to `corridors_df` by `Session.concat_corridors_df`
  (not present on the raw `Bout.corridors_df`). Code that reads this column will fail if
  called on a `Bout` directly rather than through `Session.concat_corridors_df`.

---

## 6. `Mask` object

**Source**: `data/masks/holes_{name}.npy` for hole geometry.
**Instantiated by**: `DataLoader._load_mask`.

The `Mask` object represents the physical maze geometry and the graph derived from that
geometry. It contains no analysis logic. Every mask is a plain `Mask`: there is no
special-JSON side-channel and no `Mask` subclass. Mask-specific behaviour is keyed off
`Mask.name` — see *Mask-D annotations* below.

All graph products (tile/corridor adjacency, Floyd–Warshall distances, shortest paths) are
computed at construction time and stored as attributes.

### Attributes

| Attribute | Type | Description |
| --- | --- | --- |
| `name` | `str` | Exact configuration name used by the data loader, e.g. `'O'`, `'A'`, `'B'`, `'C'`, `'D'`, `'E'`, `'F'`, `'AO'`, `'A_flipped'`, `'C_flipped'`, `'D_flipped'`, `'DT'`. Reduced masks are named `'<original>_reduced'`. |
| `size` | `int` | Maze grid dimension. 11 for production masks; `size - 2` after `remove_outskirts()`. |
| `holes_coords` | `np.ndarray` shape `(n_holes, 2)` dtype `int` | Hole coordinates as `[[col, row], ...]`. |
| `holes_list` | `list[tuple[int, int]]` | Same hole coordinates as `(col, row)` tuples. |
| `home_coordinates` / `out_coordinates` | `tuple[int, int, int]` | Full `(x, y, z)` port coordinates as passed in by the loader. |
| `home_pos` / `out_pos` | `tuple[int, int]` | Port coordinate `(col, row)`. In the full frame, `(0, 5)` and `(5, 9)`. |
| `home_tile` / `out_tile` | `int` | Tile index of each port. In the full frame, 55 and 225. |
| `home_corridor` / `out_corridor` | `int` | Corridor index of each port. In the full frame, 5 and 16. |
| `tiles_adj_mat` | `np.ndarray` `(2·size², 2·size²)` | Symmetric tile adjacency matrix across the two maze layers. |
| `tiles_indices` | `np.ndarray` | Tile index grid for the current frame. |
| `tiles_shortest_distances` | `np.ndarray` `(2·size², 2·size²)` `float64` | All-pairs shortest-path distances between tiles (`inf` when disconnected). |
| `tiles_shortest_path` | `list[int]` | One shortest tile path `home_tile` → `out_tile`, inclusive. |
| `corridors_adj_mat` | `np.ndarray` `(22, 22)` | Symmetric corridor adjacency matrix. |
| `corridors_shortest_distance` | `np.ndarray` `(22, 22)` `float64` | All-pairs shortest-path distances between corridors. **Singular** — unlike `tiles_shortest_distances`. |
| `corridors_shortest_path` | `list[int]` | One shortest corridor path `home_corridor` → `out_corridor`, inclusive. |
| `n_guaranteed_transitions_for_adjusted_jaccard` | `int` (read-only property) | Guaranteed-transition correction for this mask: 3 for `'D'`/`'D_flipped'`, 0 otherwise. |

There are **no** `canonical_name`, `variant`, `coordinate_frame` or `special` attributes, and no
stored `correct_turns_*` dictionaries. The correct-turn map is computed on demand by the method
`Mask.get_correct_turns(homebound=False, home=None, goal=None)`, which returns
`dict[(col, row) -> 'N'|'S'|'E'|'W']` for holes on the shortest path; `correct_approach_map()`
returns the approach-conditioned form.

### Indexing and coordinate conventions

* Hole and port coordinates are always `(col, row)`, not `(row, col)`.
* Tile IDs are integer indices over the two maze layers.
* Corridor IDs are integer indices in `[0, 21]`.
* Internal array indices are 0-based.
* Manuscript-facing traverse numbers and bout numbers are 1-based.
* `traverse_idx` / `bout_idx` mean 0-based internal indices;
  `traverse_number` / `bout_number` mean 1-based display numbers.
* The symbol `b` is reserved for the manuscript's traverse index and should not be reused as a
  generic code variable.

### Invariants

* `holes_coords` contains only valid maze positions: `col, row ∈ [0, size - 1]`, with no duplicates.
* `holes_list == [tuple(x) for x in holes_coords]`.
* `tiles_adj_mat` and `corridors_adj_mat` are symmetric.
* `tiles_adj_mat[i, j] = 1` iff tiles `i` and `j` are adjacent within a layer or connected across
  layers by a valid hole.
* `corridors_adj_mat[i, j] = 1` iff corridors `i` and `j` are connected through a valid hole.
* `tiles_shortest_path[0] == home_tile` and `tiles_shortest_path[-1] == out_tile`.
* `corridors_shortest_path[0] == home_corridor` and `corridors_shortest_path[-1] == out_corridor`.
* `corridors_shortest_distance[home_corridor, out_corridor]` equals the minimum number of
  corridor transitions required to solve the maze.
* Full-frame and reduced-frame masks must not be mixed in the same graph or corridor-index
  analysis — corridor indices mean different things in the two frames.

### Failure modes

* If `data/masks/holes_{name}.npy` is missing for a mask listed in `Config_label_list`,
  `DataLoader` raises `FileNotFoundError` at construction.
* `remove_outskirts()` returns a **new** `Mask` of size `size - 2` named `'<original>_reduced'`,
  with all hole coordinates shifted by `-1`. It carries no marker distinguishing it from a
  full-frame mask beyond the name, so mixing frames fails silently rather than loudly.
* Holes that fall outside the reduced grid are **kept** by `remove_outskirts()`; the caller is
  responsible for filtering.
* A reduced mask must not be inserted into `DataLoader.masks` under the original full-frame key.

### Mask-D annotations

Mask D has additional scientific structure — two bicliques joined through a bottleneck corridor.
These annotations are **not** stored on the `Mask` object and **not** loaded from JSON. They live
in one place, as hardcoded constructor defaults:

```text
manhattan_maze/mask_d.py  ->  class MaskDSpec
```

`MaskDSpec()` with no arguments encodes the standard Mask-D layout. Every field is overridable,
but no caller in the repo overrides any of them.

| Field | Default | Meaning |
| --- | --- | --- |
| `bottleneck_corridor_indices` | `[1]` | The bottleneck corridor joining the two bicliques |
| `biclique_1_corridor_indices` | `[5, 13, 3, 15, 7, 17, 9, 19]` | Home-side biclique, in plot order |
| `biclique_1_groups` | `[[5, 3, 7, 9], [13, 15, 17, 19]]` | The two parts of the home-side K₄,₄ |
| `biclique_2_corridor_indices` | `[12, 4, 18, 6, 20, 8, 14, 2]` | Out-side biclique, interleaved for visualization |
| `biclique_2_groups` | `[[14, 18, 20, 12], [4, 6, 8, 2]]` | The two parts of the out-side K₄,₄ |
| `shortest_path_corridor_indices` | `[5, 19, 1, 12, 2, 16]` | Shortest corridor path, home → out |
| `unvisited_corridors` | `[0, 10, 11, 21]` | Outskirt corridors excluded from the analysis space |
| `home_corridor` / `out_corridor` | `[5]` / `[16]` | Port corridors |
| `out_key_transitions` | `[[19, 1], [1, 12], [2, 16]]` | Bottleneck-crossing transitions scored outbound |
| `home_key_transitions` | `[[12, 1], [1, 19]]` | Bottleneck-crossing transitions scored homebound |
| `out_node_set` / `home_node_set` | `(19, 1, [3, 7, 9])` / `(12, 1, [4, 6, 8])` | `(start, goal, control nodes)` for the choice-ratio readout |

Derived at construction: `plot_corridor_order`, `corridor_index_order`,
`shortest_path_corridor_order`, `corridor_order_operator_array`, and
`corridor_color_indices_dict` (the per-group colour map used by the Mask-D figures).

Consumed by `manhattan_maze/analysis.py` and by `scripts/plot_d_full.py`, `plot_d_supp.py`,
`plot_algorithm.py`, `gen_endotaxis.py`, `gen_ac_mem.py`, `defense_plots.py`, among others.
Removing the outskirt corridors leaves the 18×18 corridor space used by
`"Wildtype D corridor transition matrices"` (§12).

### Adjusted-Jaccard correction

Mask D's biclique bottleneck forces three transitions on every shortest path, so they must not be
scored as retracing. The correction is **keyed by mask name, never hardcoded at the call site**:

```python
# manhattan_maze/mask.py
N_GUARANTEED_TRANSITIONS_FOR_ADJUSTED_JACCARD = {"D": 3, "D_flipped": 3}
```

* Read it through the `Mask` property `mask.n_guaranteed_transitions_for_adjusted_jaccard`,
  which returns 0 for any mask absent from the mapping — so non-D masks get standard Jaccard.
* It is consumed by `similarity.transition_vec_similarity(bmatrix_1, bmatrix_2,
  n_guaranteed_transitions)`, a **required** parameter with no default, which subtracts it from
  both the intersection and the union and raises `ValueError` if the adjusted union goes negative.
* Never subtract a literal `3` at a call site, and never apply the correction to a non-D mask.
* Homebound retracing similarity uses the transposed homebound transition matrix, corresponding
  to $J_{\mathrm{O,H'}}$ in the manuscript.

### Tests

`tests/test_mask_d_config.py` pins the Mask-D configuration:

1. `test_bottleneck_corridor_matches_the_library_default` — the bottleneck corridor used by the
   scripts matches `MaskDSpec`'s default.
2. `test_transition_specs_use_the_constant` — the key-transition specs are derived from the
   constant rather than re-listed.
3. `test_mask_d_example_id_indexes_the_pinned_animals` — `config.MASK_D_EXAMPLE_ID` still selects
   the pinned example animal.

`tests/test_mask_golden.py` pins the mask geometry itself (hole sets and graph products).

---

## 7. Metadata CSV

**Path**: `data/manhattan_metadata_published.csv` — the analysed set, and what
`scripts/config.py:91` feeds every figure. `data/manhattan_metadata_all.csv` is the superset
(it additionally holds recordings that reach no figure) and is used only for sensitivity checks.
**Read by**: `DataLoader._get_metadata`.

> **The published CSV is hand-maintained and has no generator — it *is* the analysis source.**
> Never regenerate it or re-sort it from `_all`: it carries publication-only `Notes` and its row
> order feeds `DataLoader.nicknames`. Editing it in a spreadsheet is also hazardous, because a
> `;` inside `Notes` gets split into phantom trailing columns on round-trip.

> **Known code defect.** `DataLoader.__init__`'s default is still
> `metadata_filename="manhattan_metadata_wildtype.csv"` (`manhattan_maze/data_loader.py:27`),
> a file that does not exist in this repo. Every production caller overrides it via
> `config.DATALOADER_KWARGS`, so the default is unreachable in practice — but a new caller
> relying on it will fail.

### Schema

| Column | dtype | Allowed values | Notes |
|--------|-------|---------------|-------|
| `Nickname` | `str` | `"{Animal}_{experiment_code}"` e.g. `"Z9_t1"` | Unique identifier for one recording session |
| `Sex` | `str` | `'M'`, `'F'` | Animal sex |
| `Age` | `int64` | > 0 | Age in days at experiment start |
| `Genotype` | `str` | `'BL6J'`, `'HO'`, `'WT'` | `BL6J` = wildtype control; `HO` = acortical; `WT` = wildtype |
| `Room` | `str` | free text | Recording room identifier |
| `Condition` | `str` | `'Single_north'`, etc. | Housing condition |
| `Experimenter` | `str` | two-letter initials | Experimenter who ran the session; not used computationally |
| `Config_label_list` | `str` | comma-separated mask names e.g. `"O, A"` | Ordered list of mask configurations applied in this recording |
| `Notes` | `str` / NaN | free text | Experimenter notes; not used computationally |

**Derived column** added by `_get_metadata`:

| Column | Type | Rule |
|--------|------|------|
| `Animal` | `str` | `Nickname.split("_")[0]` — the animal identifier |

### `Config_label_list` parsing

`DataLoader._get_mask_labels` parses this column as:
```python
mask_labels = field.strip('][').split(', ')
```
The space after the comma is significant. A missing space (e.g. `"O,A"`) will produce
incorrect mask names and silently use wrong configurations.

### Invariants

- Every `Nickname` must have exactly one matching `verified_room_status` file and one
  `raw_trajectory` file.
- The number of mask labels in `Config_label_list` must equal the number of
  `"Configuration_*"` rows in the corresponding room-status file.
- `Age` values for the same animal across multiple recordings should increase monotonically.

### Failure modes

- Trailing whitespace in `Config_label_list` entries produces mask names like `"A "` that
  will not match any key in `DataLoader.masks`, raising `KeyError`.
- Do not reintroduce a trailing comma on the data lines. Until 2026-09-16 both metadata
  CSVs ended every line with one, producing a header-less `Unnamed: N` column that
  `drop_unnamed_column` does not remove (it only strips `Unnamed: 0`). Because that column
  was header-less and almost entirely empty, spreadsheet sorts and mid-file row inserts
  auto-detected a range that excluded it, leaving its free-text values frozen at their old
  line positions and silently re-attached to the wrong animals — this happened at least
  four times between 2026-05 and 2026-09. Multi-clause notes belong in `Notes`, joined
  with `"; "`.

---

## 8. `room_status_df`

**Path**: `data/verified_room_status/{nn}*.csv`.  
**Read by**: `DataLoader._get_room_status`, `_get_session_timestamps`.

### Schema

| Column | dtype | Allowed values | Notes |
|--------|-------|---------------|-------|
| *(index)* | `int` | — | Row index; unnamed column, dropped by `drop_unnamed_column` |
| `Status` | `str` | See below | Event type |
| `Start_frame` | `int64` | ≥ 0 | Inclusive start frame of the event |
| `End_frame` | `int64` | ≥ `Start_frame` | Inclusive end frame of the event |
| `color` | `str` | matplotlib color string | Display color for visualisation; not used computationally |

### `Status` vocabulary

| Pattern | Meaning |
|---------|---------|
| `"Change"` | Maze reconfiguration period (excluded from analysis) |
| `"Configuration_N"` | Active session with mask index N (0-based). N must be sequential. |
| `"Entry"` | Experimenter entry event |

### `_get_session_timestamps` extraction rule

Only rows whose `Status` contains the string `"Configuration"` are used.
They are matched positionally to `Config_label_list` entries in the metadata.

### Invariants

- The count of `"Configuration_*"` rows must equal `len(Config_label_list)` for the same
  experiment. Mismatch raises `ValueError` at construction time.
- `Start_frame` and `End_frame` must be non-overlapping across sessions of the same experiment.
- Frame numbers are in the same absolute reference as the raw trajectory file.

### Failure modes

- Manual edits to room-status files that change `Start_frame`/`End_frame` require
  `force_reprocess=True` to take effect (cached processed files are not invalidated).
- If the room-status file path glob returns multiple files, the **last** one alphabetically
  is used (implying date-sorted filenames are the convention).

---

## 9. `reward_df`

**Path**: `data/rewards/{nn}*.csv`.  
**Read by**: `DataLoader._get_reward_df`.

### Schema

| Column | dtype | Allowed values | Notes |
|--------|-------|---------------|-------|
| *(index)* | `int` | — | Row index; unnamed column |
| `rwd_1` | `int64` | ≥ 0 | Frame number of first LED flash (reward trigger) |
| `rwd_2` | `float64` | ≥ 0 or NaN | Frame number of second LED flash (reward consumed); NaN if missing |

### Semantics

Each row is one reward event. `rwd_1` < `rwd_2` for the same event (reward trigger precedes
consumption). `rwd_2` may be NaN if the animal did not consume the reward (or the second LED
was not detected).

### Invariants of the reward table

1. `len(rwd_1) - len(rwd_2) ≤ 1` (at most one extra trigger without consumption).
2. For all paired rewards: `rwd_2[k] > rwd_1[k]` (consumption after trigger).

These held for every processed session, so the checker that asserted them
(`DataLoader._validate_rwd_df`) was never wired into the QC pipeline and has
been removed; the invariants are recorded here as documentation.

### Invariants

- Frame numbers are in absolute video reference (same coordinate as raw trajectory frames).
- `rwd_2` values are `float64` (not `int64`) because NaN forces pandas to upcast.

### Failure modes

- If `rwd_2` > `rwd_1` for *all* rows is not guaranteed (negative `rwd_differences` are
  printed as a warning but the data is not rejected).
- `extract_rwd_intervals_array` flattens both columns and sorts all values together, treating
  `rwd_1` and `rwd_2` symmetrically. The physical meaning of the combined sorted sequence is
  "all reward-related LED events", not "number of complete reward cycles".
- NaN values in `rwd_2` are included in `to_numpy().flatten()` and then filtered by the
  frame-range mask — NaN comparison with `>=` returns False, so NaN frames are excluded,
  but this is implicit and untested.

---

## 10. `Session.reward_interval_seconds`

**Computed by**: `Session.extract_rwd_intervals_array`.  
**Stored as**: `Session.reward_interval_seconds` (units: **seconds**). The former
`Session.rwd_int_array` alias has been removed; use `reward_interval_seconds` in code,
exports, and plot labels.

### Schema

`np.ndarray` of shape `(n_rewards,)` dtype `float64`.  
Each element is the time elapsed between consecutive reward events.

### Units

- Values are in **seconds** (frame differences divided by `FPS=30`), made explicit by the
  attribute name. The earlier "minutes" code comments were a documentation bug and
  have been removed.
- Downstream first-hour reward counts therefore use a **3600 s** threshold, e.g.
  `first_hour_rewards = len(rt[rt < 3600])` in `gen_wildtype_two_day_data.py` and the
  `np.cumsum(...) < 3600` form in `gen_acortical_learning.py`.

### Invariants (as currently computed)

- Values are in **seconds** (frame differences divided by `FPS=30`).
- The first element is the time from `Session.first_frame` to the first reward frame.
- Subsequent elements are inter-reward intervals.
- If `reward_df` is empty, `reward_interval_seconds` is an empty list `[]` (not a numpy array).

### Failure modes

- Returns `[]` (Python list, not ndarray) when `reward_df` is empty. Code that calls
  `.shape` or numpy operations on the result will fail.
- NaN in `rwd_2` column is silently excluded (see §9), so the event count may be lower than
  expected if many rewards went unconsumed.

---

## 11. `manual_fixes` JSON

**Path**: `data/manual_fixes/manual_fixes.json`.  
**Read by**: `DataLoader.__init__`.

### Top-level structure

```json
{
  "Nickname": [ fix_object, fix_object, ... ],
  ...
}
```

Keys are experiment `Nickname` strings. Values are ordered lists of fix objects.

### Fix object schemas

All fix objects share `"type"`, `"session"` (0-based session index), and `"bout"` (0-based
bout index after prior fixes have been applied).

#### `remove_tile`

| Field | Type | Constraint |
|-------|------|------------|
| `"type"` | `str` | `"remove_tile"` |
| `"session"` | `int` | ≥ 0 |
| `"bout"` | `int` | ≥ 0 |
| `"index"` | `int` | tile index within bout (0-based) |

#### `edit_tile`

| Field | Type | Constraint |
|-------|------|------------|
| `"type"` | `str` | `"edit_tile"` |
| `"session"` | `int` | ≥ 0 |
| `"bout"` | `int` | ≥ 0 |
| `"index"` | `int` | tile index (0-based) |
| `"new_vals"` | `object` | keys from `{"discrete_loc"}` only in current data |
| `"new_vals.discrete_loc"` | `[int, int]` | `[col, row]`, both ∈ [0, 10] |

#### `remove_bout`

| Field | Type | Constraint |
|-------|------|------------|
| `"type"` | `str` | `"remove_bout"` |
| `"session"` | `int` | ≥ 0 |
| `"bout"` | `int` | ≥ 0 |

#### `merge_bouts`

| Field | Type | Constraint |
|-------|------|------------|
| `"type"` | `str` | `"merge_bouts"` |
| `"session"` | `int` | ≥ 0 |
| `"start_bout"` | `int` | ≥ 0 |
| `"end_bout"` | `int` | > `start_bout` |

*(Note: `split_bouts` and `add_bout` are implemented in code but not present in the current
`manual_fixes.json`.)*

### Application order (critical)

Within one experiment's fix list:
1. `remove_bout` fixes are sorted by `(session, bout)` **descending** and applied first
   (to avoid index shifts).
2. `add_bout`, `merge_bouts`, `split_bouts` are applied in JSON list order.
3. Tile-level fixes (`remove_tile`, `edit_tile`, `add_tile`) are applied after bout-level
   fixes. Removals are sorted **descending** by index; additions are applied in order.

**Bout and tile indices in the JSON refer to positions after all prior fixes in the same list
have been applied.** When editing the JSON manually, indices must be recalculated if any
earlier fix changes list lengths.

### Failure modes

- No schema validation occurs at load time. An unknown `"type"` key is silently skipped.
- A `"bout"` index that is out of range after preceding removals causes an `IndexError` at
  runtime with no indication of which fix entry triggered it.
- `"discrete_loc"` is stored as a JSON array `[col, row]`; `_apply_manual_coord_fixes`
  converts it to a `tuple` via `tuple(val)`. If `val` has more than 2 elements the resulting
  tuple is silently stored and will later cause a downstream coordinate error.

---

## 12. `figure_data` files

**Directory**: `data/figure_data/`.  
**Produced by**: `utils.save_modular_data`.  
**Read by**: `utils.load_all_figure_data` (called at the top of every `plot_*.py` script).

### File formats by Python type

| Serialisation | Extension | Used for |
|---------------|-----------|---------|
| `np.ndarray` | `.npy` | Per-animal metric arrays (duration, turn error rate, etc.) |
| `pd.DataFrame` | `.parquet` | Tabular data (learning count df, animal masks df, memory metrics) and all example-session/bout tables |
| Any other object (lists, dicts, fitted-curve tuples) | `.pkl` | Fit results, fit inputs, similarity matrices |

**No live objects.** Caches must not embed live `Session` / `Bout` / `Trajectory`
objects: they fail to unpickle the moment a class moves, and the back-reference chain
(`Bout.session` -> `Trajectory` -> every other session + the full mask library) makes them
enormous — a four-bout cache was 14.7 MB for 54 KB of actual bout data. Example sessions and
traverses are therefore exported as flat tables by `manhattan_maze.plot_data`; see
*Example-session tables* below.

The one permitted exception is `masks.pkl`, listed in `manhattan_maze.io.LIVE_OBJECT_PICKLE_ALLOWLIST`
because `Mask` objects must be *called* as objects downstream (`mask.plot`,
`mask.tiles_shortest_distances`), including by the array-based renderers, which take a `Mask`
argument. `tests/test_figure_cache_objects.py::TestNoLiveObjectsOnDisk` scans the directory and
fails on any other object pickle.

### Example-session tables

Each family of example sessions/bouts is exported as four keys, `"<base> {suffix}"`, written by
`utils.get_example_session_tables` (sessions) or `utils.get_example_bout_tables` (individual
bouts). Bases: `Mask A example`, `Mask D example`, `Acortical A example`, `Control A example`,
`Swap example`, `Overnight traverse example`, `Acortical E traverse example`,
`Acortical mem traverse example`.

| Suffix | Rows | Key columns |
|---|---|---|
| `bout steps` | one per `bout_df` row | `example, bout_idx, step, col, row` |
| `tile steps` | one per `tiles_df` row (longer: turn cells split per floor) | `example, bout_idx, step, in_frame, out_frame, tile, tile_distance` |
| `bout meta` | one per bout | `example, bout_idx, traverse_idx`/`label`, `bout_type, duration_s, start_frame, start_time_s, n_steps, is_ho, is_oh, cum_duration_s, session_idx` |
| `manifest` | one per session/bout | `cache, example, cohort_row, animal_name, session_idx, first_frame, last_frame, fps, mask_name, n_bouts, in_maze_end_s, session_span_s` |

Conventions that matter:

- **`example` is a positional index**, matching the `config.py` selectors
  (`MASK_A_EXAMPLE_ID`, `MASK_D_EXAMPLE_ID`, …), which index the old pickled lists. The animal
  name is a separate column.
- **Frames, not seconds.** `in_frame`/`out_frame` are absolute `int64` video frames and `fps`
  lives in the manifest, because consumers use four different time origins over the same rows
  (a sliced segment's own first frame, the parent session's first frame, the bout's *last*
  frame for `plot_tile_seq(inverse=True)`). The renderer picks the origin.
- **The superset is exported** — every bout of every example session — so the `config.py`
  selectors (`MASK_A_SEGMENT_BOUTS`, `MASK_D_MOTIF_TRAVERSES`, `EXAMPLE_TRAVERSE_INDICES`,
  `ACORTICAL_A_SEGMENT_BOUTS`, …) stay authoritative at *plot* time. The old
  `"… example segment"` / `"… example traverses"` caches are row selections on these.
- **Sorties carry `traverse_idx == -1`**, an explicit sentinel rather than a null: a null in an
  `int64` column promotes it to `float64` and traverse numbers render as `Trav.#1.0`.
- **Nothing is pre-binned or pre-derived.** The distance-over-time frame and the speed
  histogram's step-time point process are reconstructed at plot time by
  `utils.derive_tile_distance_table` / `utils.derive_step_times` / `utils.derive_bout_path_table`,
  because caching them too would store the same numbers three times. Regression tests assert
  each derived frame equals its extractor's output on a live session.

### Naming convention

File names are human-readable keys: `"{Genotype} {Mask} {metric}.{ext}"`.  
Examples:
- `Acortical Mask A duration.npy`
- `Wildtype A traverse duration.npy`
- `Control A duration fit input.pkl` (tidy frame + fit metadata; produced by `utils.save_curve_fit_input`, consumed by `gen_curve_fits.py`)
- `Control A duration fit results.pkl` (bootstrap fit tuple; written by `gen_curve_fits.py`)
- `Wildtype two day duration bootstrap params.pkl` (raw per-iteration bootstrap parameter draws; written by `gen_wildtype_two_day_data.py`)
- `Wildtype two day param ratios.parquet` (Day2/Day1 within-subject curve-derived ratio CIs, all metrics in one table) — the `param ratios` key name is retained for cache compatibility
- `Wildtype D corridor transition matrices.npy` / `Wildtype D corridor adjacency.npy` (outskirt-removed 18×18 corridor space; written by `gen_endotaxis.py`)
- `Mask D random walk corridor seq.npy` / `Mask D random walk learned signal Out.npy` / `Mask D random walk learned adjacency Out.npy` (seeded memoryless walk + endotaxis along it; written by `gen_endotaxis.py`, consumed by `plot_algorithm.py` C-E)

The key string is used as a `dict` key in `figure_data_dict` after `load_all_figure_data`.

**Plain-CSV side artifacts.** A few DataFrames are additionally mirrored to plain
`.csv` for human inspection, alongside their canonical `save_modular_data` copy:
`Acortical_learning_count_df.csv` (mirrors the `"Acortical learning count df"` frame;
written by `gen_ac_full_group.py` and read back by the acortical producers as the
learning-count source; traverse-based, 0 cutoff: `Traversed_animal_list` = animals with >= 1
traverse in >= 1 session on the mask, `Long_term_animal_list` = > 1 such session).
`Acortical_full_group_mask_outcome.csv` mirrors `"Acortical full group mask outcome"`, the
per-(animal, mask) traversed/failed grouping reused by the acortical plots. `Acortical_animal_learned_masks_df.csv` is CSV-*only*: it is read
by people (it is how the example animals in `defense_gen_four_masks.py` were chosen), so it
has no `save_modular_data` twin. These `.csv` files are not loaded by
`load_all_figure_data` (which keys off the `save_modular_data` names); they are
convenience exports.

### Common array shapes

| Key pattern | Shape | dtype | Notes |
|-------------|-------|-------|-------|
| `"* traverse duration"` | `(n_animals, n_traverses)` | `float64` | seconds; NaN-padded for shorter sessions |
| `"* turn error rate"` | `(n_animals, n_traverses)` | `float64` | fraction [0, 1], approach-conditioned; NaN if no scored crossings in bout |
| `"* traverse speed"` | `(n_animals, n_traverses)` | `float64` | tiles/s |
| `"* sortie counts"` | `(n_animals, n_rewards)` | `float64` | count of sorties between rewards |
| `"* sortie count by direction"` | `(n_animals, 2)` | `float64` | mean sorties per journey, split by starting port — columns `[H-H home-start, O-O out-start]` (from `utils.sorties_per_journey_by_direction`) |
| `"* reward intervals"` | `(n_animals, n_rewards)` | `float64` | seconds (from `get_slice_stats`, not the per-session `reward_interval_seconds`) |
| `"* first journey timing"` | `(n_animals, 2)` | `float64` | in-maze seconds, columns `[start→first bottleneck, last bottleneck exit→first reward]` (Mask D) |
| `"* tiles per corridor"` | `(n_animals,)` | `float64` | scalar per animal |
| `"* average traverse similarity"` | `(n_animals, 3)` | `float64` | modified Jaccard, [0, 1]; columns `[J_OO, J_HH, J_OH']` |
| `"* traverse similarity walker null"` | `(3,)` | `float64` | chance modified Jaccard `[J_OO, J_HH, J_OH']` of the memoryless walker (`random_walk.simulate_traverse_similarity`, seeded) |

### Fitted curve tuple (`.pkl`)

`fit_results = (bs, ds, summary_df, bootstrap_curves)` where:
- `bs`: `np.ndarray` of bout indices (x-values)
- `ds`: `np.ndarray` of observed metric values (y-values)
- `summary_df`: `pd.DataFrame` with columns `["Parameter", "Estimate", "CI_lower", "CI_upper"]`
  (parameter names: `D_infty`, `D_0`, `delta` for duration; `E_infty`, `E_0`, `epsilon` for turn error)
- `bootstrap_curves`: `(x_grid, ci_lower, central_curve, ci_upper)` — each a `np.ndarray` of shape `(100,)`

### Bootstrap parameter draws, ratios, and Mask-D transitions

- **`"Wildtype two day {metric} bootstrap params"`** (`.pkl`): the raw per-iteration
  bootstrap parameter draws, one column per parameter — input to cross-group ratio CIs
  (`utils.bootstrap_ratio_ci` / `bootstrap_summary_ratio_ci`). It is a
  `{(session, mask): DataFrame}` dict whose rows are **aligned across groups by a shared
  animal resample** (within-subject), written by `gen_wildtype_two_day_data.py`.
  `gen_curve_fits.py` keeps the draws for every *other* fit in memory only: their sole
  consumers are the ratio tables it builds in the same run.
- **`"Wildtype two day param ratios"`**
  (`.parquet`): tidy Day2/Day1 **curve-derived** ratio CIs (the `param ratios` key is kept
  for cache compatibility), one table covering both metrics, columns
  `[Metric, Parameter, Session, Mask, Ratio, CI_lower, CI_upper, sat_frac_num, sat_frac_den, mask_frac]`;
  the across-combinations summary row uses `Session = Mask = "all"`. The three diagnostic
  columns are per-row saturation/masking fractions:
  `sat_frac_num`/`sat_frac_den` = fraction of the numerator/denominator's *raw* fit-parameter
  draws sitting on a bound (for the asymptote row this is the `X_infty` saturation that
  motivates using `X_late`; for the rate row the delta/epsilon at-bound fraction); `mask_frac`
  = fraction of paired bootstrap iterations dropped as non-finite when forming that ratio.
  The independent-cohort tables (`"Acortical A genotype param ratios"`,
  `"Acortical generalization param ratios"`) carry the same diagnostic columns with
  `Comparison` in place of `Session`/`Mask`. Every one of these tables is cached in its
  combined, all-metrics form only; the per-metric tables `gen_curve_fits.py` concatenates
  are logged but not written.
- **`"Wildtype two day {metric} tidy"`** (`.parquet`): the tidy per-traverse frame
  (columns `Animal, Session, Mask, b, Value`) written by `gen_wildtype_two_day_data.py`,
  consumed by `gen_curve_fits.py` for the model-free late-window robustness check.
- **`"Wildtype two day {metric} ratio robustness"`** (`.parquet`, per metric — the one
  per-metric ratio table still cached, because `notebooks/curve_fit_diagnostics.ipynb`
  reads it directly): diagnostic table cross-checking
  the shipped estimator; columns `[Metric, Comparison, Xlate_ratio, modelfree_ratio,
  rate_masked, rate_masked_hi, rate_unmasked, rate_unmasked_hi]` — the curve-derived
  `X_late` ratio vs a fully model-free late-window ratio, and the rate ratio (median +
  97.5th pct) with vs without boundary NaN-masking. Does not feed any figure.
- **`"Wildtype D corridor transition matrices"`** (`.npy`): shape `(n_sessions, size, 18, 18)`,
  `arr[s, slice, end, start] = P(start → end)` in the outskirt-removed display corridor order
  (the same index space as the endotaxis schematic). **`"Wildtype D corridor adjacency"`** (`.npy`)
  is the matching `18×18` static corridor graph. Both consumed by `plot_d_full` / `plot_d_supp`
  via `utils.select_d_transition_dict` and `plot_utils.plot_corridor_transition_schematic`.
- **`"Mask D random walk corridor seq"`** (`.npy`, int, shape `(T,)`): a seeded memoryless
  (beta = 0.5) random walk on `"Wildtype D corridor adjacency"`, in the same display order
  (Home = 0, Out = 17): one outbound journey to the first Out arrival, then one homebound
  journey to the first return Home, sorties included (`endotaxis.random_walk_journeys`,
  seed `config.ENDOTAXIS_MASK_D_RANDOM_WALK_SEED` = 5165: 169 + 103 steps, matching the
  expected first-passage times 166.75 / 104.5). The walk a seed produces depends on the
  node labelling, so it must stay in display order. **`"Mask D random walk learned signal
  Out"`** (`.npy`, `(T, 18)`): log goal signal `log(min(s, 1) + 0.1)` after each step (Out
  goal). **`"Mask D random walk learned adjacency Out"`** (`.npy`, `(T, 18, 18)`): learned map
  after each step. All three feed fig:algo C-E (`plot_algorithm.py`). The mouse-trajectory
  counterparts `"Wildtype D example ..."` are kept for `defense_plots.py`.
- **`"Wildtype Mask D goal transition array"`** (`.npy`): shape `(n_animals, 20)`, the
  per-reward bottleneck goal-choice sequence (from `get_slice_stats(unit="bottleneck choice")`,
  NaN-padded to 20). **Distinct** from the corridor-transition matrices above — this is the
  scalar choice-preference series feeding the bottleneck-choice panel, not the full transition
  matrix (written by `gen_wildtype_d_data.py`).
- **Additional curve-fit ratio tables.** Beyond the two-day and independent-cohort tables above,
  `gen_curve_fits.py` writes several more ratio tables that share the same tidy ratio-table schema
  (`Ratio, CI_lower, CI_upper` + the `sat_frac_*`/`mask_frac` diagnostics): `"* mask param ratios"`,
  `"Wildtype day21 mask BC param ratios"`, `"Mask D genotype param ratios"` and
  `"Control generalization genotype param ratios"`.

### Error-propagation and model-free-RL arrays

Written by `gen_error_propagation.py`, consumed by `plot_algorithm.py` (fig:algo F-G).
These compare the per-position animal error against a model-free-RL null.

- **`"Wildtype A corridor error by position"`** (`.pkl`): `dict`
  `{"n_pos": int, "n_animals": {dir: int}, "H-O": arr, "O-H": arr}` where each `arr` is
  `(n_pos, n_traverses)` corridor-error rate indexed by distance-to-reward and traverse,
  per travel direction.
- **`"Wildtype A hole error by position"`** (`.pkl`): `dict` `{"H-O": [...], "O-H": [...]}`,
  one per-hole `(n_animals, n_traverses)` first-decision turn-error array per hole (list
  ordered close→far), per direction.
- **`"Mask A RL corridor staircase"`** (`.npy`): `(n_pos − 1, n_traverses)` — the closed-form
  model-free-RL backward-propagation prediction for corridor error (from
  `rl_model.analytic_rl_staircase`, `dead_end_last=True` pins the start corridor to 0).
- **`"Mask A RL turn staircase"`** (`.npy`): `(n_holes, n_traverses)` — the same closed-form
  prediction for per-hole turn error (no forced dead-end position).
- **Validation-only** (not figure inputs, and **excluded from `batch_generate_figure_data.py`**):
  `"Mask A model-free RL error by position"` / `"Mask A model-free RL turn error by position"`
  (`.pkl` dicts), the stochastic-simulation cross-checks of the closed-form staircase, written by
  `gen_rl_simulation.py` / `gen_rl_turn_simulation.py`.

### Model-comparison and Mask-A first-journey diagnostics

- **`"Mask D model comparison"`** (`.pkl`): `dict` with keys `"H-O"`, `"O-H"`, `"meta"`.
  Each direction dict holds `q_err` and `q_bn`, both `(n_seeds, L) = (20, 25)` `float64`:
  `q_err` is the self-play Q-learning **corridor-error rate** per traverse (mean over
  `N_WALKS=300` readout rollouts, `error_type="rate"`), `q_bn` is the **per-journey bottleneck
  choice ratio** ∈ [0, 1] per rewarded journey — the mouse estimator (fraction of a journey's
  gateway exits that enter the bottleneck, `rl_model.journey_choice_ratio`), averaged over the
  same 300 rollouts that score `q_err`. Its traverse-1 value is the walker null (~0.30/0.32,
  asserted at generation), not the single-decision `1/deg = 0.2`. `meta` carries the run scalars
  `L=25`, `BN_SIZE=10`, `n_seeds=20`, `gamma=0.9`, `alpha=0.5`, `gateway={"H-O":19,"O-H":12}`,
  `bottleneck=1`, `e_half` (`{dir: float}`, the β=0.5 memoryless-null per-step error rate
  `E/(2E+L)` used as the traverse-1 anchor for the parameter-free Endotaxis step computed inline
  in the plot) and `bn_half` (`{dir: float}`, `random_walk.mask_d_bottleneck_null`: 0.2998 /
  0.3233). Written by `gen_maskd_model_comparison.py`, consumed by `plot_algorithm.py`
  (fig:algo, Panels A–B) and `defense_plots.py`.
- **`"{Wildtype|Acortical|Control} A first journey forward bias"`** (`.npy`): `(3, 18)` `float64` —
  row 0 = normalized position along the merged pre-reward first journey, on a **closed** grid
  `np.linspace(0, 1, 18)` (so the extreme points are exactly the journey's start and end),
  row 1 = cohort-mean forward-bias / directional-persistence β̂ ∈ [0, 1] (0.5 = memoryless
  walker), row 2 = SE across animals. **Not smoothed:** each point is a single β̂ fit over the
  decisions within ±10% of it, so the 20%-wide window is the only smoothing and the curve's
  bandwidth is exactly that. Only **fully-supported** positions are reported (`mode="valid"`,
  the `utils.moving_average` convention also used for the smoothed lines of `fig:ac_mem_gen` A):
  a window must fit entirely inside the journey, so the two grid points at each end are NaN and
  **14 of the 18 points carry data, x ≈ 0.118–0.882**. Pass `mode="same"` to the estimator to
  additionally evaluate the truncated end windows and span a full 0→1, at the cost of end points
  resting on ~half the decisions. Adjacent points share ~70% of their decisions and are therefore
  **correlated** — readable as a continuous estimate, but not as independent samples. Also NaN
  where < 2 animals contribute to a point; an animal contributes only where its window holds ≥ 2
  scorable decisions, and animals whose collapsed first journey is shorter than 6 corridors are
  excluded outright. All three are
  produced by the one estimator, `utils.first_journey_forward_bias_curve` (cohort layer in
  `analysis.py`, the per-decision β̂ in `random_walk.reversal_decisions` +
  `random_walk.forward_bias_mle`).
  Cohorts differ by group and are *not* a common selection rule: Wildtype is Day-1 Mask-A BL6J
  intersected with the two-day animals (n=25, `gen_wildtype_two_day_data.py`); Acortical (n=4)
  is the strict-first Mask-A clean learners (`gen_acortical_learning.py`); Control is the
  **pooled** group (n=27 = 2 strict-first Sibling + the 25 Wildtype, `gen_acortical_learning.py`).
  Consumed by `plot_oa_supp.py` (Panel I, Wildtype only), `plot_ac_oa_supp.py` (Panel I,
  Acortical vs Control against the 0.5 null) and `plot_bc_gen_supp.py` (Panel F, Acortical as
  the "First A" curve).
- **`"Acortical {Mask A repeat|Mask B|Mask C} first journey forward bias"`** (`.npy`): `(3, 18)`
  `float64`, same layout, estimator, defaults and NaN policy as the entry above. Cohorts are the
  `gen_ac_generalization.py` prior-experience cohorts (repeat A = 2nd Mask-A session, B/C = first
  session); sessions without a traverse drop out, so n = with-traverse count (7 / 5 / 7 of
  10 / 5 / 9 attempted). Written by `gen_ac_generalization.py`, consumed by
  `plot_bc_gen_supp.py` (Panel F, overlaid with the First A curve).
- **`"Wildtype two day first journey forward bias"`** (`.parquet`): tidy frame, one row per
  (session, mask, grid point) — 13 cells × 18 points = **234 rows**. Columns: `Session`
  (`int`; 1 = Day 1, 2–5 = Day2-1…Day2-4, the same numbering as
  `analysis.get_two_day_data_df` and the `"Wildtype two day {data_type} fit results"` keys),
  `Mask` (`str`; Day 1 is Mask A only, each Day-2 session carries A/B/C), `n_animals` (`int`;
  the cell's cohort size, 6–11 on Day 2 and 25 on Day 1), `x` (grid position, `linspace(0, 1, 18)`),
  `beta` (cohort-mean β̂) and `se` (SE across animals). Estimator, window, edge handling and NaN
  policy are **identical** to `"{Wildtype|Acortical|Control} A first journey forward bias"` above
  — the same `utils.first_journey_forward_bias_curve` at its defaults — so the same caveats apply
  (14 of 18 points populated per cell, x ≈ 0.118–0.882; adjacent points ~70% correlated). By
  construction the `Session == 1, Mask == "A"` rows **reproduce that `.npy` key exactly**, same
  cohort and same defaults, which is the cross-check on this table.
  Consumed by `plot_day2_supp.py` (row H, one panel per Day-2 session) and `defense_plots.py`.
  All manuscript forward-bias panels render through `plot_stats.plot_forward_bias_curve` +
  `plot_stats.format_forward_bias_axes`.
  Written by `gen_wildtype_two_day_data.py`, consumed by `scripts/extras/defense_plots.py`
  (slide `43_per_session_forward_bias`); not used by any manuscript figure.
- **`"Overnight traverse example …"`** (`.parquet`, `tile steps` + `bout meta`): the Day-1-first /
  Day-1-late (10th / 21st) / Day-2.1-first traverses of each example animal, as flat tables
  (see *Example-session tables*). The former nested `[outbound, homebound][set][animal]`
  structure survives as the `direction` / `set_idx` / `animal_idx` columns on `bout meta`;
  `label` holds the traverse index. Written by `gen_wildtype_two_day_data.py`,
  consumed by `plot_day2.py` (fig:day2 example strips), which draws `animal_idx == 0` only.

### Single-north housing keys

The `"Single north …"` family (written by `gen_wildtype_d_data.py` for the single-north
housing condition, sessions Day-1 D and Day-2 D/A/C) follows the per-metric patterns above:
`"Single north Day 2 A traverse turn error rate"` (`(n, 40)`) and
`"Single north pooled sortie count by direction"` (`(n_sessions, 2)`, columns `[H-H, O-O]`,
pooled across all single-north sessions — pseudoreplicated, so treated as a paired
within-session comparison).

### Invariants

- NaN in metric arrays indicates that an animal did not reach that traverse count.
  Arrays are always right-padded with NaN (not left-padded), so `array[:, 0]` is always
  the first traverse across all animals.
- `reward intervals` in figure_data (from `Session.get_slice_stats`) are in **seconds**
  and represent inter-traverse intervals measured by in-maze bout timing — distinct from
  `Session.reward_interval_seconds` (see §10).
- Bootstrap confidence intervals use the **median** of bootstrap parameter estimates, not the
  original-data fit, as the central curve. The original-data fit is not stored separately.

### Failure modes

- `save_modular_data` with `overwrite=False` silently skips writing without checking if the
  file contents are current. Stale `.npy`/`.pkl` files are indistinguishable from fresh ones.
- `load_all_figure_data` loads every file in the directory. An incorrectly named or corrupted
  file silently produces a wrong dict key or raises an exception for all subsequent figures.
- `.pkl` files hold plain containers (lists, dicts, fitted-curve tuples) plus the allowlisted
  `masks.pkl`. Only `masks.pkl` would fail to unpickle after a class move; everything else is
  format-stable. `tests/test_figure_cache_objects.py::TestNoLiveObjectsOnDisk` enforces this.
- Keys are filename *stems*, so the same key written in two formats (a stale `.pkl` left beside
  its `.npy`/`.parquet` replacement) would resolve by directory order. `load_all_figure_data`
  now raises on duplicate stems rather than silently serving the stale one.

---

## 13. Random-walk completion metrics (`random_walk.py`)

**Produced by**: `manhattan_maze/random_walk.py` — `completion_time`,
`expected_corridor_errors`, `effective_forward_bias`, `walker_metrics`.
**Consumed by**: manuscript methods `sec:walker`. **Not persisted** to `data/figure_data/`
(on-demand scalars, no file schema). Documented here because they are manuscript-facing
numbers pinned by `tests/test_random_walk.py` — **do not change numerical behaviour without
updating this document and that test.** Full methods write-up: §13 below, plus
`docs/notation_guide.md` §1 (*First-order Markov walker*) and `main.tex` `sec:walker`.

### Model and units

- **Forward bias `beta`** — dimensionless, `(0, 1]`. `beta = 1/2` = memoryless (uniform) walk;
  `beta = 1` = never reverses. Passed to `graph.first_order_average_steps` /
  `first_order_transition_matrix` as `probability`.
- **`completion_time`** (`walker_metrics["completion_time"]`) — expected number of graph
  transitions from start to goal. Units: corridor transitions (`unit="corridor"`) or tile
  transitions (`unit="tile"`). Ports/graph read from the `Mask` object.
- **`expected_corridor_errors`** (`walker_metrics["expected_errors"]`) — expected
  distance-increasing steps per traverse (corridor errors on the corridor graph; tile errors
  on the tile graph). Distance-to-goal from `mask.corridors_shortest_distance[goal, :]`.
- **`effective_forward_bias`** — solves `E(beta_hat) = observed corridor error` on the monotone
  `E(beta)` (default search `[0.5, 1.0]`). Units: dimensionless bias.
- **Bipartite identity**: on the corridor graph, `E(beta) = (tau(beta) - L)/2` with `L` the
  shortest-path length in holes (every edge changes goal distance by exactly one).

### Reference values (Home → Out, corridor graph)

| Graph | `tau(1/2)` | `tau(1)` | `E(1/2)` | `E(1)` |
|---|---|---|---|---|
| P₁₀ (Masks A–C) | 81 | 9 | 36 | 0 |
| Mask D | 166.75 | 92.587 | 80.875 | 43.793 |

---

## Quick Reference: Critical Scientific Constants

| Constant | Value | Location | Effect if changed |
|----------|-------|----------|-------------------|
| `FPS` | 30 | `DataLoader.__init__` | All durations, reward intervals |
| `home_coordinates` | `(0, 5, 0)` | `DataLoader.__init__` | Bout type classification |
| `out_coordinates` | `(5, 9, 1)` | `DataLoader.__init__` | Bout type classification |
| `sleep_threshold` | 5 s | `Bout.get_duration_s` | All duration values |
| `min_frames_per_cell` | 1 | `DataLoader.__init__` | Cell sequence condensation |
| `mask_size` | 11 (`MAZE_SIZE`) | `DataLoader.__init__` → `Mask` | All tile/corridor indices |
| Guaranteed transitions (adjusted Jaccard) | 3 (Mask D only; 0 otherwise) | `mask.py` → `N_GUARANTEED_TRANSITIONS_FOR_ADJUSTED_JACCARD`, read via `mask.n_guaranteed_transitions_for_adjusted_jaccard`; consumed by `similarity.transition_vec_similarity` | Similarity matrices |
| Bootstrap iterations | 1000 | `gen_*.py` call sites | CI width reproducibility |
| Bootstrap random seed | explicit `--seed` CLI argument on each `gen_*.py` (default 0; `gen_wildtype_two_day_data.py` defaults `--seed 2` and adds a separate `--bootstrap-seed 0`) | `gen_*.py` argparse | Reproducibility |
| Forward-bias convention (random walk) | β=1/2 memoryless, β=1 never-reverse | `random_walk.py` | Completion-time / corridor-error baselines (see §13) |
