"""Cell-per-frame (cpf) segmentation library: DeepLabCut tracking -> maze cell labels.

PREPROCESSING ONLY. Not part of the figure pipeline. A cpf_df is the first
discrete form of a session: one row per video frame, ``cell`` being either a
maze tile ``"col-row"``, a named region (``"H"``, ``"HtM"``, ``"M"``), or
``"low_likelihood"`` / ``"outside_ROIs"``. The published raw trajectories in
``data/trajectories/raw/*cpf_df.pickle`` were produced by two generations of the
``manhattan_g1`` preprocessing drivers. This module holds exact, vectorized
re-implementations of both, so any published cpf can be rebuilt from its
tracking CSV and the ROI files stored in ``data/rois/``:

* ``"generate_cpf"`` (filenames ``YYMMDD_<nn>_cpf_df.pickle``): the original
  ``preprocessing/Generate_cell_data.py`` + ``utils.generate_cpf``. Uses a
  hand-drawn rectangle dictionary (``*_ROI_dict.pickle``; only keys containing
  ``"M"`` or ``"H"`` are kept) and a wall grid (``*_maze_wall_pos.npy``).
* ``"segment_cpf"`` (filenames ``YYMMDD_<nn>_cropped_cpf_df.pickle``):
  ``preprocessing/New_segment_cells.py`` + ``utils.segment_cpf``, for cropped
  videos. Uses only a wall grid (``<room>_<nn>_wall_pos.npy``).

Both replicas are checked frame-for-frame against the original loop
implementations (``build_roi_folder.py`` re-verifies every manifest row it can).
Two quirks are deliberately reproduced:

* A NaN likelihood is never ``< threshold``, so the frame is labelled from its
  x, y. An all-NaN (DLC drop-out) row then fails every bounds test and becomes
  ``"outside_ROIs"``, not ``"low_likelihood"``.
* When a point falls inside several rectangles, the nearest-centre key is
  returned by name, so even ``"M"`` stays ``"M"`` rather than becoming a tile.

Which ROI, keypoint and likelihood threshold produced each published cpf is
recorded per nickname in ``data/rois/roi_manifest.csv`` (written by
``build_roi_folder.py``). :func:`generate_cpf_from_manifest` applies a row.

This module contains no filesystem paths. Tracking CSVs are not distributed, so
running it needs a local driver (``generate_cpf.py``). Running this file
directly only prints a warning.
"""

import sys

import numpy as np
import pandas as pd

# DLC CSV column triplets (x, y, likelihood) after the 3 header rows.
KEYPOINT_COLUMNS = {"head": [10, 11, 12], "body": [22, 23, 24]}
OLD_ROI_KEY_FILTER = ("M", "H")  # Generate_cell_data.py kept keys containing either letter
GENERATORS = ("generate_cpf", "segment_cpf")


# --- I/O ----------------------------------------------------------------------
def load_tracking(csv_path, keypoint="head"):
    """Load one keypoint's ``(x, y, likelihood)`` columns from a DLC CSV as an (n, 3) float array.

    ``float_precision="round_trip"`` parses exactly like ``np.genfromtxt``
    (which the original drivers used), so wall-boundary ties resolve identically.
    """
    return pd.read_csv(csv_path, skiprows=3, header=None, usecols=KEYPOINT_COLUMNS[keypoint],
                       float_precision="round_trip").to_numpy(float)


def load_wall_positions(path, clip_negative=False):
    """Load a ``(2, n_walls)`` wall grid (row 0 = vertical-wall x, row 1 = horizontal-wall y)."""
    walls = np.load(path, allow_pickle=True)
    return np.clip(walls, 0, None) if clip_negative else walls


def to_cpf_df(cells):
    """Wrap a label array in the published cpf_df layout: columns ``cell`` (object) and ``frame``."""
    # explicit object Series: pandas >= 3 would otherwise infer StringDtype, unlike the published pickles
    df = pd.DataFrame({"cell": pd.Series(np.asarray(cells, dtype=object), dtype=object)})
    df["frame"] = np.arange(len(df), dtype=np.int64)
    return df


# --- segmentation ---------------------------------------------------------------
def _grid_labels(x, y, walls):
    """``"col-row"`` tile label for points strictly inside the wall grid (row 0 at the bottom)."""
    n = walls.shape[1]
    col = np.argmax(walls[0][None, :] > x[:, None], axis=1) - 1
    row = n - 1 - np.argmax(walls[1][None, :] > y[:, None], axis=1)
    return np.char.add(np.char.add(col.astype(str), "-"), row.astype(str))


def segment_cpf(xyz, walls, likelihood_threshold):
    """Vectorized ``manhattan_g1.utils.segment_cpf``: wall grid only. Returns a label array."""
    x, y, z = np.asarray(xyz, float).T
    cells = np.full(len(x), "outside_ROIs", dtype="<U32")
    low = z < likelihood_threshold
    (x0, y0), (x1, y1) = walls[:, 0], walls[:, -1]
    inside = ~low & (x0 < x) & (x < x1) & (y0 < y) & (y < y1)
    cells[low] = "low_likelihood"
    if inside.any():
        cells[inside] = _grid_labels(x[inside], y[inside], walls)
    return cells


def generate_cpf(xyz, roi_dict, walls, likelihood_threshold):
    """Vectorized ``Generate_cell_data.py`` + ``utils.generate_cpf``. Returns a label array."""
    roi = {k: v for k, v in roi_dict.items() if any(c in k for c in OLD_ROI_KEY_FILTER)}
    keys = np.array(list(roi))
    rects = np.array(list(roi.values()), float)  # (k, 4): a, b, w, h
    x, y, z = np.asarray(xyz, float).T
    cells = np.full(len(x), "outside_ROIs", dtype="<U32")
    low = z < likelihood_threshold
    a, b, w, h = rects.T
    hit = (a < x[:, None]) & (x[:, None] < a + w) & (b < y[:, None]) & (y[:, None] < b + h)
    hit &= ~low[:, None]
    n_hit = hit.sum(1)
    cells[low] = "low_likelihood"
    single = n_hit == 1
    cells[single] = keys[np.argmax(hit[single], 1)]
    multi = n_hit > 1
    if multi.any():  # decide_bw_cells: nearest rectangle centre, first key on ties
        # sqrt-of-sum like scipy.spatial.distance.euclidean (np.hypot can differ by an ulp on ties)
        d = np.sqrt((x[multi, None] - (a + w / 2)) ** 2 + (y[multi, None] - (b + h / 2)) ** 2)
        d[~hit[multi]] = np.inf
        cells[multi] = keys[np.argmin(d, 1)]
    maze = single & (cells == "M")
    if maze.any():
        cells[maze] = _grid_labels(x[maze], y[maze], walls)
    return cells


# --- manifest-driven entry point --------------------------------------------------
def segment_from_row(xyz, row, roi_dir):
    """Label an already-loaded ``xyz`` array with the ROI/threshold of one manifest row."""
    walls = load_wall_positions(f"{roi_dir}/{row['wall_positions']}", bool(row["clip_negative_walls"]))
    thr = float(row["likelihood_threshold"])
    if row["generator"] == "generate_cpf":
        return generate_cpf(xyz, pd.read_pickle(f"{roi_dir}/{row['roi_dict']}"), walls, thr)
    if row["generator"] == "segment_cpf":
        return segment_cpf(xyz, walls, thr)
    raise ValueError(f"unknown generator {row['generator']!r}; expected one of {GENERATORS}")


def generate_cpf_from_manifest(tracking_csv, row, roi_dir):
    """Rebuild one session's cpf_df from its tracking CSV and its ``roi_manifest.csv`` row."""
    xyz = load_tracking(tracking_csv, row["keypoint"])
    return to_cpf_df(segment_from_row(xyz, row, roi_dir))


def compare_cpf(cells, reference):
    """Agreement between two label arrays.

    ``match`` is the fraction of identical frames. ``grid_mismatch`` counts only
    frames tracked in both (neither ``low_likelihood``), so it isolates the
    ROI/grid from tracking or threshold differences.
    """
    cells, reference = np.asarray(cells, str), np.asarray(reference, str)
    if len(cells) != len(reference):
        return {"match": np.nan, "grid_mismatch": np.nan, "n_frames": (len(cells), len(reference))}
    tracked = (cells != "low_likelihood") & (reference != "low_likelihood")
    return {"match": float((cells == reference).mean()),
            "grid_mismatch": float((cells[tracked] != reference[tracked]).mean()) if tracked.any() else 0.0,
            "n_frames": len(cells)}


if __name__ == "__main__":
    print("cpf_segmentation.py is a library and cannot be run standalone.\n"
          "Rebuilding a cpf needs DeepLabCut tracking CSVs, which are NOT shipped with this\n"
          "repository. Use the local driver extras/generate_cpf.py, which owns those paths.",
          file=sys.stderr)
    sys.exit(1)
