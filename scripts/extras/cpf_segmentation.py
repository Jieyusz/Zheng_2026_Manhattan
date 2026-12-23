import os
import sys

import numpy as np
import pandas as pd

# DLC CSV column triplets (x, y, likelihood) after the 3 header rows, and the same
# keypoints by bodypart name in the .h5 export.
KEYPOINT_COLUMNS = {"head": [10, 11, 12], "body": [22, 23, 24]}
KEYPOINT_BODYPARTS = {"head": "headcenter", "body": "bodycenter"}
OLD_ROI_KEY_FILTER = ("M", "H")  # Generate_cell_data.py kept keys containing either letter
GENERATORS = ("generate_cpf", "segment_cpf")


# --- I/O ----------------------------------------------------------------------
def load_tracking(path, keypoint="head"):
    """Load one keypoint's ``(x, y, likelihood)`` from a DLC export as an (n, 3) float array.

    ``.h5`` (needs PyTables): the ``(scorer, bodyparts, coords)`` table, bodypart
    ``KEYPOINT_BODYPARTS[keypoint]``. ``.csv``: columns ``KEYPOINT_COLUMNS[keypoint]``
    after the 3 header rows, parsed with ``float_precision="round_trip"`` exactly like
    ``np.genfromtxt`` (which the original drivers used), so wall-boundary ties resolve
    identically.
    """
    if str(path).endswith(".h5"):
        df = pd.read_hdf(path)
        part = df.xs(KEYPOINT_BODYPARTS[keypoint], axis=1, level="bodyparts")
        return part.droplevel("scorer", axis=1)[["x", "y", "likelihood"]].to_numpy(float)
    return pd.read_csv(path, skiprows=3, header=None, usecols=KEYPOINT_COLUMNS[keypoint],
                       float_precision="round_trip").to_numpy(float)


def load_wall_positions(path):
    """Load a ``(2, n_walls)`` wall grid (row 0 = vertical-wall x, row 1 = horizontal-wall y)."""
    return np.load(path, allow_pickle=True)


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


# --- per-session parameters, looked up by nickname ---------------------------------
DEFAULT_THRESHOLD = 0.4
DEFAULT_KEYPOINT = "head"


def roi_paths(nn, roi_dir):
    """``(wall_pos, roi_dict or None, exclude or None)`` file paths for ``nn`` in ``roi_dir``."""
    walls = f"{roi_dir}/{nn}_wall_pos.npy"
    optional = [f"{roi_dir}/{nn}_ROI_dict.pickle", f"{roi_dir}/{nn}_exclude.npy"]
    return (walls, *(p if os.path.exists(p) else None for p in optional))


def exclusion_mask(xyz, rects):
    """Frames whose point lies inside any ``(x0, y0, x1, y1)`` rectangle (edges included).

    Used for sessions where DLC parks a confident false detection at a fixed spot
    while the mouse is out of view; those frames are labelled ``"low_likelihood"``.
    """
    x, y = np.asarray(xyz, float)[:, 0], np.asarray(xyz, float)[:, 1]
    hit = np.zeros(len(x), bool)
    for x0, y0, x1, y1 in np.atleast_2d(rects):
        hit |= (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
    return hit


def session_params(nn, roi_dir, keypoint=DEFAULT_KEYPOINT, likelihood_threshold=DEFAULT_THRESHOLD):
    """Segmentation parameters for one session, from its nickname alone.

    Parameters
    ----------
    nn : str
        Experiment nickname.
    roi_dir : str or Path
        Folder holding ``<nn>_wall_pos.npy``, plus optionally ``<nn>_ROI_dict.pickle``
        (``generate_cpf`` sessions, i.e. uncropped videos with home-cage rectangles) and
        ``<nn>_exclude.npy`` (``(k, 4)`` rectangles ``x0, y0, x1, y1`` of parked false
        detections, see :func:`exclusion_mask`).
    keypoint, likelihood_threshold : optional
        The repository convention (head, 0.4) unless overridden.

    Returns
    -------
    dict
        ``generator``, ``wall_positions``, ``roi_dict``, ``exclude``, ``keypoint``,
        ``likelihood_threshold``.
    """
    walls, roi_dict, exclude = roi_paths(nn, roi_dir)
    if not os.path.exists(walls):
        raise FileNotFoundError(f"no wall grid for {nn}: {walls}")
    return {"generator": "generate_cpf" if roi_dict else "segment_cpf",
            "wall_positions": walls, "roi_dict": roi_dict, "exclude": exclude,
            "keypoint": keypoint, "likelihood_threshold": float(likelihood_threshold)}


def segment_session(xyz, params):
    """Label an already-loaded ``xyz`` array with one session's :func:`session_params`."""
    walls = load_wall_positions(params["wall_positions"])
    thr = params["likelihood_threshold"]
    if params["generator"] == "generate_cpf":
        cells = generate_cpf(xyz, pd.read_pickle(params["roi_dict"]), walls, thr)
    elif params["generator"] == "segment_cpf":
        cells = segment_cpf(xyz, walls, thr)
    else:
        raise ValueError(f"unknown generator {params['generator']!r}; expected one of {GENERATORS}")
    if params.get("exclude") is not None:
        cells[exclusion_mask(xyz, np.load(params["exclude"]))] = "low_likelihood"
    return cells


def generate_cpf_for_session(tracking_file, params):
    """Build one session's cpf_df from its tracking ``.h5``/``.csv`` and its :func:`session_params`."""
    xyz = load_tracking(tracking_file, params["keypoint"])
    return to_cpf_df(segment_session(xyz, params))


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
          "Rebuilding a cpf needs DeepLabCut tracking (.h5/.csv), which is NOT shipped with this\n"
          "repository. Use the local driver extras/generate_cpf.py, which owns those paths.",
          file=sys.stderr)
    sys.exit(1)
