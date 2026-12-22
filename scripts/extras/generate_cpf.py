"""Regenerate published cell-per-frame (cpf) files from DLC tracking + ``data/rois/``.

LOCAL DRIVER, PREPROCESSING ONLY. DeepLabCut tracking CSVs are not shipped with
this repository, so this runs only where they exist (``TRACKING_DIR`` below).
Everything else comes from the repo: each nickname's ROI file(s), keypoint,
likelihood threshold and wall clipping are read from ``data/rois/roi_manifest.csv``
(built by ``build_roi_folder.py``), and segmentation is done by
``cpf_segmentation.py``.

For each requested nickname it writes ``<OUT_DIR>/<published cpf filename>`` and
compares the result with the published pickle in ``data/trajectories/raw/``. It never
writes into ``data/trajectories/raw/``. Manifest rows whose ``verification`` is not
``reproduced`` (no tracking was available when the manifest was built) use the
animal's own ROI, so their output can differ from the published file; the
comparison column shows by how much.

Run (from scripts/, m_maze env):
    python extras/generate_cpf.py                 # every nickname with a tracking CSV
    python extras/generate_cpf.py 735_a1 T3_a1    # selected nicknames
"""
import re
import sys
from pathlib import Path

import pandas as pd

import cpf_segmentation as cs  # same folder (sys.path[0] when run as a script)

# --- local paths (machine-specific) --------------------------------------------
TRACKING_DIR = Path("/home/jieyu/Documents/manhattan_g1/preprocessing/data_in/tracking_csv")
OUT_DIR = Path("/home/jieyu/Documents/Manhattan_Maze_cpf_regenerated")

DATA = Path(__file__).resolve().parents[2] / "data"
ROI_DIR = DATA / "rois"
RAW_DIR = DATA / "trajectories/raw"


def find_tracking_csv(row):
    """The manifest's recorded CSV if present, else the newest-mtime CSV naming the nickname."""
    if isinstance(row["tracking_csv"], str) and (TRACKING_DIR / row["tracking_csv"]).exists():
        return TRACKING_DIR / row["tracking_csv"]
    pat = re.compile(rf"(^|_){re.escape(row['Nickname'])}_")
    hits = [p for p in TRACKING_DIR.glob(f"*{row['Nickname']}*.csv") if pat.search(p.name)]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def main(nicknames=None):
    manifest = pd.read_csv(ROI_DIR / "roi_manifest.csv")
    if nicknames:
        unknown = set(nicknames) - set(manifest.Nickname)
        if unknown:
            sys.exit(f"not in roi_manifest.csv: {sorted(unknown)}")
        manifest = manifest[manifest.Nickname.isin(nicknames)]
    OUT_DIR.mkdir(exist_ok=True)
    report = []
    for _, row in manifest.iterrows():
        csv = find_tracking_csv(row)
        if csv is None:
            report.append({"Nickname": row.Nickname, "status": "no_tracking_csv"})
            continue
        cpf = cs.generate_cpf_from_manifest(csv, row, ROI_DIR)
        cpf.to_pickle(OUT_DIR / row.cpf_file)
        cmp = cs.compare_cpf(cpf.cell, pd.read_pickle(RAW_DIR / row.cpf_file).cell)
        report.append({"Nickname": row.Nickname, "status": "written", "verification": row.verification,
                       "match_published": cmp["match"], "grid_mismatch": cmp["grid_mismatch"]})
        print(f"{row.Nickname:8s} match={cmp['match']:.6f} grid_mismatch={cmp['grid_mismatch']:.6f} "
              f"({row.verification})", flush=True)
    report = pd.DataFrame(report)
    report.to_csv(OUT_DIR / "generate_cpf_report.csv", index=False)
    print(f"\n{(report.status == 'written').sum()} written, {(report.status != 'written').sum()} "
          f"without tracking -> {OUT_DIR}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
