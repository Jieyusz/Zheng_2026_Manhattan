import argparse
import datetime
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import cpf_segmentation as cs  # same folder (sys.path[0] when run as a script)

DATA = Path(__file__).resolve().parents[2] / "data"
ROI_DIR = DATA / "rois"
RAW_DIR = DATA / "trajectories/raw"
TRACKING_DIR = DATA / "trajectories/dlc_tracking"
OUT_DIR = RAW_DIR
REPORT = DATA / "trajectories/generate_cpf_report.csv"
METADATA = DATA / "manhattan_metadata_published.csv"

TRACKING_SUFFIXES = (".h5", ".csv")


def find_tracking_file(nn, tracking_dir):
    """The one tracking export for ``nn`` (``.h5`` preferred over a ``.csv`` of the same export)."""
    hits = [p for p in Path(tracking_dir).glob(f"{nn}_*") if p.suffix in TRACKING_SUFFIXES]
    by_stem = {}
    for p in sorted(hits, key=lambda p: TRACKING_SUFFIXES.index(p.suffix)):
        by_stem.setdefault(p.stem, p)
    if len(by_stem) > 1:
        raise ValueError(f"{nn}: {len(by_stem)} tracking exports, keep one: " + ", ".join(sorted(by_stem)))
    return next(iter(by_stem.values()), None)


def find_current_cpf(nn, raw_dir=None):
    """The cpf ``DataLoader`` currently reads for ``nn`` (newest date), or None."""
    hits = sorted(Path(raw_dir or RAW_DIR).glob(f"*_{nn}_*cpf_df.pickle"))
    return hits[-1] if hits else None


def _fractions(cells, prefix):
    cells = np.asarray(cells, str)
    return {f"{prefix}low_likelihood": float((cells == "low_likelihood").mean()),
            f"{prefix}outside_ROIs": float((cells == "outside_ROIs").mean())}


def process(nn, tracking_dir, out_dir, date, force=False):
    """Build, write and compare one session. Returns a report row.

    ``status`` is one of ``skipped`` (a cpf for ``nn`` is already in ``out_dir`` and
    ``force`` is off), ``missing`` (no tracking export for ``nn``) or ``generated``.
    """
    existing = find_current_cpf(nn, out_dir)
    if existing is not None and not force:
        return {"Nickname": nn, "status": "skipped", "cpf_file": existing.name}
    tracking = find_tracking_file(nn, tracking_dir)
    if tracking is None:
        return {"Nickname": nn, "status": "missing"}
    params = cs.session_params(nn, ROI_DIR)
    cpf = cs.generate_cpf_for_session(tracking, params)
    cropped = "_cropped" if params["generator"] == "segment_cpf" else ""
    out_name = f"{date}_{nn}{cropped}_cpf_df.pickle"
    current = find_current_cpf(nn)  # read before writing: the new file may replace it in raw/
    old = pd.read_pickle(current).cell if current is not None else None
    cpf.to_pickle(Path(out_dir) / out_name)
    row = {"Nickname": nn, "status": "generated", "cpf_file": out_name, "tracking_file": tracking.name,
           "generator": params["generator"], "keypoint": params["keypoint"],
           "likelihood_threshold": params["likelihood_threshold"],
           "n_frames": len(cpf),
           **_fractions(cpf.cell, "new_")}
    if current is not None:
        cmp = cs.compare_cpf(cpf.cell, old)
        row.update(current_cpf=current.name, n_frames_current=len(old), match=cmp["match"],
                   grid_mismatch=cmp["grid_mismatch"], **_fractions(old, "current_"))
    return row


TAGS = {"skipped": "SKIP", "generated": "NEW", "missing": "MISSING", "error": "ERROR"}


def _line(i, n, row, width):
    """One terminal line per session: ``[ i/n] TAG  nickname  detail``."""
    status = row["status"]
    if status == "skipped":
        detail = f"cpf exists: {row['cpf_file']}"
    elif status == "generated":
        vs = (f"identical to {row['current_cpf']}" if row.get("match") == 1 else
              f"match={row['match']:.6f} vs {row['current_cpf']}" if "match" in row else
              "first cpf for this session")
        detail = f"-> {row['cpf_file']} ({vs})"
    elif status == "missing":
        detail = "no tracking export (.h5/.csv) in the tracking folder"
    else:
        detail = row["error"]
    return f"[{i:>{len(str(n))}}/{n}] {TAGS[status]:<7s} {row['Nickname']:<{width}s}  {detail}"


def _summary(report, args):
    """Grouped end-of-run summary: counts, plus the nicknames that need attention."""
    counts = report.status.value_counts()
    print("\n" + "=" * 72)
    print(f"Summary ({len(report)} sessions)")
    for status, label in [("skipped", "already exist, skipped"), ("generated", "generated"),
                          ("missing", "missing tracking"), ("error", "failed")]:
        print(f"  {TAGS[status]:<7s} {counts.get(status, 0):>4d}  {label}")
    gen = report[report.status == "generated"]
    if len(gen):
        print(f"\nGenerated -> {args.out_dir}:")
        for _, r in gen.iterrows():
            print(f"  {r.Nickname}  {r.cpf_file}")
        if "match" in gen and gen.match.notna().any():
            print(f"  {(gen.match == 1).sum()} identical to the cpf they replace, "
                  f"{(gen.match < 1).sum()} changed, {gen.match.isna().sum()} new")
    for status, title in [("missing", f"Missing tracking (add the DLC export to {args.tracking_dir}):"),
                          ("error", "Errors:")]:
        rows = report[report.status == status]
        if len(rows):
            print(f"\n{title}")
            for _, r in rows.iterrows():
                print(f"  {r.Nickname}" + (f"  {r.error}" if status == "error" else ""))
    if counts.get("skipped", 0) and not args.force:
        print("\nSkipped sessions already have a cpf in the output folder; pass --force to rebuild them.")
    print(f"Report: {args.report}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nicknames", nargs="*", help="default: every published nickname")
    ap.add_argument("--tracking-dir", default=TRACKING_DIR, type=Path)
    ap.add_argument("--out-dir", default=OUT_DIR, type=Path, help="default: data/trajectories/raw")
    ap.add_argument("--report", default=REPORT, type=Path, help="per-session comparison table (csv)")
    ap.add_argument("-j", "--jobs", default=1, type=int, help="sessions processed in parallel")
    ap.add_argument("-f", "--force", action="store_true",
                    help="rebuild sessions that already have a cpf in --out-dir (default: skip them)")
    args = ap.parse_args(argv)

    nicknames = args.nicknames or list(pd.read_csv(METADATA).Nickname)
    if not args.tracking_dir.is_dir():
        sys.exit(f"tracking folder not found: {args.tracking_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    date = f"{datetime.date.today():%y%m%d}"
    print(f"Tracking : {args.tracking_dir}\nOutput   : {args.out_dir}\n"
          f"Sessions : {len(nicknames)}  (existing cpfs: {'rebuilt, --force' if args.force else 'skipped'})\n")

    report, n, width = [], len(nicknames), max(map(len, nicknames), default=0)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {nn: pool.submit(process, nn, args.tracking_dir, args.out_dir, date, args.force)
                   for nn in nicknames}
        for i, (nn, fut) in enumerate(futures.items(), 1):
            try:
                row = fut.result()
            except Exception as e:  # report and continue with the other sessions
                row = {"Nickname": nn, "status": "error", "error": f"{type(e).__name__}: {e}"}
            report.append(row)
            print(_line(i, n, row, width), flush=True)

    report = pd.DataFrame(report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)
    _summary(report, args)

if __name__ == "__main__":
    main()
