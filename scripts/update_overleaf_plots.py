"""
Render every ``scripts/plot_*.py`` figure into one output directory (paper/Overleaf export).

Convenience driver that runs all figure scripts in parallel with a shared ``-s`` save path.
Defaults to the in-repo, gitignored ``config.PAPER_FIGURES_DIR`` (no machine-specific
external default); override ``-s`` to point at an external Overleaf tree if desired.

Child scripts are launched with ``sys.executable``, so they inherit whichever interpreter
ran this driver -- invoke it with the m_maze python and the renders land in that env. A
non-zero exit means at least one figure failed; the failing scripts are listed on stderr.

Run (m_maze env, from scripts/). PYTHONPATH need not be set: the driver prepends this
repo to it for itself and every child, so the run cannot pick up another checkout:
    python update_overleaf_plots.py                 # -> ../figures/paper_figures/
    python update_overleaf_plots.py -s /path/to/overleaf/figures
"""
import argparse
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

# --- Point every child at THIS repo, by default -------------------------------------
# `manhattan_maze` is not installed into the env, so it resolves purely from PYTHONPATH.
# On 2026-09-23 PYTHONPATH named the publication-export clone (Zheng_2026_Manhattan)
# instead of this repo, so these scripts ran against a month-old copy of the library:
# two producers died, phases 3-4 never ran, and the producers that DID run left a
# half-updated figure_data cache that nothing downstream flagged.
#
# Children inherit os.environ, so setting it here once makes the whole run self-consistent
# without the caller having to get PYTHONPATH right. The repo root is PREPENDED rather than
# substituted: it therefore always wins for `manhattan_maze`, while any other entries the
# caller set stay importable. scripts/config.py re-checks the result and hard-fails on a
# mismatch, so a stale value can never silently come back.
_REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(_REPO_ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
sys.path.insert(0, str(_REPO_ROOT))  # and this process, so `import config` works unaided

import config

parser = argparse.ArgumentParser(description="Render all plot_*.py figures into one directory.")
parser.add_argument("-s", "--save_path", type=str, default=str(config.PAPER_FIGURES_DIR),
                    help="Directory to save the figure PDFs (default: in-repo paper_figures/).")
args = parser.parse_args()

Path(args.save_path).mkdir(parents=True, exist_ok=True)

# Launch every figure script in its own subprocess with the shared save path.
#
# ``sys.executable``, not "python": the bare name resolves against PATH, which on a machine
# with a conda base env ahead of the project env is an interpreter without matplotlib. Every
# child then dies on import, and -- because the return codes used to be discarded -- the
# driver exited 0 having written nothing. Inheriting the interpreter that launched the driver
# means the children always run in the same env the user invoked, by construction.
process_list = []
scripts_list = glob("./plot_*.py")
for script in scripts_list:
    cmd = [sys.executable, script, "-s", args.save_path]
    proc = subprocess.Popen(cmd)
    process_list.append((script, proc))

failed = [script for script, proc in process_list if proc.wait() != 0]
if failed:
    print(f"\n{len(failed)} of {len(process_list)} figure scripts failed:", file=sys.stderr)
    for script in sorted(failed):
        print(f"  {script}", file=sys.stderr)
    raise SystemExit(1)
print(f"{len(process_list)} figure scripts rendered into {args.save_path}")
