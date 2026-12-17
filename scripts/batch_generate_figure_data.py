"""
Regenerate all figure data by running every scripts/gen_*.py.

Ordering
-------------

1. ``gen_ac_full_group.py`` writes ``data/figure_data/Acortical_learning_count_df.csv``,
   which ``gen_acortical_learning.py``, ``gen_ac_generalization.py`` and
   ``gen_ac_mem.py`` read — so it runs serially FIRST.
2. The remaining producer scripts (now including ``gen_acortical_learning.py``)
   run in parallel.  Most fitting producers no longer fit inline; they write
   ``"<base> fit input"`` payloads instead (via ``utils.save_curve_fit_input``).
3. The post-producer consumers run AFTER the producers, serially, in either order (neither
   reads the other's output):

   * ``gen_curve_fits.py`` reads every ``"<base> fit input"`` payload and writes the
     corresponding ``"<base> fit results"`` with one shared bootstrap seed.
     (``gen_wildtype_two_day_data.py`` keeps its grouped ``fit_two_data_df`` inline.)
   * ``gen_endotaxis.py`` reads the ``"Mask A example manifest"`` written by
     ``gen_wildtype_two_day_data.py`` and reloads those Sessions from the ``DataLoader`` by
     name.  Its Mask-D example is recomputed directly and needs no cache.

   They are serial, not parallel, because both glob the whole cache with
   ``load_all_figure_data()`` while ``save_modular_data`` writes files in place (not
   atomically), so a parallel pair could read the other's half-written file.

Usage
-----
    python batch_generate_figure_data.py [--overwrite | --no-overwrite]

Run from the ``scripts/`` directory (the gen scripts use ``import config`` and
write to ``config.SAVE_DIR``). PYTHONPATH need not be set: the driver prepends this
repo to it for itself and every child, so the run cannot pick up another checkout.
"""
import argparse
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(_REPO_ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
sys.path.insert(0, str(_REPO_ROOT))  # and this process, so `import config` works unaided

# Must run FIRST:
PREREQUISITE_SCRIPTS = ["./gen_ac_full_group.py"]
# Must run AFTER producers (serially -- see docstring, phase 3):
POST_PRODUCER_SCRIPTS = ["./gen_curve_fits.py", "./gen_endotaxis.py"]

parser = argparse.ArgumentParser(description="Generate all figure data")
parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction,)

args = parser.parse_args()
overwrite_str = "--overwrite" if args.overwrite else "--no-overwrite"

# 1. Run the prerequisites serially; fail loudly so dependents never run against
#    a missing or stale CSV.
for script in PREREQUISITE_SCRIPTS:
    print(f"[1/3] Running prerequisite {script} first...")
    subprocess.run([sys.executable, script, overwrite_str], check=True)

# 2. Launch the producer scripts (everything that is not a prerequisite)
deferred = set(PREREQUISITE_SCRIPTS) | set(POST_PRODUCER_SCRIPTS)
producer_scripts = [s for s in sorted(glob("./gen_*.py")) if s not in deferred]
print(f"[2/3] Launching {len(producer_scripts)} producer scripts in parallel...")
process_list = [subprocess.Popen([sys.executable, s, overwrite_str]) for s in producer_scripts]
failures = [s for proc, s in zip(process_list, producer_scripts) if proc.wait() != 0]
if failures:
    raise RuntimeError(f"figure-data generation failed for: {', '.join(failures)}")

# 3. Consumers of producer output, serially (both read the whole cache).
for script in POST_PRODUCER_SCRIPTS:
    print(f"[3/3] Running post-producer {script}...")
    subprocess.run([sys.executable, script, overwrite_str], check=True)
