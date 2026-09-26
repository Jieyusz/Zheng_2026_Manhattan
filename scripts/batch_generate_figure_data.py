"""
Regenerate all figure data by running every scripts/gen_*.py.

Ordering
-------------
``gen_rl_simulation.py`` and ``gen_rl_turn_simulation.py`` are skipped entirely: they are
manual RL-validation scripts whose output no figure, notebook or test reads (see
``VALIDATION_SCRIPTS``).  Of the rest, cross-script dependencies force a four-phase order:

1. ``gen_count_df.py`` writes ``data/figure_data/Acortical_learning_count_df.csv``,
   which ``gen_acortical_learning.py``, ``gen_ac_generalization.py`` and
   ``gen_ac_mem.py`` read — so it runs serially FIRST.
2. The remaining producer scripts (now including ``gen_acortical_learning.py``)
   run in parallel.  Most fitting producers no longer fit inline; they write
   ``"<base> fit input"`` payloads instead (via ``utils.save_curve_fit_input``).
3. ``gen_curve_fits.py`` reads every ``"<base> fit input"`` payload and writes the
   corresponding ``"<base> fit results"`` with one shared bootstrap seed, so it
   runs serially AFTER the producers.  (``gen_wildtype_two_day_data.py`` keeps its
   grouped ``fit_two_data_df`` inline and is unaffected.)
4. ``gen_endotaxis.py`` reads the ``"Mask A example manifest"`` written by
   ``gen_wildtype_two_day_data.py`` (via ``load_all_figure_data()``), so it runs serially
   LAST.  It needs the manifest rather than recomputing the selection because the Mask-A
   example animals are drawn by a seeded ``np.random.choice`` in that script; it then
   reloads the live Session from the ``DataLoader`` by name.  Its Mask-D example is
   recomputed directly (the last three wildtype Day-1 sessions) and needs no cache.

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
PREREQUISITE_SCRIPTS = ["./gen_count_df.py"]
# Must run AFTER producers:
CURVE_FIT_SCRIPT = "./gen_curve_fits.py"
# Must run LAST:
FINAL_SCRIPTS = ["./gen_endotaxis.py"]
# Never run from here.  These are manual VALIDATION scripts: they retrain model-free-RL
# agents to confirm the analytic staircase that plot_error_propagation_supp.py actually
# plots, so their output is an inspection artifact that no figure loads.  Both docstrings
# already say they are excluded -- but the ./gen_*.py glob below picked them up anyway, so
# every batch run paid for the training and left two unread keys in the cache.
# VALIDATION_SCRIPTS = ["./gen_rl_simulation.py", "./gen_rl_turn_simulation.py"]

parser = argparse.ArgumentParser(description="Generate all figure data")
parser.add_argument("-ow", "--overwrite", action=argparse.BooleanOptionalAction,)

args = parser.parse_args()
overwrite_str = "--overwrite" if args.overwrite else "--no-overwrite"

# 1. Run the prerequisites serially; fail loudly so dependents never run against
#    a missing or stale CSV.
for script in PREREQUISITE_SCRIPTS:
    print(f"[1/4] Running prerequisite {script} first...")
    subprocess.run([sys.executable, script, overwrite_str], check=True)

# 2. Launch the producer scripts (everything that is not a prerequisite)
deferred = (set(PREREQUISITE_SCRIPTS) | {CURVE_FIT_SCRIPT} | set(FINAL_SCRIPTS))
#            | set(VALIDATION_SCRIPTS))
producer_scripts = [s for s in sorted(glob("./gen_*.py")) if s not in deferred]
print(f"[2/4] Launching {len(producer_scripts)} producer scripts in parallel...")
process_list = [subprocess.Popen([sys.executable, s, overwrite_str]) for s in producer_scripts]
failures = [s for proc, s in zip(process_list, producer_scripts) if proc.wait() != 0]
if failures:
    raise RuntimeError(f"figure-data generation failed for: {', '.join(failures)}")

# 3. Derived data from producer output
print(f"[3/4] Running central curve fitting {CURVE_FIT_SCRIPT}...")
subprocess.run([sys.executable, CURVE_FIT_SCRIPT, overwrite_str], check=True)

# 4. Run the final consumer scripts serially, after their inputs exist.
for script in FINAL_SCRIPTS:
    print(f"[4/4] Running consumer {script} last...")
    subprocess.run([sys.executable, script, overwrite_str], check=True)
