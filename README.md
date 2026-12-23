# Manhattan Maze

Analysis code for *Rapid spatial cognition in mice, with and without neocortex and hippocampus* (Zheng et al., 2026).

Mice navigate a two-floor 11×11 "Manhattan" maze (horizontal corridors on the
bottom floor, vertical corridors on the top floor, connected by holes). This
repository turns the recorded trajectories into the manuscript's learning-curve,
path-similarity, memory, and navigation-model figures.

> Status: figures are reproducible from the included figure data for the manuscript. Trajectory processing code is included, and raw or processed trajectory data will be released on the day of publication. 

For the bout/traverse naming conventions used by the figures and the `figure_data`
keys see [`docs/usage.md`](docs/usage.md); for input data schemas and units see
[`docs/data_contracts.md`](docs/data_contracts.md); for
the manuscript equations, symbols, and units see
[`docs/notation_guide.md`](docs/notation_guide.md). For the learning-curve fits and
the authoritative per-curve sample sizes see
[`docs/curve_fit_summary.md`](docs/curve_fit_summary.md).

## Repository structure

```
manhattan_maze/            # analysis package (importable)
  __init__.py              # public API: DataLoader, Mask, MaskDSpec, Trajectory, Session, Bout
  mask.py                  # Mask (maze geometry / graph; MAZE_SIZE default)
  mask_d.py                # MaskDSpec: hardcoded Mask-D display topology (biclique groups,
                           #   bottleneck / shortest-path corridor indices, plot order + colors)
  trajectory.py            # Trajectory + Session + Bout (data objects)
  data_loader.py           # DataLoader: loading + QC/segmentation pipeline
  utils.py                 # facade re-exporting the computation + plotting submodules below
  analysis.py              # behavioural metrics, turn correctness, animal/session selection,
                           #   figure-data wrangling
  bootstrap.py             # animal-level bootstrap fitting, bootstrap curve CIs, permutation tests
  curve_fit.py             # learning-curve models, nonlinear fitting, analytic CIs, fit quality
  geometry.py              # maze coordinate system: tile/corridor encoding, L1 geometry
  graph.py                 # Floyd-Warshall, shortest paths, Markov-walk models
  similarity.py            # path/transition similarity (adjusted Jaccard, cosine)
  stats.py                 # nonparametric group statistics (Friedman/Kruskal/Wilcoxon/Mann-Whitney)
  io.py                    # figure-data serialization (npy/parquet/pkl) + file lookup
  endotaxis.py             # endotaxis navigation model
  random_walk.py           # first-order Markov walker: completion time, corridor/tile errors,
                           #   bottleneck + traverse-similarity nulls (non-learning chance lines;
                           #   see docs/data_contracts.md, docs/notation_guide.md)
  rl_model.py              # model-free RL agents (corridor + turn) + analytic staircase
                           #   (non-learning null for the error-propagation figure;
                           #    see docs/rl_error_propagation.md)
  plot_utils.py            # plotting facade + set_style()
  plot_style.py            # matplotlib style, drawing primitives, axis/legend/significance formatting
  plot_constants.py        # single home for shared style constants (sizes, widths, colours, glyphs)
  plot_data.py             # plot-ready extractors from live Session/Bout objects (gen side)
  plot_behavior.py         # rasters, corridor discovery, Markov-step, memory, single-session/bout plots
  plot_curves.py           # learning-curve, array-data, and fitted-curve plots
  plot_stats.py            # group/memory/gap comparison plots + statistical annotations, chance lines
  plot_schematics.py       # maze / graph / model schematics and their annotations

scripts/
  config.py                # shared script config: paths, DataLoader kwargs, curve-fit specs
                           #   (param names + LaTeX), GENOTYPES, figure-label conventions, colors
  gen_*.py                 # generate figure data into data/figure_data/ (one producer per figure
                           #   group; each documents its "Saved keys" data contract in its docstring):
                           #   gen_ac_full_group (runs first), gen_ac_generalization, gen_ac_mem,
                           #   gen_acortical_learning, gen_error_propagation, gen_maskd_model_comparison,
                           #   gen_olfaction, gen_wildtype_d_data, gen_wildtype_two_day_data
  gen_curve_fits.py        # central bootstrap curve fitting + two-day ratio CIs (runs after producers)
  gen_endotaxis.py         # endotaxis model + Mask-D transition matrices (runs after producers)
  plot_*.py                # render manuscript figure PDFs from figure data (see table below)
  batch_generate_figure_data.py   # run all gen_*.py in the correct order
  update_overleaf_plots.py # render every plot_*.py into figures/paper_figures/ (or an external -s dir)
  video/                   # supplementary-video tooling — (Only works with raw videos):
                           #   generate_annotated_videos.py (library) + generate_supplementary_video_clips.py
                           #   (driver) + assemble_supplementary_videos.py + generate_ac_traverse_comparison.py
                           #   (acortical first-vs-late traverse clip); not part of the figure generation pipeline 
  extras/                  # generate_cpf.py (driver) + cpf_segmentation.py (library): rebuild
                           #   trajectories/raw/*cpf_df.pickle from trajectories/dlc_tracking/ + data/rois/ (head, 0.4)
data/
  masks/                   # maze hole geometry (holes_*.npy)  [committed]
  trajectories/            # dlc_tracking/ -> extras/generate_cpf.py -> raw/ -> DataLoader -> processed/
    dlc_tracking/          #   DeepLabCut tracking, one .h5 per published recording [local only] [will be available on publication]
    raw/                   #   cell-per-frame trajectories (*cpf_df.pickle), written by generate_cpf.py  [will be committed on publication]
    processed/             #   segmented, QC-fixed bouts cached by DataLoader (regenerated from raw/) [will be committed on publication]
  rois/                    # per-session wall grids <nn>_wall_pos.npy (+ <nn>_ROI_dict.pickle, <nn>_exclude.npy)  [will be committed on publication]
  rewards/                 # reward (LED) event CSVs  [will be committed on publication]
  verified_room_status/    # per-session timestamps  [will be committed on publication]
  manual_fixes/            # manual QC fixes (JSON)  [will be committed on publication]
  manhattan_metadata_published.csv  # session metadata read by the pipeline (config.py);
  Top_view_labeled.png     # labelled arena photo (plot_oa_supp.py panel A)  [committed]
  figure_data/             # figure-ready arrays/tables  [committed; regenerated by batch_generate_figure_data.py]
  traj_errors/             # DataLoader QC error dumps for manual fixes  [local only]

docs/
  usage.md                 # developer guide
  data_contracts.md        # input/figure-data schemas, units, failure modes
  notation_guide.md        # manuscript equations, symbols, units
  curve_fit_summary.md     # learning-curve fits + per-curve sample sizes
  covariate_robustness.md  # sex/age/experimenter/room covariate checks
  acortical_training_history.md  # per-session training history of acortical mice
  nhst_report.md           # NHST report
figures/
  paper_figures/           # the manuscript figure PDFs + MRI/HSV PNGs
```

## Installation

Requires Python 3.12.

```shell
conda create --name m_maze python=3.12
conda activate m_maze
conda install --file requirements.txt    # or: pip install -r requirements.txt
```

All commands below assume the `m_maze` environment is active.

## Data requirements

**Included.** Everything needed to render the manuscript figures:

- `data/figure_data/` — the figure-ready arrays and tables every `plot_*.py` reads.
- `data/masks/` — maze hole geometry (`holes_*.npy`).
- `data/manhattan_metadata_published.csv` — metadata for the analysed recordings.
- `data/Top_view_labeled.png` — maze photo, read directly by `plot_oa_supp.py`.

**Not included.** The behavioral trajectory data — the reduced per-frame cell-position
recordings, the per-recording reward and room-status files, and the upstream DeepLabCut
pose tracking and videos they were decoded from. These files are stored in a separate DOI [available on publication].

Raw videos of behavior are only needed by the supplementary-video tooling.  

Consequently `scripts/gen_*.py` and `batch_generate_figure_data.py` **cannot run from
this checkout**; they are included as the provenance of `data/figure_data/`, not as
runnable steps. Rendering a figure does not need them — every `plot_*.py` reads
`data/figure_data/` directly.

See [`docs/data_contracts.md`](docs/data_contracts.md) for the schema and units of every
data object that does ship.

## Regenerating the manuscript figures

### Rebuilding trajectories from DLC tracking (optional, requires external data)

Not needed to reproduce the figures: the committed `data/trajectories/raw/*cpf_df.pickle`
files are the pipeline's input. Use this only to regenerate them from DeepLabCut output,
or to add a new session. Data flow:

```
data/trajectories/dlc_tracking/  --extras/generate_cpf.py-->  data/trajectories/raw/
                                 --DataLoader(force_reprocess=True)-->  data/trajectories/processed/
```

**Inputs**

- **Tracking:** exactly one DLC export per recording in `data/trajectories/dlc_tracking/`
  (gitignored, ~50 GB for the published sessions), `.h5` preferred (needs PyTables,
  `tables` in `requirements.txt`) or `.csv`, named as DLC writes it, starting with the
  session nickname: `<nn>_<YYYYMMDD>_<HHMMSS>_...DLC_....h5`. `_meta`/`_full` pickles
  are ignored.
- **ROIs:** per-nickname files in `data/rois/` (committed): `<nn>_wall_pos.npy`, plus
  `<nn>_ROI_dict.pickle` for uncropped videos and, where DLC parks a false detection at a
  fixed spot, `<nn>_exclude.npy`.
- The segmentation convention is fixed for every session (head-centre keypoint,
  likelihood threshold 0.4); see
  [`scripts/extras/cpf_segmentation.py`](scripts/extras/cpf_segmentation.py).

A new session also needs its row in `data/manhattan_metadata_published.csv` (plus reward
and room-status files) before `DataLoader` will load it.

**Step 1: tracking → raw cell-per-frame trajectories** (from `scripts/`):

```shell
cd scripts
python extras/generate_cpf.py -j 8                 # every published nickname without a cpf yet, 8 in parallel
python extras/generate_cpf.py -j 8 --force         # rebuild every published nickname
python extras/generate_cpf.py 735_a1 T3_a1         # selected nicknames (new ones too)
python extras/generate_cpf.py --out-dir /tmp/cpf   # trial run, leaves raw/ untouched
```

Sessions that already have a cpf in the output folder are skipped unless `--force`. The
terminal prints one line per session tagged `SKIP` (cpf exists), `NEW` (generated),
`MISSING` (no tracking export) or `ERROR`, then a summary listing what needs attention.
Each generated session is written to `data/trajectories/raw/<YYMMDD>_<nn>[_cropped]_cpf_df.pickle`.
`DataLoader` reads the newest-dated file per nickname, so the new file takes effect
immediately. Before writing, each generated session is compared frame by frame with the cpf it
replaces; review `data/trajectories/generate_cpf_report.csv` (gitignored) before
committing the new raw files.

**Step 2: raw → processed (segmented, QC-fixed) bouts.** The processed cache is only
rebuilt when it is missing or when forced:

```python
from manhattan_maze import DataLoader
data = DataLoader(data_dir='../data',
                  metadata_filename='manhattan_metadata_published.csv',
                  manual_fixes_path='manual_fixes/manual_fixes.json',
                  force_reprocess=True,
                  check_trajectories=True,
                  automated_fixes=True)
traj = data['735_a1']    # Trajectory object
```

This writes `data/trajectories/processed/<nn>.pickle` (gitignored) with the automated and
manual fixes applied; see [`docs/usage.md`](docs/usage.md) for the arguments and the
manual-fix schema. To push the change into the figures, rerun
`python batch_generate_figure_data.py --overwrite` (next section).

### Regenerating the figure data (not available from this checkout)
Run from the scripts/ directory (the scripts use import config and write to data/figure_data/):

```shell
cd scripts
python batch_generate_figure_data.py --overwrite     # writes data/figure_data/
```

batch_generate_figure_data.py runs in three phases to respect cross-script dependencies:

1. gen_ac_full_group.py (writes the traverse-based learning-count CSV and the (animal, mask) traversed/failed grouping the other acortical scripts read),
2. the remaining producer scripts in parallel (including gen_acortical_learning.py); most write "<base> fit input" payloads rather than fitting inline,
3. the post-producer consumers, serially: gen_curve_fits.py (central bootstrap fitting from those payloads with one shared seed → "<base> fit results" + "<base> bootstrap params", plus the two-day Day2/Day1 parameter-ratio tables) and gen_endotaxis.py (reads the Mask-A example manifest; also writes the outskirt-removed Mask-D corridor transition matrices + adjacency for the bottleneck-transition figures).

### Regenerating figures from the included figure data

Each `plot_*.py` reads `data/figure_data/` and writes a PDF (use `-s <dir>` to
set the output directory). Generate the figure data first (above), then run the
relevant script. To render every figure at once into `paper_figures/`, run
`python update_overleaf_plots.py`.

Manuscript figure numbers below follow `main.tex` (main Fig.1–6; supplementary Fig.S1–S15,
where S5/S6 are the MRI images and have no plotting script). The output PDF basename matches
the `\includegraphics` name in `main.tex`.

| Script                      | What it plots                                           | Figure (PDF)                 |
|-----------------------------|---------------------------------------------------------|------------------------------|
| `plot_first_mask.py`        | Mask A: example trajectories and learning curves        | Fig.1  (`first_mask.pdf`)    |
| `plot_day2.py`              | Day 2 cross-mask (A/B/C) comparison                     | Fig.2  (`day2.pdf`)          |
| `plot_d_full.py`            | Mask D: main (trajectories, learning, bottleneck, routes) | Fig.3  (`maskd.pdf`)         |
| `plot_ac_rapid.py`          | Acortical: rapid learning / example rasters             | Fig.4  (`acortical_rapid.pdf`) |
| `plot_ac_mem_gen.py`        | Acortical: memory and generalization                    | Fig.5  (`ac_mem_gen.pdf`)    |
| `plot_algorithm.py`         | Candidate algorithms: Q-learning vs endotaxis (Mask D) + error propagation (Mask A) | Fig.6  (`algo.pdf`)        |
| `plot_oa_supp.py`           | Wildtype: Mask O vs A Day-1 supplementary               | Fig.S1  (`oa_supp.pdf`)      |
| `plot_curve_fit_supp.py`    | Two-day learning-curve model / fit supplementary        | Fig.S2  (`curve_fit_supp.pdf`) |
| `plot_day2_supp.py`         | Day 2: supplementary                                    | Fig.S3  (`day2_supp.pdf`)    |
| `plot_d_supp.py`            | Mask D: supplementary (incl. route-similarity detail)   | Fig.S4  (`d_supp.pdf`)       |
| —                           | MRI images (static, no script)                          | Fig.S5–S6 (`mri3.png`, `MRI_HSV_white.png`) |
| `plot_ac_oa_supp.py`        | Acortical: Mask O / A supplementary                     | Fig.S7  (`ac_oa_supp.pdf`)   |
| `plot_ac_full_group.py`     | Acortical: traversed vs failed mice (counts, pre-reward exploration, speed) | Fig.S8  (`ac_full_group.pdf`) |
| `plot_ac_curve_fit_supp.py` | Acortical: curve-fit supplementary                      | Fig.S9  (`ac_curve_fit_supp.pdf`) |
| `plot_ac_mem_supp.py`       | Acortical: memory supplementary                         | Fig.S10 (`ac_mem_sup.pdf`)   |
| `plot_bc_gen_supp.py`       | Masks B/C generalization supplementary                  | Fig.S11 (`ac_bc_supp.pdf`)   |
| `plot_d_gen_supp.py`        | Mask D generalization + route similarity supplementary  | Fig.S12 (`ac_d_supp.pdf`)    |
| `plot_ef_gen_supp.py`       | Masks E/F generalization supplementary                  | Fig.S13 (`acortical_ef_supp.pdf`) |
| `plot_olfaction.py`         | Landmark-swap (olfaction) comparison                    | Fig.S14 (`olfaction.pdf`)    |
| `plot_single_north.py`      | Single-north housing: sortie direction / cage proximity | Fig.S15 (`north_supp.pdf`)   |

## Supplementary video clips

The annotated behavioral clips in the manuscript's supplementary videos are built from the
raw behavioral videos and DeepLabCut tracking, neither of which is distributed. That tooling
is therefore not included here and is not part of the figure pipeline.

## Reproducibility

- **Random seeds.** The `gen_*.py` scripts that resample (`gen_curve_fits`,
  `gen_ac_mem`, `gen_acortical_learning`, `gen_maskd_model_comparison`,
  `gen_olfaction`, `gen_wildtype_d_data`, `gen_wildtype_two_day_data`) expose a
  `--seed` argument whose default (0) is the published one; it controls bootstrap and
  simulation draws. Example animals are **pinned by name**
  (`utils.pin_example_rows`), not drawn by position, so they do not change with the
  seed or as cohorts grow.
- **Caches.** Processed trajectories (`data/trajectories/processed/`) and figure
  data (`data/figure_data/`) are caches. Delete and rerun to rebuild from the
  committed inputs.
- **Figure caches hold no live objects.** Example sessions and traverses are stored
  as flat `.parquet` tables (`manhattan_maze.plot_data` builds them; the plotting
  methods and the plot scripts share one extractor per panel), so moving a class
  cannot break a cache. The single exception is `masks.pkl`, listed in
  `manhattan_maze.io.LIVE_OBJECT_PICKLE_ALLOWLIST` because `Mask` objects are *called* as
  objects downstream; delete `data/figure_data/` and rerun
  `batch_generate_figure_data.py --overwrite` after moving `Mask`.
  `save_modular_data` warns on any non-allowlisted key that pickles a live object,
  and `tests/test_figure_cache_objects.py` fails the build if one reaches disk. Because
  keys are filename stems, `load_all_figure_data` also raises if it finds the same
  key in two formats — delete the stale file rather than guessing which wins.
- **Model conventions (see `docs/notation_guide.md`).** Both the
  traverse-duration and turn-error learning curves use the same exponential
  model `value(b) = ∞ + (0 − ∞)·exp(−rate·(b−1))`, indexed from `b = 1`; the
  learning-rate parameter is `δ` (duration, stored `delta`) / `ε` (turn error,
  stored `epsilon`), and residuals are `ξ^D`/`ξ^E`. The turn error rate is
  **approach-conditioned** (a hole crossing is scored only when the mouse enters
  on the shortest-path corridor, giving a 0.5 chance level); the older
  `include="all"`/`"first"` scoring is deprecated. The adjusted-Jaccard
  path-similarity correction (subtracting guaranteed transitions) is
  **Mask-D-specific**; other masks use standard Jaccard.

### Verifying outputs match the published version

1. Re-render the figures from the included caches: `cd scripts` then the relevant
   `plot_*.py` (or `python update_overleaf_plots.py` for all of them).
2. Compare the resulting PDFs to those in `figures/paper_figures/`. Curve values and
   statistics match within floating-point tolerance; example-animal panels are
   qualitatively identical for any `--seed`.

Regenerating `data/figure_data/` itself is not possible from this checkout — it requires
the trajectory data, which is not distributed.

## How to cite

### Data and code
If you use this code or data, please cite:

> Jieyu Zheng, Rogério Guimarães, Zeynep Turan, Anwesha Das, Jennifer Y. Hu,
> Katelyn Sadorf, Pietro Perona, Markus Meister. *Rapid spatial cognition in mice, with
> and without neocortex and hippocampus*. California Institute of Technology, 2026.

```bibtex
@article{zheng2026rapid,
  title   = {Rapid spatial cognition in mice, with and without neocortex and hippocampus},
  author  = {Zheng, Jieyu and Guimar{\~a}es, Rog{\'e}rio and Turan, Zeynep and
             Das, Anwesha and Hu, Jennifer Y. and Sadorf, Katelyn and
             Perona, Pietro and Meister, Markus},
  year    = {2026}
}
```

### Preprint

```bibtex

@misc{zheng_rapid_2026,
	title = {Rapid spatial cognition in mice, with and without neocortex and hippocampus},
	copyright = {© 2026, Posted by openRxiv. This pre-print is available under a Creative Commons License (Attribution 4.0 International), CC BY 4.0, as described at http://creativecommons.org/licenses/by/4.0/},
	url = {https://www.biorxiv.org/content/10.64898/2026.08.30.747945},
	doi = {10.64898/2026.08.30.747945},
	language = {en},
	urldate = {2026-09-26},
	publisher = {bioRxiv},
	author = {Zheng, Jieyu and Guimarães, Rogério and Turan, Zeynep and Das, Anwesha and Hu, Jennifer Y. and Sadorf, Katelyn and Perona, Pietro and Meister, Markus},
	month = sep,
	year = {2026},
	note = {ISSN: 2692-8205
Pages: 2026.08.30.747945
Section: New Results}}
```

### Peer-reviewed publication

Journal and DOI will be added here on publication.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file
for details.
