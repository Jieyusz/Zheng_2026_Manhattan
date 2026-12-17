"""Driver for generating the supplementary annotated video clips.

MANUSCRIPT PREPARATION ONLY -- NOT FOR PUBLIC USE. This tooling exists solely to
produce the manuscript's supplementary videos. It is NOT part of the
reproducible figure pipeline, is excluded from the tests / reproducibility
guarantees, and CANNOT be run from a released checkout: it depends on raw
behavioral videos, DeepLabCut tracking CSVs, ROI files and per-cohort processing
metadata that are not committed or distributed with this repository.

This file owns all **local, machine-specific paths** and the **selection of
which bouts** to render. It is not meant to be shipped/run on a fresh checkout
(the raw videos, tracking CSVs and ROI files it points at are local only).

It builds six supplementary videos, each mapped to an existing plot script:

- Supp. Video 1 -- Maze layout + mask switch (Mask A example animal): two clips
    (a) clean out+home Mask O traverses (2x); (b) raw mask-reconfiguration clip (2x).
- Supp. Video 2 -- continuous Mask A example segment with tile-distance inset (8x).
- Supp. Video 3 -- overnight-comparison traverses (plot_day2.py), each rendered
    individually (4x, growing tile-distance-to-reward inset).
- Supp. Video 4 -- continuous Mask D span over the selected traverses
    (plot_d_supp.py panel H), spatial inset, no turn error (8x).
- Supp. Video 5 -- acortical example segment (plot_ac_rapid.py), tile-distance
    inset (8x).
- Supp. Video 6 -- the acortical example's 10th outbound + 10th homebound traverses
    and the control reference's matching pair (plot_ac_rapid.py), each rendered
    individually (4x, tile-seq inset).

Speed-up is by frame-skipping (keep every Nth frame) for small files.

Usage::

    conda activate m_maze
    cd scripts/video
    PYTHONPATH=../..:/home/jieyu/Documents python generate_supplementary_video_clips.py [-vi {1..6} | --all]

``-vi N`` generates one video; omitting it generates all sequentially in one
process; ``--all`` generates all concurrently, one subprocess per video (faster).
"""

import sys
import os
import argparse
import subprocess

# All supplementary-video indices (used by --all).
VIDEO_INDICES = (1, 2, 3, 4, 5, 6)

# --- Local paths (edit for your machine) -----------------------------------
system_path = "/home/jieyu/Documents"
preprocessing_path = f"{system_path}/manhattan_g1"          # manhattan_g1 preprocessing tree
manhattan_maze_path = f"{system_path}/Manhattan_Maze"       # this repo
# Raw-video directories, searched in order (videos are spread across drives).
input_video_dir = [
    "/media/jieyu/Mht_bkp1/videos/concatenated_videos",
    "/media/jieyu/Mht_bkp2/videos/concatenated_videos",
    "/media/jieyu/Mht_process/videos_for_tracking",
]
output_video_dir = "/home/jieyu/Videos/supplementary_clips"
processing_metadata_filename = "manhattan_metadata-wildtype.csv"

# --- Imports ---------------------------------------------------------------
sys.path.append(system_path)                       # so manhattan_g1 is importable
sys.path.append(manhattan_maze_path)               # so manhattan_maze is importable
sys.path.append(f"{manhattan_maze_path}/scripts")  # so config (scripts/config.py) is importable

import config  # noqa: E402  (scripts/config.py -- shared paths & DataLoader kwargs)
import manhattan_maze as mm  # noqa: E402
from manhattan_maze import utils  # noqa: E402
from generate_annotated_videos import (  # noqa: E402
    VideoConfig, generate_videos, generate_segment_video, clip_raw_video, resolve_video_path,
)

# Number of bouts in the "Mask A example segment" is config.MASK_A_SEGMENT_BOUTS,
# the single source of truth shared with gen_wildtype_two_day_data.py (which saves
# data[nn][a_sidx].slice(0, config.MASK_A_SEGMENT_BOUTS)) so this video renders the
# same window as Panel E of plot_first_mask.py.

# Inset current-position marker matching the head-center keypoint (kp_info["head"]
# = BGR (255,153,51)) -> RGB for matplotlib. A blue "mouse" dot.
HEAD_MARKER_RGB = (51 / 255, 153 / 255, 255 / 255)

# Shared width fraction for the time-series insets (tile-seq / tile-distance) so
# they render at identical size across the videos that use them (2, 3, 5, 6).
TILE_INSET_FRAC = 0.42 * 0.8

# Per-cohort processing metadata (Nickname -> Video_name) under preprocessing_path.
# Mask D / two-day animals live in the wildtype CSV; acortical animals in their own.
mask_d_processing_metadata_filename = "manhattan_metadata-wildtype.csv"
acortical_processing_metadata_filename = "manhattan_metadata-acortical.csv"

# Per-animal crop-offset overrides (nickname -> (x_cropped, y_cropped)) for
# recordings whose DLC crop origin differs from the per-room default in
# load_video_resources. 074_t1 is a newer reprocessed video (2026 small-cropped
# DLC model) whose true crop origin is ~(336, 20), not the E_small default
# (340, 48); without this its keypoints/holes sit ~28px too low. Calibrated by
# aligning the keypoints to the mouse silhouette (background-subtraction check).
# Currently inactive: 074_t1 is no longer among the selected examples. Supp. Video 6's
# reference is now the wildtype example (config.MASK_A_EXAMPLE_ID), and no control mouse is
# rendered at all. Retained because the calibration is expensive to redo and 074_t1 can
# reappear if the example selection changes.
CROP_OFFSET_OVERRIDES = {"074_t1": (336, 20)}


def _example_row(figure_data_dict, base, example_id):
    """Return the first ``<base> example bout meta`` row for ``example_id``.

    The figure caches no longer hold pickled ``"<base> example sessions"`` Session
    objects with flat per-bout tables, so the animal/session identity behind an
    example index now has to be read off a column instead of an attribute. Every
    row of one example shares ``trajectory_name`` / ``session_idx``, so the first
    one identifies the selection.
    """
    meta = figure_data_dict[f"{base} example bout meta"]
    rows = meta[meta.example == example_id]
    if rows.empty:
        raise KeyError(f"no rows for example {example_id} in '{base} example bout meta'")
    return rows.iloc[0]


def _example_session(data, figure_data_dict, base, example_id):
    """Return (nickname, live Session) for the ``<base>`` example selection.

    Resolves the identity from the flat tables, then hands back the freshly
    loaded ``Session`` so all rendering uses live objects (the exported tables
    carry no trajectory geometry).
    """
    row = _example_row(figure_data_dict, base, example_id)
    nn = row.trajectory_name
    return nn, data[nn][int(row.session_idx)]


def _example_trajectory(data, figure_data_dict):
    """Return (nickname, live Trajectory) for the shared Mask A example animal.

    Videos 1 and 2 need the whole animal (they index its Mask O and Mask A
    sessions by ``mask_order``), so this resolves the nickname the same way as
    ``_example_session`` but returns the parent ``Trajectory``.
    """
    nn = _example_row(figure_data_dict, "Mask A", config.MASK_A_EXAMPLE_ID).trajectory_name
    return nn, data[nn]


def _pick_clean_late_out_and_back(session):
    """Pick a late outbound (H-O) + homebound (O-H) traverse with no adjacent sorties.

    Uses ``get_traverse_indices`` + ``get_sortie_counts`` (element k = number of
    sorties immediately preceding traverse k, in chronological traverse order).
    Walks from the latest traverse backward, returning the first adjacent
    ``(H-O, O-H)`` pair with no sorties before either and none before the next
    traverse. Falls back to the latest clean H-O and latest clean O-H
    independently.

    Returns
    -------
    (Bout, Bout)
        ``(outbound_bout, homebound_bout)``.
    """
    ho_indices, oh_indices = session.get_traverse_indices()
    trav = sorted(ho_indices + oh_indices)
    counts = session.get_sortie_counts()

    def clean_before(k):
        return counts[k] == 0

    def clean_after(k):
        return (k + 1 >= len(counts)) or (counts[k + 1] == 0)

    # preferred: an adjacent clean H-O -> O-H pair, as late as possible
    for k in range(len(trav) - 1, 0, -1):
        b0, b1 = session[trav[k - 1]], session[trav[k]]
        if (b0.bout_type == "H-O" and b1.bout_type == "O-H"
                and clean_before(k - 1) and clean_before(k) and clean_after(k)):
            return b0, b1

    # fallback: latest clean H-O and latest clean O-H independently
    out_bout = home_bout = None
    for k in range(len(trav) - 1, -1, -1):
        b = session[trav[k]]
        if clean_before(k) and clean_after(k):
            if out_bout is None and b.bout_type == "H-O":
                out_bout = b
            if home_bout is None and b.bout_type == "O-H":
                home_bout = b
        if out_bout is not None and home_bout is not None:
            break
    if out_bout is None or home_bout is None:  # last resort: newest of each type
        out_bout = out_bout or session.filter("H-O").bouts[-1]
        home_bout = home_bout or session.filter("O-H").bouts[-1]
    return out_bout, home_bout


def supp_video_1(data, _traj, out_root):
    """Generate the two clips of Supplementary Video 1 (maze layout + mask switch, 2x).

    Uses config.MASK_O_EXAMPLE_NICKNAME, *not* the Mask A example animal: this video
    illustrates the Mask O task and the O->A reconfiguration, and the storyboard in
    assemble_supplementary_videos.py has been built on that animal's clips since
    2026-08-05. Pinning it here keeps the generator and the storyboard in agreement
    (previously the generator rendered the Mask A example animal, whose Mask O clips
    the storyboard never referenced).
    """
    out_dir = os.path.join(out_root, "supp_video_1")
    os.makedirs(out_dir, exist_ok=True)

    traj = data[config.MASK_O_EXAMPLE_NICKNAME]
    sess_O = traj[traj.mask_order.index("O")]

    # (a) one clean late outbound + one clean late homebound traverse in Mask O
    out_bout, home_bout = _pick_clean_late_out_and_back(sess_O)
    cfg_a = VideoConfig(speed=2.0, concatenate=False, draw_traj_inset=False,
                        show_turn_error_rate=False, show_duration=True, draw_keypoints=True)
    generate_videos([out_bout, home_bout], data, out_dir, input_video_dir, preprocessing_path,
                    config=cfg_a, processing_metadata_filename=processing_metadata_filename)

    # (b) raw unannotated clip of the maze reconfiguration between the sessions.
    # Use the room-status configuration boundaries (end of the Mask O config,
    # start of the Mask A config) rather than the bout-derived session bounds.
    # Reuse the annotated clips' crf + resize_factor so file sizes stay consistent.
    config_frames = data._session_timestamps[traj.name]  # [(label, (start, end)), ...], per config
    switch_start = config_frames[traj.mask_order.index("O")][1][1]  # end of Mask O config
    switch_end = config_frames[traj.mask_order.index("A")][1][0]    # start of Mask A config
    video_path = resolve_video_path(traj.name, input_video_dir, preprocessing_path,
                                    processing_metadata_filename)
    switch_out = os.path.join(out_dir, f"{traj.name}_mask_switch_O_to_A.mp4")
    clip_raw_video(video_path, switch_start, switch_end, data.FPS,
                   switch_out, speed=2.0, crf=cfg_a.crf, resize_factor=cfg_a.resize_factor)

    print(f"Supp. Video 1 clips written to {out_dir}")


def supp_video_2(data, traj, out_root):
    """Generate Supplementary Video 2: continuous Mask A example segment (8x).

    One continuous clip over the Mask A example segment
    (session.slice(0, config.MASK_A_SEGMENT_BOUTS)), spanning the out-of-maze gaps,
    with a thin scrolling tile-distance inset.
    Turn error rate is a traverse metric -> omitted on sorties.
    """
    out_dir = os.path.join(out_root, "supp_video_2")
    os.makedirs(out_dir, exist_ok=True)

    sess_A = traj[traj.mask_order.index("A")]
    segment = sess_A.slice(0, config.MASK_A_SEGMENT_BOUTS)
    cfg = VideoConfig(speed=8.0, draw_traj_inset=True, inset_type="tile_distance",
                      show_turn_error_rate=True, turn_error_traverses_only=True,
                      show_duration=True, draw_keypoints=True,
                      inset_frac=TILE_INSET_FRAC, inset_corner="bl", tile_distance_window_s=20.0,
                      context_session=sess_A)  # true session-time origin + traverse numbering
    generate_segment_video(segment, data, out_dir, input_video_dir, preprocessing_path,
                           config=cfg, processing_metadata_filename=processing_metadata_filename)
    print(f"Supp. Video 2 written to {out_dir}")


def supp_video_3(data, figure_data_dict, out_root):
    """Generate Supplementary Video 3: overnight-comparison traverses, individually (4x).

    Renders each traverse shown in plot_day2.py's "Overnight traverse comparison"
    panels (first animal of each (idx, bouts) tuple, outbound + homebound) as its
    own clip with a growing tile-distance-to-reward inset.
    """
    import matplotlib.pyplot as plt

    out_dir = os.path.join(out_root, "supp_video_3")
    os.makedirs(out_dir, exist_ok=True)

    # The "Overnight traverse comparison" nested (idx, bouts) lists were replaced with a
    # flat table; one row per (direction, set_idx, animal_idx). set_idx k still maps to
    # plot_day2.py's trajectory_colors[k] = Dark2(k), and animal_idx 0 is the first
    # animal of the set -- the one the old bouts[0] picked out.
    meta = figure_data_dict["Overnight traverse example bout meta"]
    first_animal = meta[meta.animal_idx == 0].sort_values(["direction", "set_idx"],
                                                          ascending=[False, True])
    bout_colors = [(data[r.trajectory_name][int(r.session_idx)][int(r.bout_idx)],
                    plt.cm.Dark2(int(r.set_idx))[:3])
                   for r in first_animal.itertuples()]

    # Render each traverse individually so its inset line uses the matching
    # main-figure color; marker = blue head-center dot. Inset width 80% of prior.
    for bout, color in bout_colors:
        cfg = VideoConfig(speed=4.0, concatenate=False, draw_traj_inset=True, inset_type="tile_seq",
                          inset_frac=TILE_INSET_FRAC, inset_corner="bl",
                          inset_line_color=color, inset_marker_color=HEAD_MARKER_RGB,
                          show_turn_error_rate=True, show_duration=True, draw_keypoints=True)
        generate_videos([bout], data, out_dir, input_video_dir, preprocessing_path,
                        config=cfg, processing_metadata_filename=processing_metadata_filename)
    print(f"Supp. Video 3 written to {out_dir}")


def supp_video_4(data, figure_data_dict, out_root):
    """Generate Supplementary Video 4: a continuous Mask D span (8x).

    Clips the raw span covering the selected Mask D traverses (tr_indices into the
    filtered traverse list), including intervening sorties / out-of-maze gaps.
    Spatial trajectory inset; traverse duration; no turn error (undefined on Mask D).
    """
    out_dir = os.path.join(out_root, "supp_video_4")
    os.makedirs(out_dir, exist_ok=True)

    _nn, sess = _example_session(data, figure_data_dict, "Mask D",
                                 config.MASK_D_EXAMPLE_ID)  # matches plot_d_supp.py panel H
    traverses = sess.filter("traverse")
    tr_indices = config.MASK_D_MOTIF_TRAVERSES
    segment = sess.slice(traverses[tr_indices[0]].idx, traverses[tr_indices[-1]].idx + 1)
    # Smaller than TILE_INSET_FRAC (0.336) on purpose: this is the only video using the
    # *square* "trajectory" inset, whose height follows its own 1:1 aspect rather than the
    # short time-series shape the other videos use. At 0.336 in this room's 694x486 frame
    # the inset stood 233 px tall (48% of frame height) and its top edge cut across the
    # bottom of the home cage, bisecting the mouse while it rested there between bouts.
    # 0.28 -> 194 px, clearing the cage by ~20 px while staying legible (~18 px/maze cell).
    cfg = VideoConfig(speed=8.0, draw_traj_inset=True, inset_type="trajectory",
                      inset_frac=0.28, inset_corner="bl", inset_marker_color=HEAD_MARKER_RGB,
                      show_turn_error_rate=False, show_duration=True, draw_keypoints=True,
                      context_session=sess)  # true session-time origin + traverse numbering
    generate_segment_video(segment, data, out_dir, input_video_dir, preprocessing_path,
                           config=cfg, processing_metadata_filename=mask_d_processing_metadata_filename)

    print(f"Supp. Video 4 written to {out_dir}")


def supp_video_5(data, figure_data_dict, out_root):
    """Generate Supplementary Video 5: acortical example segment (8x), tile-distance inset."""
    out_dir = os.path.join(out_root, "supp_video_5")
    os.makedirs(out_dir, exist_ok=True)

    _nn, sess = _example_session(data, figure_data_dict, "Acortical A",
                                 config.ACORTICAL_A_EXAMPLE_ID)
    segment = sess.slice(*config.ACORTICAL_A_SEGMENT_BOUTS)  # matches plot_ac_rapid.py
    cfg = VideoConfig(speed=8.0, draw_traj_inset=True, inset_type="tile_distance",
                      inset_frac=TILE_INSET_FRAC, inset_corner="bl",
                      show_turn_error_rate=True, turn_error_traverses_only=True,
                      show_duration=True, draw_keypoints=True,
                      context_session=sess)  # true session-time origin + traverse numbering
    generate_segment_video(segment, data, out_dir, input_video_dir, preprocessing_path,
                           config=cfg, processing_metadata_filename=acortical_processing_metadata_filename)

    print(f"Supp. Video 5 written to {out_dir}")


def supp_video_6(data, figure_data_dict, out_root):
    """Generate Supplementary Video 6: late acortical traverses + wildtype reference (4x).

    Renders, individually (no concat), the acortical example animal's 10th outbound
    and 10th homebound traverses (traverse_idx 18, 19) and the wildtype reference
    mouse's 10th outbound and 10th homebound (config.AC_RAPID_REF_TRAVERSE_INDICES,
    also traverse_idx 18, 19) -- the same traverses drawn in plot_ac_rapid.py's
    Fig. 4D panels, so each clip pairs the two genotypes at the same round trip.
    Each has a growing tile-distance-to-reward inset colored to match the figure
    (acortical: late viridis; wildtype: the Dark2 reference pink).

    The reference used to be a sibling control mouse. fig:ac_rapid dropped its n=2
    Mask-A control cohort, so panel D now draws the fig:first_mask wildtype example
    (config.MASK_A_EXAMPLE_ID) instead. Only the source session changed: the pink is
    still config.EXAMPLE_PALETTE_DARK2[0], the same colour the panel always used.
    Note the reference animal is BL6J, so its clips resolve through the *wildtype*
    processing metadata, not the acortical one.
    """
    import matplotlib.pyplot as plt

    out_dir = os.path.join(out_root, "supp_video_6")
    os.makedirs(out_dir, exist_ok=True)

    _ac_nn, ac_session = _example_session(data, figure_data_dict, "Acortical A",
                                          config.ACORTICAL_A_EXAMPLE_ID)
    _wt_nn, wt_session = _example_session(data, figure_data_dict, "Mask A",
                                          config.MASK_A_EXAMPLE_ID)
    ac_traverses = ac_session.filter("traverse")      # matches plot_ac_rapid.py's traverse panel
    wt_traverses = wt_session.filter("traverse")      # the wildtype reference drawn over it

    # colors mirror plot_ac_rapid.py: the last acortical round trip uses viridis((N-1)/N), and
    # the reference line uses config.AC_RAPID_REF_DARK2 -- entry 0 of the shared example
    # palette (pink). Taken from config rather than from plot_ac_rapid.py because that script
    # renders a figure on import (flat top-level plot-script style).
    ac_color = plt.cm.viridis((config.AC_RAPID_N_ROUND_TRIPS - 1)
                              / config.AC_RAPID_N_ROUND_TRIPS)[:3]
    wt_color = plt.cm.Dark2(config.AC_RAPID_REF_DARK2)[:3]

    # (bout, line color, processing CSV): the acortical example's last drawn round trip and
    # the wildtype reference's matching one, both from config so the clips track the panel.
    ac_out, ac_home = (2 * config.AC_RAPID_N_ROUND_TRIPS - 2,
                       2 * config.AC_RAPID_N_ROUND_TRIPS - 1)
    wt_out, wt_home = config.AC_RAPID_REF_TRAVERSE_INDICES
    jobs = [
        (ac_traverses[ac_out], ac_color, acortical_processing_metadata_filename),
        (ac_traverses[ac_home], ac_color, acortical_processing_metadata_filename),
        (wt_traverses[wt_out], wt_color, mask_d_processing_metadata_filename),
        (wt_traverses[wt_home], wt_color, mask_d_processing_metadata_filename),
    ]
    for bout, color, pmf in jobs:
        cfg = VideoConfig(speed=4.0, concatenate=False, draw_traj_inset=True, inset_type="tile_seq",
                          inset_frac=TILE_INSET_FRAC, inset_corner="bl",
                          inset_line_color=color, inset_marker_color=HEAD_MARKER_RGB,
                          show_turn_error_rate=True, show_duration=True, draw_keypoints=True)
        generate_videos([bout], data, out_dir, input_video_dir, preprocessing_path,
                        config=cfg, processing_metadata_filename=pmf,
                        crop_offsets=CROP_OFFSET_OVERRIDES)
    print(f"Supp. Video 6 written to {out_dir}")


def run_all_parallel(video_indices=VIDEO_INDICES):
    """Generate the given videos concurrently, one subprocess per video.

    Each subprocess re-invokes this script with ``-vi N`` (loading its own data),
    so the videos render in true parallel. Per-video output is redirected to
    ``<output_video_dir>/supp_video_<N>.log``. Returns a non-zero exit if any
    subprocess failed.
    """
    os.makedirs(output_video_dir, exist_ok=True)
    procs = {}
    logfiles = {}
    for vi in video_indices:
        log_path = os.path.join(output_video_dir, f"supp_video_{vi}.log")
        logf = open(log_path, "w")
        logfiles[vi] = logf
        cmd = [sys.executable, os.path.abspath(__file__), "-vi", str(vi)]
        # inherit the parent env (PYTHONPATH); the script also fixes sys.path itself.
        procs[vi] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        print(f"[video {vi}] started (pid {procs[vi].pid}) -> {log_path}")

    results = {}
    for vi, p in procs.items():
        results[vi] = p.wait()
        logfiles[vi].close()
        print(f"[video {vi}] finished (exit {results[vi]})")

    failed = [vi for vi, rc in results.items() if rc != 0]
    if failed:
        print(f"FAILED videos: {failed} (see supp_video_<N>.log)")
        return 1
    print(f"All {len(video_indices)} videos generated in {output_video_dir}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Generate supplementary annotated video clips.")
    parser.add_argument("-vi", "--video_index", type=int, choices=[1, 2, 3, 4, 5, 6], default=None,
                        help="Which supplementary video to generate (1-6). Omit to generate all "
                             "sequentially in this process.")
    parser.add_argument("-a", "--all", action="store_true",
                        help="Generate all videos concurrently, one subprocess per video.")
    args = parser.parse_args()

    if args.all:
        sys.exit(run_all_parallel())

    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    figure_data_dict = utils.load_all_figure_data(config.SAVE_DIR)

    nn, traj = _example_trajectory(data, figure_data_dict)
    print(f"Example animal: {nn}")

    vi = args.video_index
    if vi in (1, None):
        supp_video_1(data, traj, output_video_dir)
    if vi in (2, None):
        supp_video_2(data, traj, output_video_dir)
    if vi in (3, None):
        supp_video_3(data, figure_data_dict, output_video_dir)
    if vi in (4, None):
        supp_video_4(data, figure_data_dict, output_video_dir)
    if vi in (5, None):
        supp_video_5(data, figure_data_dict, output_video_dir)
    if vi in (6, None):
        supp_video_6(data, figure_data_dict, output_video_dir)


if __name__ == "__main__":
    main()



