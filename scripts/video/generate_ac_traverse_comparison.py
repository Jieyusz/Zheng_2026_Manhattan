"""Render a short first-vs-late traverse comparison clip for the acortical example mouse.

Contrasts the acortical example animal's **first** Mask A traverse (traverse_idx 0,
the traverse that opens Supp. Video 5's continuous segment) with its **19th**
(traverse_idx 18, the traverse that opens Supp. Video 6) -- the single-animal
illustration of rapid learning without cortex. Both are rendered individually in
matched style at one matched speed, each preceded by a very short card naming the
traverse and its published duration.

The two traverses already appear in the supplementary videos, but in mismatched
form: #1 only inside v5's 8x *continuous segment* (scrolling tile-distance inset)
and #19 as a standalone 4x clip (growing tile-seq inset). Playing those back to
back would confound the comparison with two rendering differences, so this script
re-renders both rather than trimming the existing clips.

Unlike the two-stage supplementary pipeline (render, then hand-transcribe the
generated clip filenames into an assembly storyboard), this script does both
stages in one run: the storyboard is built from what was actually rendered, so
the clip paths and the card text cannot drift from the selection.

Outputs, under ``generate_supplementary_video_clips.output_video_dir``:

- ``ac_traverse_1_vs_19/<nickname>_<session>_<bout>_<type>.mp4`` -- the two
  per-traverse source clips
- ``ac_traverse_1_vs_19.mp4`` -- the final assembled clip

Requires the raw video + preprocessing tree (see
``generate_supplementary_video_clips`` for those paths), so it only runs on a
machine holding the raw recordings.
"""

import os
import sys
import tempfile

# This script deliberately owns **no** filesystem paths. The supplementary-video
# driver next to it is the single place holding this machine's raw-video,
# preprocessing and output locations, so we import it and reuse those (importing
# it also puts the repo / manhattan_g1 on sys.path).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_supplementary_video_clips as gsvc  # noqa: E402  (paths + example resolution)
import assemble_supplementary_videos as asv  # noqa: E402  (card rendering + concat)
import config  # noqa: E402  (scripts/config.py -- shared paths & DataLoader kwargs)
import manhattan_maze as mm  # noqa: E402
from manhattan_maze import utils  # noqa: E402
from generate_annotated_videos import VideoConfig, generate_videos  # noqa: E402

# --- Selection -------------------------------------------------------------
# 0-based traverse indices into session.filter("traverse") of the acortical
# example session (config.ACORTICAL_A_EXAMPLE_ID -> 655_a1, session 1). 0 is its
# first Mask A traverse; 18 is the 19th, the late traverse Supp. Video 6 opens
# with (that video pins the same literal, see gsvc.supp_video_6).
TRAVERSE_IDX = (0, 18)

# --- Presentation ----------------------------------------------------------
# One matched speed for both traverses, so the ~29x difference in how long the
# mouse took reads directly as a difference in how long its clip runs. At 16x the
# first traverse (1082 s of wall-clock scanning) plays in ~68 s and the 19th
# (34 s) in ~2 s. Speed-up is frame skipping, so a single integer factor applies
# cleanly to both.
SPEED = 16.0
# Shorter than asv.SECTION_CARD_S (2.0): the cards only have to introduce the
# traverse, and the whole point of the clip is to be short.
CARD_S = 1.5
CLIP_SUBDIR = "ac_traverse_1_vs_19"

# figure_data family of the example session (see gsvc._example_session).
EXAMPLE_FAMILY = "Acortical A"
# The clip opens on the first traverse, so its card carries the full context --
# cohort and mask -- while later cards only need the traverse number. Stated
# rather than derived from the session because this script targets exactly one
# example family, named just above.
OPENING_CARD_HEADLINE = ("Acortical mouse", "First traverse - Mask A")


def render_clips(data, figure_data_dict, out_root):
    """Render the selected traverses individually, in matched style, at ``SPEED``.

    Parameters
    ----------
    data : mm.DataLoader
    figure_data_dict : dict
        Loaded ``data/figure_data`` tables; supplies the example session identity.
    out_root : str
        Directory holding the per-clip subdirs (the supplementary-clips dir).

    Returns
    -------
    list of (str, tuple of str, float)
        ``(clip_path, card_headline_lines, duration_s)`` in render order.
    """
    import matplotlib.pyplot as plt

    out_dir = os.path.join(out_root, CLIP_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    nickname, session = gsvc._example_session(data, figure_data_dict, EXAMPLE_FAMILY,
                                              config.ACORTICAL_A_EXAMPLE_ID)
    traverses = session.filter("traverse")
    print(f"Example acortical animal: {nickname} session {session.idx} "
          f"({len(traverses)} traverses)")

    rendered = []
    for traverse_idx in TRAVERSE_IDX:
        bout = traverses[traverse_idx]
        # plot_ac_rapid.py's Fig. 4D panels draw traverse pair k in viridis(k/10),
        # with the outbound/homebound pair at traverse_idx k*2+i -- so reusing
        # k = traverse_idx // 2 gives each clip's inset the same colour its curve
        # has in the figure (early = dark purple, late = yellow-green).
        color = plt.cm.viridis((traverse_idx // 2) / 10)[:3]
        # Matches gsvc.supp_video_6's per-traverse config apart from speed and
        # colour. context_session is left at None on purpose: for a single-bout
        # render the bout's own session supplies the true "Traverse #N" label.
        cfg = VideoConfig(speed=SPEED, concatenate=False, draw_traj_inset=True,
                          inset_type="tile_seq", inset_frac=gsvc.TILE_INSET_FRAC,
                          inset_corner="bl", inset_line_color=color,
                          inset_marker_color=gsvc.HEAD_MARKER_RGB,
                          show_turn_error_rate=True, show_duration=True,
                          draw_keypoints=True)
        written = generate_videos(
            [bout], data, out_dir, gsvc.input_video_dir, gsvc.preprocessing_path,
            config=cfg,
            processing_metadata_filename=gsvc.acortical_processing_metadata_filename)
        headline = (OPENING_CARD_HEADLINE if traverse_idx == TRAVERSE_IDX[0]
                    else (f"Traverse #{utils.to_traverse_number(traverse_idx)}",))
        # The sleep-thresholded (published) duration, i.e. the same quantity the
        # renderer burns into the frame as "Traverse duration", so the card and
        # the footage cannot disagree.
        rendered.append((written[0], headline, bout.get_duration_s()))
    return rendered


def build_segments(rendered):
    """Storyboard: a very short card introducing each traverse, then that traverse's clip."""
    segments = []
    for clip_path, headline, duration_s in rendered:
        segments += [("section", (*headline, f"{duration_s:.0f} s")), ("clip", clip_path)]
    return segments


def main():
    """Render both traverses and assemble them, with cards, into one clip."""
    data = mm.DataLoader(config.DATA_DIR, **config.DATALOADER_KWARGS)
    figure_data_dict = utils.load_all_figure_data(config.SAVE_DIR)

    out_root = gsvc.output_video_dir
    rendered = render_clips(data, figure_data_dict, out_root)
    for clip_path, label, duration_s in rendered:
        print(f"  {label}: {duration_s:.2f}s -> {clip_path}")

    out_path = os.path.join(out_root, f"{CLIP_SUBDIR}.mp4")
    work_dir = tempfile.mkdtemp(prefix="ac_traverse_cmp_")
    print(f"Working directory (intermediate clips): {work_dir}")
    asv.assemble(build_segments(rendered), out_path, work_dir=work_dir,
                 config=VideoConfig(), section_s=CARD_S)


if __name__ == "__main__":
    main()
