"""Assemble the per-clip supplementary videos into final, titled supplementary videos.

MANUSCRIPT PREPARATION ONLY -- NOT FOR PUBLIC USE. Like
``generate_supplementary_video_clips.py``, this tooling exists solely to produce
the manuscript's supplementary videos. It is NOT part of the reproducible figure
pipeline, is excluded from the tests / reproducibility guarantees, and CANNOT be
run from a released checkout: it consumes the per-clip ``.mp4`` files that
``generate_supplementary_video_clips.py`` writes under ``output_video_dir`` (a
local, machine-specific directory of raw-derived clips that are not committed or
distributed with this repository).

For each of the six supplementary videos it builds a single ``.mp4`` that opens
with a **title card** and separates its sub-clips with short **section-header
cards**:

- Cards are rendered with matplotlib (``Figure`` -> RGBA -> BGR) and written to
  H.264 via the same ffmpeg raw-frame writer the clip generator uses
  (``generate_annotated_videos._open_writer``).
- Concatenation is robust across clips of differing resolution (Videos 3 and 6
  mix animals / rooms): every clip and card is first re-encoded through an
  identical normalize pass (letterbox-scale + pad to one common even resolution,
  30 fps, yuv420p, libx264), after which an ``ffmpeg -f concat -c copy`` join is
  safe.

This file owns all **local, machine-specific paths** (``output_video_dir``) and
the **per-video assembly spec** (title text, section headers, clip order). The
path-free helpers above the driver line do the actual work and take only paths /
arrays / a ``VideoConfig``.

Usage::

    conda activate m_maze
    cd scripts/video
    PYTHONPATH=../..:/home/jieyu/Documents python assemble_supplementary_videos.py [-vi {1..6} | --all]

``-vi N`` assembles one video; omitting it assembles all six sequentially in this
process; ``--all`` assembles all six concurrently, one subprocess per video
(faster). Each final file is written as
``<output_video_dir>/supp_video_<N>_final.mp4``.
"""

import os
import re
import sys
import glob
import argparse
import subprocess
import tempfile

import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Reuse the clip generator's ffmpeg raw-frame writer and its VideoConfig (for the
# shared H.264 crf), so cards encode identically to the produced clips.
from generate_annotated_videos import VideoConfig, _open_writer  # noqa: E402

# All supplementary-video indices.
VIDEO_INDICES = (1, 2, 3, 4, 5, 6)

# Recording / output frame rate (matches data.FPS used by the clip generator).
FPS = 30

# Card / still durations (seconds).
TITLE_CARD_S = 4.0
SECTION_CARD_S = 2.0
IMAGE_STILL_S = 2.0

# Fallback target resolution if a video has no video-clip segments to size from.
DEFAULT_RESOLUTION = (1280, 720)


# --- Path-free helpers -----------------------------------------------------
def _probe_wh(path):
    """Return the ``(width, height)`` in pixels of a video file's first video stream.

    Parameters
    ----------
    path : str
        Path to a video file (an assembled sub-clip source).

    Returns
    -------
    (int, int)
        ``(width, height)`` in pixels.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    RuntimeError
        If ffprobe cannot read the stream -- typically a truncated / still-being-
        written clip (no moov atom yet) or a corrupt file. The message names the
        offending path so a partially generated clip is obvious.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"clip not found: {path}")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(
            f"ffprobe could not read {path} (truncated / still being generated / "
            f"corrupt?): {result.stderr.strip()}"
        )
    w, h = (int(x) for x in result.stdout.strip().split("x"))
    return w, h


def _target_resolution(segments):
    """Common even ``(W, H)`` for a segment list: per-axis max over video clips.

    Only ``("clip", path)`` segments size the output — illustration stills are
    excluded so a 1920x1080 slide does not blow up the frame and shrink the
    behavioral clips (the cropped stills are scaled down into this target instead).
    Taking the max preserves the sharpest clip; even dims satisfy libx264 /
    yuv420p. Falls back to ``DEFAULT_RESOLUTION`` if there are no clip segments.
    """
    dims = [_probe_wh(path) for kind, path in segments if kind == "clip"]
    if not dims:
        w, h = DEFAULT_RESOLUTION
        return w + (w & 1), h + (h & 1)
    w = max(d[0] for d in dims)
    h = max(d[1] for d in dims)
    return w + (w & 1), h + (h & 1)


def _detect_crop(image_path):
    """Detect the non-black content crop of a still via ffmpeg ``cropdetect``.

    Runs cropdetect on a *looped* input (a single still frame yields no detection)
    and returns the last ``crop=W:H:X:Y`` string, e.g. ``crop=1344:1080:288:0`` for
    the pillarboxed illustration slides. Returns ``None`` if nothing is detected
    (caller then skips cropping).
    """
    out = subprocess.run(
        ["ffmpeg", "-loop", "1", "-t", "0.5", "-i", image_path,
         "-vf", "cropdetect=24:2:0", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    matches = re.findall(r"crop=\d+:\d+:\d+:\d+", out)
    return matches[-1] if matches else None


def _render_card_bgr(text_lines, w, h, *, bg_color="black", text_color="white", dpi=100,
                     width_frac=0.9):
    """Render centered multi-line card text to a single BGR uint8 array.

    ``text_lines`` is a list of ``(text, fontsize)`` tuples, drawn centered and
    vertically distributed on a solid ``bg_color`` background. Mirrors the inset
    renderers' ``Figure`` -> ``buffer_rgba`` -> ``cvtColor`` pattern. The returned
    array may differ from ``(h, w)`` by a pixel due to dpi rounding; callers use
    its actual shape.

    Any line whose rendered width would exceed ``width_frac`` of the card width is
    auto-shrunk to fit on a single line. The cards are sized to the (often small,
    ~789 px) maze-clip resolution, so a fixed font size otherwise clips longer
    titles/section headers at the frame edges; shrinking keeps every line fully
    on-card and centered instead of relying on matplotlib's fragile ``wrap``.
    """
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor(bg_color)

    n = len(text_lines)
    ys = [0.5] if n == 1 else np.linspace(0.62, 0.38, n)
    artists = [fig.text(0.5, y, text, ha="center", va="center",
                        color=text_color, fontsize=fontsize)
               for (text, fontsize), y in zip(text_lines, ys)]

    # Measure each line and shrink any that would overrun the safe width margin,
    # so long titles fit on one line rather than clipping at the card edges.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_width_px = width_frac * fig.bbox.width
    shrunk = False
    for artist, (_text, fontsize) in zip(artists, text_lines):
        bbox = artist.get_window_extent(renderer)
        if bbox.width > max_width_px:
            artist.set_fontsize(fontsize * max_width_px / bbox.width)
            shrunk = True
    if shrunk:
        fig.canvas.draw()

    buf = np.asarray(fig.canvas.buffer_rgba())
    return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


def make_card(text_lines, w, h, fps, duration_s, out_file, config, **card_kwargs):
    """Write a solid-background title/section card as an mp4 via ``_open_writer``.

    Renders one BGR frame, then pipes it ``round(duration_s * fps)`` times to the
    ffmpeg writer. Uses the rendered array's actual dimensions (dpi rounding may
    differ from ``w x h``); the normalize pass later brings it to the exact target.
    """
    frame = np.ascontiguousarray(_render_card_bgr(text_lines, w, h, **card_kwargs))
    fh, fw = frame.shape[:2]
    ffmpeg = _open_writer(out_file, fw, fh, fps, config)
    payload = frame.tobytes()
    for _ in range(int(round(duration_s * fps))):
        ffmpeg.stdin.write(payload)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    return out_file


def _normalize(in_path, out_path, w, h, crf, fps=FPS):
    """Re-encode ``in_path`` to exactly ``w x h`` (letterboxed), 30 fps, yuv420p.

    Pins codec / SAR / pixel format / frame rate identically across every clip and
    card so the downstream ``-c copy`` concat is safe. ``setsar=1`` is required or
    the concat trips on mismatched sample aspect ratios; ``-an`` guards against any
    stray audio stream (inputs are video-only).
    """
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={fps},format=yuv420p"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-vf", vf, "-an",
         "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", out_path],
        check=True,
    )
    return out_path


def _normalize_image(image_path, out_path, w, h, crop, duration_s, crf, fps=FPS):
    """Turn a still image into a normalized clip: optional crop, then letterbox.

    Single ffmpeg pass: loop the still for ``duration_s`` and run the same
    scale/pad/setsar/fps/format chain as ``_normalize`` (prefixed with a ``crop``
    if ``crop`` is given, e.g. to strip black pillarbox bars), so the output is
    byte-compatible with the normalized clips and cards for ``-c copy`` concat.
    """
    chain = [] if crop is None else [crop]
    chain += [
        f"scale={w}:{h}:force_original_aspect_ratio=decrease",
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1", f"fps={fps}", "format=yuv420p",
    ]
    subprocess.run(
        ["ffmpeg", "-y", "-loop", "1", "-t", f"{duration_s}", "-i", image_path,
         "-vf", ",".join(chain), "-an",
         "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", out_path],
        check=True,
    )
    return out_path


def _concat_copy(norm_paths, out_path, work_dir):
    """Concatenate identically-normalized clips with stream copy (no re-encode)."""
    list_path = os.path.join(work_dir, "concat_list.txt")
    with open(list_path, "w") as f:
        for p in norm_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
         "-c", "copy", "-movflags", "+faststart", out_path],
        check=True,
    )
    return out_path


# Font sizes for card text.
TITLE_FONTSIZE = 46
SUBTITLE_FONTSIZE = 30
SECTION_FONTSIZE = 34


def assemble(segments, out_path, *, work_dir, config, fps=FPS,
             title_s=TITLE_CARD_S, section_s=SECTION_CARD_S, image_s=IMAGE_STILL_S):
    """Assemble one supplementary video from an ordered segment list.

    Each segment is a ``(kind, payload)`` tuple:

    - ``("title", (line1, line2, ...))`` -- title card (``title_s`` seconds); the
      first line is drawn large, the rest as subtitle-sized lines.
    - ``("section", text)`` -- section-header card (``section_s`` seconds);
      ``text`` may be a string (one line) or a sequence of strings (explicit
      line breaks).
    - ``("image", path)`` -- still image (``image_s`` seconds), black edges
      auto-cropped, scaled to the target frame.
    - ``("clip", path)`` -- an existing video clip, used as-is.

    Every segment is rendered/re-encoded to one common resolution (max over the
    ``clip`` segments), 30 fps, yuv420p, libx264, so the final ``-c copy`` concat
    is safe regardless of the sources' original sizes / pixel formats.
    """
    w, h = _target_resolution(segments)
    print(f"  target resolution {w}x{h}; {len(segments)} segment(s)")

    norm_paths = []
    for i, (kind, payload) in enumerate(segments):
        norm = os.path.join(work_dir, f"norm_{i:03d}.mp4")
        if kind in ("title", "section"):
            if kind == "title":
                lines = [(payload[0], TITLE_FONTSIZE)]
                lines += [(t, SUBTITLE_FONTSIZE) for t in payload[1:]]
                dur = title_s
            else:
                # A section payload may be a str (one line) or a sequence of
                # strings (explicit line breaks, to control wrapping).
                texts = [payload] if isinstance(payload, str) else list(payload)
                lines = [(t, SECTION_FONTSIZE) for t in texts]
                dur = section_s
            raw = os.path.join(work_dir, f"raw_{i:03d}.mp4")
            make_card(lines, w, h, fps, dur, raw, config)
            _normalize(raw, norm, w, h, config.crf, fps)
        elif kind == "image":
            crop = _detect_crop(payload)
            _normalize_image(payload, norm, w, h, crop, image_s, config.crf, fps)
        elif kind == "clip":
            _normalize(payload, norm, w, h, config.crf, fps)
        else:
            raise ValueError(f"unknown segment kind: {kind!r}")
        norm_paths.append(norm)
        print(f"    [{i:02d}] {kind}")

    _concat_copy(norm_paths, out_path, work_dir)
    print(f"  wrote {out_path}")
    return out_path


# --- Driver (local paths + per-video spec) ---------------------------------
# Directory holding the per-clip subdirs produced by
# generate_supplementary_video_clips.py (edit for your machine).
output_video_dir = "/home/jieyu/Videos/supplementary_clips"


def _vpath(vi, *parts):
    """Path under the supp_video_<vi> subdir."""
    return os.path.join(output_video_dir, f"supp_video_{vi}", *parts)


def _segments_supp_video_1():
    """Video 1 storyboard: title, maze-setup stills, mask-change clip, Mask-O traverses.

    Illustration stills (``maze_illustration/*.jpeg``) are 1920x1080 slides with
    black pillarbox bars; the ``image`` segments auto-crop them and scale to the
    behavioral-clip frame. ``trimmed.mov`` is the hand-trimmed mask-change example
    (re-encoded to mp4/yuv420p by the normalize pass).
    """
    images = sorted(glob.glob(_vpath(1, "maze_illustration", "maze_illustration.*.jpeg")))
    if not images:
        raise RuntimeError(f"Video 1: no illustration slides under {_vpath(1, 'maze_illustration')}")

    segments = [
        ("title", ("Supplementary Video 1", "Manhattan Maze Experiment Setup")),
        ("section", "Maze setup"),
    ]
    segments += [("image", p) for p in images]
    segments += [
        ("section", ("Change masks", "(Example: Mask O → Mask A)")),
        ("clip", _vpath(1, "trimmed.mov")),
        ("section", "Alternating between water ports in the Mask O maze"),
        ("section", "Outbound (to O)"),
        ("clip", _vpath(1, "D3_a1_0_170_H-O.mp4")),
        ("section", "Homebound (to H)"),
        ("clip", _vpath(1, "D3_a1_0_171_O-H.mp4")),
    ]
    return segments


def _segments_supp_video_2():
    """Video 2 storyboard: title, then the continuous Mask A example segment (Fig. 1E)."""
    return [
        ("title", ("Supplementary Video 2", "First bouts in the Mask A maze (Fig. 1E)")),
        ("clip", _vpath(2, "H2_a1_1_segment_427129_467774.mp4")),
    ]


def _segments_supp_video_3():
    """Video 3 storyboard: overnight memory in Mask A (Fig. 2C).

    Three outbound (H-O) then three homebound (O-H) traverses, each with a section
    header: Day-1 early, Day-1 late, and Day 2.1.

    The Day-1 "late" pair is traverse #19/#20 (traverse_idx 18/19), matching
    config.EXAMPLE_TRAVERSE_INDICES -- the round-trip-10 convention shared with the
    fig:first_mask and fig:maskd example strips and with fig:ac_rapid panel D. It was
    #21/#22 (bouts 164/167) before that unification; those clips are retired under
    supp_video_3/superseded_traverse_21_22/.
    """
    return [
        ("title", ("Supplementary Video 3", "Overnight memory in the Mask A maze (Fig. 2C)")),
        ("section", ("Day 1 1st traverse", "(outbound)")),
        ("clip", _vpath(3, "E2_a1_1_008_H-O.mp4")),
        ("section", ("Day 1 19th traverse", "(outbound)")),
        ("clip", _vpath(3, "E2_a1_1_155_H-O.mp4")),
        ("section", ("Day 2.1 1st traverse", "(outbound)")),
        ("clip", _vpath(3, "E2_t1_0_004_H-O.mp4")),
        ("section", ("Day 1 2nd traverse", "(homebound)")),
        ("clip", _vpath(3, "E2_a1_1_014_O-H.mp4")),
        ("section", ("Day 1 20th traverse", "(homebound)")),
        ("clip", _vpath(3, "E2_a1_1_158_O-H.mp4")),
        ("section", ("Day 2.1 2nd traverse", "(homebound)")),
        ("clip", _vpath(3, "E2_t1_0_006_O-H.mp4")),
    ]


def _segments_supp_video_4():
    """Video 4 storyboard: title, then the continuous late Mask D span (Fig. S4H)."""
    return [
        ("title", ("Supplementary Video 4", "Late bouts in the Mask D maze (Fig. S4H)")),
        ("clip", _vpath(4, "T3_a1_1_segment_949507_982749.mp4")),
    ]


def _segments_supp_video_5():
    """Video 5 storyboard: title, then the acortical-mouse learning segment (Fig. 4B)."""
    return [
        ("title", ("Supplementary Video 5",
                   "Acortical mouse learning Mask A", "(Fig. 4B)")),
        ("clip", _vpath(5, "655_a1_1_segment_468378_592444.mp4")),
    ]


def _segments_supp_video_6():
    """Video 6 storyboard: acortical vs wildtype late bouts in Mask A (Fig. 4D).

    Acortical (655_a1) and wildtype-reference (H2_a1) mouse traverses, paired
    outbound then homebound, each with a two-line section header. The reference used
    to be the control mouse 721_a1; fig:ac_rapid dropped its n=2 Mask-A control cohort,
    so panel D -- and now this video -- shows the fig:first_mask wildtype example
    instead. Clip resolutions still differ between the two mice and letterbox into the
    common frame. The retired 721_a1 clips live under
    supp_video_6/superseded_control_721_a1/.

    Both mice are shown at the SAME point in their own traverse sequences -- their
    10th outbound and 10th homebound traverse (traverse_idx 18, 19 for each), which
    is the matched pair plot_ac_rapid.py draws in Fig. 4D. The section cards can
    therefore share one traverse number (#19 outbound, #20 homebound); an earlier
    cut paired the acortical's #19/#20 against the control's #9/#10, which compared
    the two mice at different amounts of experience.
    """
    return [
        ("title", ("Supplementary Video 6",
                   "Acortical and wildtype mouse", "late traverses in the Mask A maze (Fig. 4D)")),
        ("section", ("Acortical mouse Traverse #19", "(10th outbound)")),
        ("clip", _vpath(6, "655_a1_1_428_H-O.mp4")),
        ("section", ("Wildtype mouse Traverse #19", "(10th outbound)")),
        ("clip", _vpath(6, "H2_a1_1_199_H-O.mp4")),
        ("section", ("Acortical mouse Traverse #20", "(10th homebound)")),
        ("clip", _vpath(6, "655_a1_1_439_O-H.mp4")),
        ("section", ("Wildtype mouse Traverse #20", "(10th homebound)")),
        ("clip", _vpath(6, "H2_a1_1_202_O-H.mp4")),
    ]


# Bespoke per-video storyboards (explicit segment lists), one per supplementary video.
BESPOKE_SEGMENTS = {
    1: _segments_supp_video_1,
    2: _segments_supp_video_2,
    3: _segments_supp_video_3,
    4: _segments_supp_video_4,
    5: _segments_supp_video_5,
    6: _segments_supp_video_6,
}


def build_segments(vi):
    """Return the ordered segment list for supplementary video ``vi``."""
    return BESPOKE_SEGMENTS[vi]()


def assemble_video(vi, config, work_dir):
    """Assemble supplementary video ``vi`` into output_video_dir."""
    segments = build_segments(vi)
    out_path = os.path.join(output_video_dir, f"supp_video_{vi}_final.mp4")
    print(f"[video {vi}] assembling -> {out_path}")
    return assemble(segments, out_path, work_dir=work_dir, config=config)


def run_all_parallel(video_indices=VIDEO_INDICES):
    """Assemble the given videos concurrently, one subprocess per video.

    Each subprocess re-invokes this script with ``-vi N`` (its own work dir), so the
    videos assemble in true parallel. Per-video output is redirected to
    ``<output_video_dir>/supp_video_<N>_assemble.log``. Returns a non-zero exit if
    any subprocess failed.
    """
    os.makedirs(output_video_dir, exist_ok=True)
    procs, logfiles = {}, {}
    for vi in video_indices:
        log_path = os.path.join(output_video_dir, f"supp_video_{vi}_assemble.log")
        logfiles[vi] = open(log_path, "w")
        cmd = [sys.executable, os.path.abspath(__file__), "-vi", str(vi)]
        # inherit the parent env (PYTHONPATH); the script's own dir is on sys.path[0].
        procs[vi] = subprocess.Popen(cmd, stdout=logfiles[vi], stderr=subprocess.STDOUT)
        print(f"[video {vi}] started (pid {procs[vi].pid}) -> {log_path}")

    results = {}
    for vi, p in procs.items():
        results[vi] = p.wait()
        logfiles[vi].close()
        print(f"[video {vi}] finished (exit {results[vi]})")

    failed = [vi for vi, rc in results.items() if rc != 0]
    if failed:
        print(f"FAILED videos: {failed} (see supp_video_<N>_assemble.log)")
        return 1
    print(f"All {len(video_indices)} videos assembled in {output_video_dir}")
    return 0


def main():
    """Parse CLI arguments and assemble the requested supplementary video(s).

    With ``--all``, assembles all six concurrently (one subprocess per video) and
    exits with that run's status. Otherwise assembles the ``-vi N`` video, or all
    six sequentially in this process when ``-vi`` is omitted.
    """
    parser = argparse.ArgumentParser(description="Assemble final supplementary videos "
                                                 "(title + section cards + clips).")
    parser.add_argument("-vi", "--video_index", type=int, choices=list(VIDEO_INDICES),
                        default=None,
                        help="Which supplementary video to assemble (1-6). Omit to "
                             "assemble all sequentially in this process.")
    parser.add_argument("-a", "--all", action="store_true",
                        help="Assemble all videos concurrently, one subprocess per video.")
    args = parser.parse_args()

    if args.all:
        sys.exit(run_all_parallel())

    config = VideoConfig()  # only crf is used here
    indices = (args.video_index,) if args.video_index else VIDEO_INDICES

    work_dir = tempfile.mkdtemp(prefix="supp_assemble_")
    print(f"Working directory (intermediate clips): {work_dir}")
    for vi in indices:
        assemble_video(vi, config, work_dir)


if __name__ == "__main__":
    main()
