"""Annotated-video generation library for the Manhattan Maze.

MANUSCRIPT PREPARATION ONLY -- NOT FOR PUBLIC USE. This module backs the
manuscript's supplementary-video tooling; it is not part of the reproducible
figure pipeline and is excluded from the tests / reproducibility guarantees.
Generating any clip requires raw behavioral videos and DeepLabCut tracking that
are not distributed with this repository.

This module is a **library**: it turns ``Bout`` objects (or a whole ``Session``
segment) into annotated video clips (keypoints + hole circles + text metrics +
an optional inset). It contains **no local filesystem paths** (so it is
import-safe), but it is only useful on the acquisition machine where the raw
data lives.

It is *not* meant to be run standalone: generating clips requires local raw
video files, DeepLabCut tracking CSVs and ROI ``.npy`` files that are not part
of the released repository. Drive it from a local driver script (for example
``generate_supplementary_video_clips.py``) that owns those paths and selects the
bouts to render, e.g.::

    from generate_annotated_videos import VideoConfig, generate_videos
    bouts = list(data[nn][session_idx].filter("traverse"))
    generate_videos(bouts, data, output_dir, input_video_dir, preprocessing_path,
                    config=VideoConfig(speed=4, concatenate=False))

Public entry points:
- :func:`generate_videos` / :func:`generate_bout_video` -- one clip per bout.
- :func:`generate_segment_video` -- one continuous clip over a whole Session
  segment, spanning the inter-bout gaps (mouse outside the maze).
- :func:`clip_raw_video` -- an unannotated raw sub-clip by frame range.

Running this file directly only prints a warning and exits.
"""

import sys
import os
import time
import gc
import subprocess
from glob import glob
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm as pb

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ``manhattan_maze`` (utils.make_colorline) and the manhattan_g1 preprocessing
# helper (get_vid_metadata) are imported lazily inside the functions that need
# them, so importing this module never fails on machines that only have the
# analysis package installed.


# --- Configuration ---------------------------------------------------------
@dataclass
class VideoConfig:
    """Presentation and behavior options for annotated-video generation.

    Holds only rendering choices -- **no filesystem paths**. Paths are passed
    explicitly to the public functions by the caller (driver script).
    """

    # --- behavior ---
    speed: float = 1.0                 # playback speed-up factor (e.g. 4 for 4x)
    concatenate: bool = True           # also produce one concatenated video
    draw_traj_inset: bool = True       # draw the inset (type set by inset_type)
    draw_keypoints: bool = True        # draw keypoint dots + hole circles

    # Full parent Session when rendering a *sliced* segment. Session.slice re-bases
    # first_frame to the segment start, so a trimmed segment would otherwise show
    # "Session time" starting at 0 and traverse numbers restarting at #1. Setting
    # this to the un-sliced session makes the displayed session time (origin =
    # its first_frame) and the "Traverse #N" label (its get_traverse_indices)
    # reflect the true position within the full session. None -> use the rendered
    # session itself (correct for whole-session / single-bout videos).
    context_session: object = None

    # --- text metrics (toggle individual lines) ---
    show_duration: bool = True         # show the bout/traverse duration line
    show_turn_error_rate: bool = True  # show the turn-error-rate line
    turn_error_traverses_only: bool = False  # if True, omit turn error on sorties

    # --- inset ---
    inset_type: str = "trajectory"     # "trajectory" (spatial growing path) or
                                       # "tile_distance" (scrolling time series)
    inset_frac: float = 0.28           # inset width as a fraction of frame width
    inset_corner: str = "tr"           # one of "tl", "tr", "bl", "br"
    inset_marker_color: tuple = (1.0, 0.0, 0.0)  # RGB current-position marker in the inset
    inset_line_color: tuple = None     # RGB inset path/curve color (None = default styling)
    tile_distance_window_s: float = 60.0  # scrolling-window width [s] for the
                                          # "tile_distance" inset

    # --- video / drawing ---
    resize_factor: float = 1.5         # downscale factor for the output frame
    likelihood_cutoff: float = 0.4     # min DLC likelihood to draw a keypoint
    last_frame_buffer_s: float = 1.0   # seconds of video kept after bout end
    crf: int = 23                      # libx264 quality (lower = better)

    # --- colors (BGR) ---
    crossed_color: tuple = (0, 255, 0)        # green for crossed holes
    not_crossed_color: tuple = (0, 0, 255)    # red for not-crossed holes
    header_color: tuple = (0, 0, 255)         # session/bout header text
    metric_color: tuple = (255, 0, 0)         # metric text
    hole_radius: int = 20

    # --- text layout ---
    text_increment: int = 30
    # keypoint info: index range into the tracking row, color (BGR), radius
    kp_info: dict = field(default_factory=lambda: {
        "nose": [(1, 4), (80, 80, 255), 4],
        "head": [(10, 13), (255, 153, 51), 5],
        "bodycenter": [(22, 25), (0, 153, 255), 5],
    })


# --- Resources -------------------------------------------------------------
@dataclass
class VideoResources:
    """Per-animal resources reused across all bouts of one nickname."""

    nickname: str
    cap: "cv2.VideoCapture"
    bgs_positions: np.ndarray
    wall_positions: np.ndarray
    x_cropped: int
    y_cropped: int
    text_start: tuple
    w: int
    h: int
    FPS: float

    def release(self):
        """Release the underlying ``cv2.VideoCapture`` (idempotent)."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def resolve_video_path(nickname, input_video_dir, preprocessing_path,
                       processing_metadata_filename="manhattan_metadata-processing.csv"):
    """Resolve the raw video file path for an animal.

    Parameters
    ----------
    nickname : str
        Animal nickname (``bout.trajectory.name`` / ``session.trajectory.name``).
    input_video_dir : str or list of str
        Directory (or directories) containing the raw video files. When a list is
        given, they are searched in order and the first existing match is used.
    preprocessing_path : str
        Root of the manhattan_g1 preprocessing tree (holds the processing
        metadata CSV mapping ``Nickname`` -> ``Video_name``).
    processing_metadata_filename : str
        CSV filename under ``preprocessing_path``.

    Returns
    -------
    str
        Full path to the animal's video file.

    Raises
    ------
    FileNotFoundError
        If the video is not found in any of the given directories.
    """
    processing_mdf = pd.read_csv(f"{preprocessing_path}/{processing_metadata_filename}")
    video_name = processing_mdf[processing_mdf["Nickname"] == nickname]["Video_name"].values[0]
    dirs = [input_video_dir] if isinstance(input_video_dir, (str, os.PathLike)) else list(input_video_dir)
    for d in dirs:
        candidate = os.path.join(d, video_name)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Video '{video_name}' for {nickname} not found in any of: {dirs}")


def load_video_resources(nickname, data, input_video_dir, preprocessing_path,
                         config=None,
                         processing_metadata_filename="manhattan_metadata-processing.csv",
                         crop_offset=None):
    """Open the raw video and load tracking / ROI data for one animal.

    Parameters
    ----------
    nickname : str
        Animal nickname (``bout.trajectory.name``).
    data : mm.DataLoader
        Loaded experiment data; used for the room lookup and FPS.
    input_video_dir : str
        Directory containing the raw video files.
    preprocessing_path : str
        Root of the manhattan_g1 preprocessing tree (holds tracking CSVs, ROIs
        and the processing metadata CSV).
    config : VideoConfig, optional
    processing_metadata_filename : str
        CSV under ``preprocessing_path`` mapping Nickname -> Video_name.
    crop_offset : tuple of (int, int), optional
        ``(x_cropped, y_cropped)`` to add to both the ROI wall positions and the
        DLC keypoints so they land on the full displayed frame. When given, it
        overrides the room-based default below. Use this for recordings whose
        DLC crop origin differs from the per-room constant (e.g. a video whose
        full-frame height forces a smaller ``y`` crop than the room default).

    Returns
    -------
    VideoResources
    """
    config = config or VideoConfig()

    mdf = data.metadata
    room = mdf[mdf["Nickname"] == nickname]["Room"].values[0]

    video_path = resolve_video_path(nickname, input_video_dir, preprocessing_path,
                                    processing_metadata_filename)

    # text start position depends on the room (arena) type
    if "C" in room:
        text_start = (30, 180)
    else:
        text_start = (15, 80)

    # keypoint tracking positions
    bgs_path = glob(f"{preprocessing_path}/preprocessing/data_in/tracking_csv/*{nickname}*.csv")[0]
    bgs_positions = np.genfromtxt(bgs_path, delimiter=",", skip_header=3)

    # wall / ROI positions, with displacement for cropped ROIs
    wall_pos_path = glob(f"{preprocessing_path}/preprocessing/data_in/ROI/*{nickname}*.npy")[0]
    wall_positions = np.load(wall_pos_path, allow_pickle=True)
    if crop_offset is not None:  # per-animal override (crop differs from room default)
        x_cropped, y_cropped = crop_offset
    elif "C_large" in wall_pos_path:
        x_cropped, y_cropped = 360, 145
    elif "E_small" in wall_pos_path:
        x_cropped, y_cropped = 340, 48
    else:
        x_cropped, y_cropped = 0, 0
    wall_positions[0, :] += x_cropped
    wall_positions[1, :] += y_cropped

    cap = cv2.VideoCapture(video_path)
    from manhattan_g1 import utils as g1_utils  # noqa: local preprocessing helper
    _, (frame_width, frame_height), _ = g1_utils.get_vid_metadata(cap)
    w = int(frame_width // config.resize_factor)
    h = int(frame_height // config.resize_factor)

    return VideoResources(
        nickname=nickname, cap=cap, bgs_positions=bgs_positions,
        wall_positions=wall_positions, x_cropped=x_cropped, y_cropped=y_cropped,
        text_start=text_start, w=w, h=h, FPS=data.FPS,
    )


# --- Insets ----------------------------------------------------------------
class _TrajInset:
    """Render a growing spatial trajectory + current-position marker for a bout.

    Draws the maze background once, then per call re-draws the path up to a
    given tile index. Uses ``manhattan_maze.utils.make_colorline`` and
    ``Mask.plot`` so the inset matches the styling of ``Bout.plot`` figures.

    Note: per-frame matplotlib rendering is the slow path here; it is fine for
    QA / supplementary clips. A future optimization could blit only the updated
    artists instead of redrawing the whole canvas.
    """

    def __init__(self, bout, config):
        """
        Set up the static inset (maze background + path coordinates) for a bout.

        Parameters
        ----------
        bout : manhattan_maze.Bout
            Path points are the per-tile cell centres ``get_coords()[:, :2] + 0.5``,
            aligned index-for-index with ``get_frames()`` so a tile index maps
            directly to the path drawn "so far".
        config : VideoConfig
            Reserved for future inset styling options.
        """
        from manhattan_maze import utils as mm_utils
        self._make_colorline = mm_utils.make_colorline

        coords = bout.get_coords()
        # data coordinates match Bout.plot: cell (col, row) -> center (col+.5, row+.5)
        self.pts = coords[:, :2].astype(float) + 0.5

        self.fig = Figure(figsize=(3, 3), dpi=100)
        self.canvas = FigureCanvasAgg(self.fig)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_subplot(111)
        bout.mask.plot(ax=self.ax, color="grey", linewidth=1)
        self.ax.set_aspect("equal", "box")
        self.ax.set_xlim(0, bout.mask.size)
        self.ax.set_ylim(0, bout.mask.size)
        self.fig.tight_layout(pad=0.2)

        self._marker_color = config.inset_marker_color
        self._line = None
        self._recent = None   # thicker overlay for the most-recent few tiles
        self._marker = None

    # Number of most-recent tiles drawn with a thicker line to emphasize the
    # animal's current direction of travel.
    _RECENT_TILES = 3

    def render(self, t_idx):
        """Return a BGR image of the path drawn up to tile ``t_idx``."""
        t_idx = int(min(max(t_idx, 0), len(self.pts) - 1))

        if self._line is not None:
            self._line.remove()
            self._line = None
        k = t_idx + 1
        # Color ramp used by the main path (make_colorline's default for pts[:k]);
        # reused for the thick overlay so recent tiles keep their true path color
        # instead of getting a fresh 0->1 ramp over just the recent segment.
        z = np.linspace(0.0, 1.0, k)
        if k >= 2:
            self._line = self._make_colorline(
                self.pts[:k, 0], self.pts[:k, 1], z=z, ax=self.ax, linewidth=2,
            )

        # overlay the last few tiles with a thicker line (recent path emphasis)
        if self._recent is not None:
            self._recent.remove()
            self._recent = None
        start = max(0, t_idx - (self._RECENT_TILES - 1))
        if k - start >= 2:
            self._recent = self._make_colorline(
                self.pts[start:k, 0], self.pts[start:k, 1], z=z[start:k], ax=self.ax, linewidth=5,
            )

        if self._marker is not None:
            self._marker.remove()
        self._marker = self.ax.scatter(
            [self.pts[t_idx, 0]], [self.pts[t_idx, 1]],
            s=40, color=self._marker_color, zorder=10,
        )

        self.canvas.draw()
        buf = np.asarray(self.canvas.buffer_rgba())
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


class _TileDistanceInset:
    """Scrolling tile-distance-over-time inset for a whole Session segment.

    Renders ``Session.plot_tile_distance_over_time`` once (x = session time in
    **seconds** = ``(frame - session.first_frame) / FPS``; y = graph tile
    distance to the goal). Each ``render(frame)`` slides a fixed-width window so
    it ends at the current video frame's time, with a vertical "now" line at the
    right edge -- future data is off-screen, so the curve appears to grow in as
    the window scrolls. Reusable for any Session (not example-specific).
    """

    def __init__(self, session, config):
        """
        Parameters
        ----------
        session : manhattan_maze.Session
            Segment to plot; provides ``plot_tile_distance_over_time``,
            ``first_frame`` and ``FPS``.
        config : VideoConfig
            Uses ``tile_distance_window_s`` (scrolling-window width [s]).
        """
        from manhattan_maze import plot_utils as mm_plot_utils

        # Session-time origin: the full parent session's first_frame for a sliced
        # segment (so the x-axis reads true session time, not 0 at segment start),
        # else the rendered session's own first_frame.
        self.first_frame = (session.first_frame if config.context_session is None
                            else config.context_session.first_frame)
        self.FPS = session.FPS
        self.window_s = config.tile_distance_window_s

        # Same figure aspect as _TileSeqInset so both time-series insets composite
        # to identical dimensions at a given inset_frac.
        self.fig = Figure(figsize=(5, 3), dpi=100)
        self.canvas = FigureCanvasAgg(self.fig)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_subplot(111)
        # x-origin uses self.first_frame (the context origin) so the plotted curve
        # and the "now" line (x_now, computed from self.first_frame) share one origin.
        session.plot_tile_distance_over_time(ax=self.ax, reference_frame=self.first_frame)
        mm_plot_utils.set_distance_plot_yaxis(self.ax, session.mask)  # Home/…/Out y ticks

        # plot_tile_distance_over_time builds the legend at plot_style.TICK_SIZE
        # (=6), but this raw inset figure uses matplotlib's default tick size
        # (~10), so the legend reads too small -- match it to the tick labels.
        legend = self.ax.get_legend()
        if legend is not None:
            ticklabels = self.ax.get_yticklabels() or self.ax.get_xticklabels()
            try:
                tick_fs = float(ticklabels[0].get_fontsize())
            except (IndexError, TypeError, ValueError):
                tick_fs = 10.0
            for text in legend.get_texts():
                text.set_fontsize(tick_fs)

        self.fig.tight_layout(pad=0.3)
        self._nowline = None

    def render(self, frame):
        """Return a BGR image with the window ending at absolute ``frame``."""
        x_now = (frame - self.first_frame) / self.FPS
        self.ax.set_xlim(x_now - self.window_s, x_now)
        if self._nowline is not None:
            self._nowline.remove()
        self._nowline = self.ax.axvline(x_now, color="red", linewidth=1)

        self.canvas.draw()
        buf = np.asarray(self.canvas.buffer_rgba())
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


class _TileSeqInset:
    """Growing "tile distance vs time-to-reward" inset for a single bout.

    Mirrors ``Bout.plot_tile_seq(inverse=True)``: x = time to reward in seconds
    (``(tile_out_frame - final_out_frame) / FPS``, <= 0), y = graph tile distance
    to the goal. ``render(t_idx)`` reveals the curve up to the current tile so it
    grows as the bout plays, with a marker at the current point.
    """

    def __init__(self, bout, config):
        """Set up the static axes and precompute the (x, y) series for the bout."""
        from manhattan_maze import plot_utils as mm_plot_utils

        dist = bout.get_tile_distance_seq(goal_tile=bout.mask.home_tile)
        out_frames = bout.get_frames()[:, 1].astype(float)
        self.x = (out_frames - out_frames[-1]) / bout.FPS  # time to reward, <= 0
        self.y = np.asarray(dist, dtype=float)

        self.fig = Figure(figsize=(5, 2.4), dpi=100)
        self.canvas = FigureCanvasAgg(self.fig)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_subplot(111)
        mm_plot_utils.set_distance_plot_yaxis(self.ax, bout.mask)
        self.ax.set_xlabel("Time to reward (s)")
        self.ax.set_xlim(self.x.min() * 1.05 if len(self.x) else -1, 0)
        self.fig.tight_layout(pad=0.3)

        self._line_color = config.inset_line_color if config.inset_line_color is not None else "tab:grey"
        self._marker_color = config.inset_marker_color
        self._line = None
        self._marker = None

    def render(self, t_idx):
        """Return a BGR image of the curve revealed up to tile ``t_idx``."""
        t_idx = int(min(max(t_idx, 0), len(self.x) - 1))
        k = t_idx + 1
        if self._line is not None:
            self._line.remove()
        (self._line,) = self.ax.plot(self.x[:k], self.y[:k], color=self._line_color, linewidth=1.5)
        if self._marker is not None:
            self._marker.remove()
        self._marker = self.ax.scatter([self.x[t_idx]], [self.y[t_idx]],
                                       s=30, color=self._marker_color, zorder=10)

        self.canvas.draw()
        buf = np.asarray(self.canvas.buffer_rgba())
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


def _composite_inset(frame, inset_img, config):
    """
    Overwrite one corner of a video frame with an inset image.

    Parameters
    ----------
    frame : np.ndarray
        The output video frame (BGR, already resized to ``w x h``); modified in
        place.
    inset_img : np.ndarray
        The rendered inset (BGR); rescaled to ``config.inset_frac`` of the frame
        width (aspect preserved).
    config : VideoConfig
        Uses ``inset_frac`` and ``inset_corner`` ("tl"/"tr"/"bl"/"br").

    Returns
    -------
    np.ndarray
        ``frame`` with the inset composited in.
    """
    h, w = frame.shape[:2]
    iw = int(w * config.inset_frac)
    ih = int(iw * inset_img.shape[0] / inset_img.shape[1])
    iw = min(iw, w)
    ih = min(ih, h)
    small = cv2.resize(inset_img, (iw, ih))

    corner = config.inset_corner
    y0 = 0 if corner in ("tl", "tr") else h - ih
    x0 = 0 if corner in ("tl", "bl") else w - iw
    frame[y0:y0 + ih, x0:x0 + iw] = small
    return frame


# --- Shared per-frame drawing ----------------------------------------------
def _draw_keypoint_dots(frame, keypoint_data, resources, config):
    """Draw the faint all-keypoint dots + the highlighted keypoints (in place).

    ``keypoint_data`` is one row of the tracking CSV for the current frame;
    each keypoint occupies 3 columns ``(x, y, likelihood)``. Cropped-ROI offsets
    are added. Keypoints below ``config.likelihood_cutoff`` are skipped.
    """
    x_c, y_c = resources.x_cropped, resources.y_cropped
    for kp_idx in range(12):  # faint dots for all keypoints
        x, y, likelihood = keypoint_data[1 + kp_idx * 3:4 + kp_idx * 3]
        x += x_c
        y += y_c
        if likelihood < config.likelihood_cutoff:
            continue
        cv2.circle(frame, (int(x), int(y)), radius=2, color=(204, 255, 255), thickness=-1)
    for _kp, (bgs_idx, color, radius) in config.kp_info.items():  # highlighted keypoints
        x, y, likelihood = keypoint_data[bgs_idx[0]:bgs_idx[1]]
        x += x_c
        y += y_c
        if likelihood < config.likelihood_cutoff:
            continue
        cv2.circle(frame, (int(x), int(y)), radius=radius, color=color, thickness=-1)


def _draw_hole_circles(frame, hole_crossed, mask, resources, config):
    """Draw crossed/not-crossed hole circles (in place) from ``hole_crossed``."""
    wp = resources.wall_positions
    for hole, crossed in hole_crossed.items():
        hole_x, hole_y = hole
        center = (
            int((wp[0, hole_x] + wp[0, hole_x + 1]) / 2),
            int((wp[1, mask.size - hole_y] + wp[1, mask.size - hole_y - 1]) / 2),
        )
        if crossed:
            cv2.circle(frame, center, radius=config.hole_radius,
                       color=config.crossed_color, thickness=2)
        else:
            cv2.circle(frame, center, radius=config.hole_radius,
                       color=config.not_crossed_color, thickness=1)


def _put_text_lines(frame, lines, resources, config):
    """Draw a stacked text panel (in place). ``lines`` = list of (text, color, scale).

    Line 0 is the nickname header (see :func:`_bout_text_lines`); it is drawn one
    increment above ``text_start`` so line 1 (the Session line) sits exactly at
    ``text_start`` and every subsequent line keeps its original position.
    """
    tsx, tsy = resources.text_start
    inc = config.text_increment
    for line_idx, (text, color, scale) in enumerate(lines):
        cv2.putText(frame, text, (tsx, tsy + inc * (line_idx - 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def _speed_text(speed):
    """Format a playback-speed label, e.g. 4.0 -> "4x", 2.5 -> "2.5x"."""
    return f"{int(speed)}x" if speed == int(speed) else f"{speed:g}x"


def _draw_speed_badge(frame, resources, config):
    """Draw a "<n>x" speed badge (in place) when the clip is sped up.

    No-op at 1x. Placed at the bottom-right so it stays visible on every frame --
    including inter-bout gaps -- without colliding with the top-left text panel
    or a top-left / bottom-left inset.
    """
    if not config.speed or config.speed == 1.0:
        return
    text = _speed_text(config.speed)
    (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x = frame.shape[1] - tw - 15
    y = frame.shape[0] - 20
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, config.header_color, 2)


def _update_hole_crossed(hole_crossed, coords, t_idx):
    """Mark a hole crossed when the floor (z) changes without moving (col,row)."""
    x1, y1, z1 = coords[t_idx]
    x0, y0, z0 = coords[t_idx - 1] if t_idx > 0 else coords[t_idx]
    if z1 != z0 and x1 == x0 and y1 == y0:  # hole crossing
        hole_crossed[(x1, y1)] = True


def _bout_context(bout, session, config):
    """
    Precompute the per-bout data reused across that bout's frames.

    Returns
    -------
    dict
        ``frames`` (n_tiles,2 absolute frames), ``tiles``, ``coords``,
        ``bout_idx``, ``label`` (e.g. "H-O #3" for traverses), ``first_frame``,
        and the metric strings ``duration_label``/``duration_str``/``error_str``
        (only computed when the corresponding ``config.show_*`` flag is set).
    """
    from manhattan_maze import utils as mm_utils
    frames = bout.get_frames()
    tiles = bout.get_tiles()
    coords = bout.get_coords()

    # traverse label: "Traverse #n (H-O)" / "Traverse #n (O-H)" where n is the
    # 1-based *chronological* position across all traverses of the session
    # (outbound and homebound share one running sequence: 1, 2, 3, ...). For a
    # sliced segment, number against the full parent session (config.context_session)
    # so n is the true session position, not the segment-relative one; bout.idx is
    # global so traverse_order.index(bout.idx) resolves against either session.
    numbering_session = session if config.context_session is None else config.context_session
    ho_indices, oh_indices = numbering_session.get_traverse_indices()
    if bout.satisfy("traverse"):
        traverse_order = sorted(ho_indices + oh_indices)
        label = f"Traverse #{mm_utils.to_traverse_number(traverse_order.index(bout.idx))} ({bout.bout_type})"
    else:
        label = bout.bout_type

    duration_label = duration_str = error_str = None
    if config.show_duration:
        is_traverse = bout.satisfy("traverse")
        duration_label = "Traverse duration" if is_traverse else "Bout duration"
        duration_str = f"{bout.get_duration_s():.2f}s"  # published sleep-thresholded duration
    if config.show_turn_error_rate and not (config.turn_error_traverses_only and not bout.satisfy("traverse")):
        # Turn error rate is undefined for Mask D (count_error raises ValueError).
        try:
            rate = bout.get_turn_error_rate()  # approach-conditioned default
            error_str = "N/A" if rate is None or np.isnan(rate) else f"{rate:.2f}"
        except ValueError:
            error_str = "N/A"

    return {
        "frames": frames, "tiles": tiles, "coords": coords,
        "bout_idx": bout.idx, "label": label, "first_frame": int(frames[0, 0]),
        "duration_label": duration_label, "duration_str": duration_str,
        "error_str": error_str,
    }


def _bout_text_lines(ctx, session, mask, p_i, FPS, t_idx, config):
    """Build the ordered text-panel lines for a frame inside bout ``ctx``."""
    # Session-time origin: the full parent session's first_frame for a sliced
    # segment (so a trimmed clip reports its true elapsed session time), else the
    # rendered session's own first_frame.
    session_origin = session.first_frame if config.context_session is None else config.context_session.first_frame
    exp_t = time.strftime("%H:%M:%S", time.gmtime(round(int(p_i) / FPS)))
    sess_t = time.strftime("%H:%M:%S", time.gmtime(round((int(p_i) - session_origin) / FPS)))
    bout_t = time.strftime("%H:%M:%S", time.gmtime(round((int(p_i) - ctx["first_frame"]) / FPS)))
    x1, y1, z1 = ctx["coords"][t_idx]
    lines = [
        # Line 0: animal nickname, drawn one increment above text_start so the
        # Session line and everything below keep their original positions.
        (f"{session.name}", config.header_color, 0.9),
        (f"Session {session.idx}: Mask {mask.name}", config.header_color, 0.8),
        (f"Bout {ctx['bout_idx']}: {ctx['label']}", config.header_color, 0.8),
        (f"Experiment time: {exp_t}", config.metric_color, 0.7),
        (f"Session time: {sess_t}", config.metric_color, 0.7),
        (f"Bout time: {bout_t}", config.metric_color, 0.7),
    ]
    if config.show_duration:
        lines.append((f"{ctx['duration_label']}: {ctx['duration_str']}", config.metric_color, 0.7))
    if config.show_turn_error_rate and ctx["error_str"] is not None:
        lines.append((f"Turn error rate: {ctx['error_str']}", config.metric_color, 0.7))
    lines += [
        (f"Tile #{t_idx} location: {ctx['tiles'][t_idx]}", config.metric_color, 0.7),
        (f"Coords: ({x1}, {y1}, {z1})", config.metric_color, 0.7),
    ]
    return lines


def _skip_factor(config):
    """Frame-skip stride for the speed-up: keep every Nth frame, N = round(speed)."""
    return max(1, int(round(config.speed or 1.0)))


def _open_writer(out_file, w, h, out_fps, config):
    """Open an ffmpeg raw-frame writer at ``out_fps``.

    Speed-up = "frame skipping": the caller writes only every Nth frame
    (N = round(speed)) at the normal recording ``out_fps``, so the clip plays
    ~N x faster with ~1/N the frames (much smaller files) rather than keeping all
    frames at a higher fps.
    """
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{out_fps}", "-i", "-", "-an",
        "-vcodec", "libx264", "-crf", str(config.crf), out_file,
    ]
    return subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)


def _make_bout_inset(bout, config):
    """Build the per-bout inset for ``config.inset_type`` (or None if disabled)."""
    if not config.draw_traj_inset:
        return None
    if config.inset_type == "trajectory":
        return _TrajInset(bout, config)
    if config.inset_type == "tile_seq":
        return _TileSeqInset(bout, config)
    return None


# --- Bout rendering --------------------------------------------------------
def render_bout(bout, resources, config, output_dir):
    """
    Render one annotated video clip for a single bout.

    Draws, on each raw video frame: keypoint dots + crossed/not-crossed hole
    circles (if ``config.draw_keypoints``), a text panel (labels, clocks, and
    -- per the ``config.show_*`` flags -- duration and turn error rate, plus the
    current tile/coords), and a per-bout inset (spatial growing path or
    tile-distance-to-reward) selected by ``config.inset_type``. The output plays
    back ``config.speed``x faster by frame-skipping (keeps every Nth frame).

    Parameters
    ----------
    bout : manhattan_maze.Bout
    resources : VideoResources
        Open video handle and tracking/ROI data for ``bout.trajectory.name``.
    config : VideoConfig
    output_dir : str

    Returns
    -------
    str
        Path of the written ``.mp4``.

    Notes
    -----
    Frame indices are 1-based absolute video frames; the tracking row for frame
    ``f`` is ``bgs_positions[f - 1]``. Duration and turn error rate are the
    published quantities (see :func:`_bout_context`).
    """
    session = bout.session
    mask = session.mask
    cap = resources.cap
    FPS = resources.FPS
    w, h = resources.w, resources.h

    ctx = _bout_context(bout, session, config)
    frames = ctx["frames"]
    first_frame = int(frames[0][0])
    last_frame = int(frames[-1][1]) + int(config.last_frame_buffer_s * FPS)

    inset = _make_bout_inset(bout, config)
    skip = _skip_factor(config)

    out_file = os.path.join(
        output_dir,
        f"{resources.nickname}_{session.idx}_{str(bout.idx).zfill(3)}_{bout.bout_type}.mp4",
    )
    ffmpeg = _open_writer(out_file, w, h, FPS, config)

    hole_crossed = {hole: False for hole in mask.holes_list}
    cap.set(1, int(first_frame - 1))
    print(f"Processing bout {bout.idx} for {resources.nickname}, "
          f"frames {first_frame}-{last_frame} (speed {config.speed}x, keep 1/{skip})")

    p_i = first_frame
    progress = pb(total=last_frame - first_frame + 1)
    while p_i <= last_frame:
        ret, frame = cap.read()
        progress.update(1)
        if not ret or frame is None:
            break
        t_idx = np.where(p_i >= frames[:, 0])[0][-1]
        _update_hole_crossed(hole_crossed, ctx["coords"], t_idx)  # track crossings every frame
        if (p_i - first_frame) % skip != 0:  # frame-skip speed-up: drop this frame
            p_i += 1
            continue
        keypoint_data = resources.bgs_positions[p_i - 1, :]

        if config.draw_keypoints:
            _draw_hole_circles(frame, hole_crossed, mask, resources, config)
            _draw_keypoint_dots(frame, keypoint_data, resources, config)
        _put_text_lines(frame, _bout_text_lines(ctx, session, mask, p_i, FPS, t_idx, config),
                        resources, config)
        _draw_speed_badge(frame, resources, config)

        frame_resized = cv2.resize(frame, (w, h))
        if inset is not None:
            frame_resized = _composite_inset(frame_resized, inset.render(t_idx), config)

        ffmpeg.stdin.write(frame_resized.tobytes())
        if p_i % (10 * FPS) == 1:
            gc.collect()
        p_i += 1

    progress.close()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"  wrote {out_file}")
    return out_file


def render_segment(session, resources, config, output_dir):
    """
    Render one **continuous** annotated clip over a whole Session segment.

    Unlike :func:`render_bout`, this spans ``[session.first_frame,
    session.last_frame]`` **including the inter-bout gaps** where the mouse is
    outside the maze. For each frame it looks up whether the frame falls inside a
    bout:

    - inside a bout: draw keypoints, that bout's hole circles, and the text panel;
    - in a gap: draw keypoints only (no holes, no text).

    The inset (if enabled) is the segment-level ``"tile_distance"`` scrolling
    plot. General/reusable: works for any ``Session`` or sliced ``Session``; no
    example-specific logic. Safe on any mask (turn error auto-``N/A`` on Mask D).

    Parameters
    ----------
    session : manhattan_maze.Session
    resources : VideoResources
    config : VideoConfig
    output_dir : str

    Returns
    -------
    str
        Path of the written ``.mp4``.
    """
    mask = session.mask
    cap = resources.cap
    FPS = resources.FPS
    w, h = resources.w, resources.h

    first_frame = int(session.first_frame)
    last_frame = int(session.last_frame)

    # Precompute per-bout absolute frame spans for O(log n) membership lookup.
    # Bouts are chronological and non-overlapping; frames in no bout are gaps.
    spans = []  # (start, end, bout)
    for b in session.bouts:
        fr = b.get_frames()
        spans.append((int(fr[0, 0]), int(fr[-1, 1]), b))
    starts = np.array([s[0] for s in spans], dtype=np.int64)

    def bout_at(f):
        """Return (bout, span_index) if frame f is inside a bout, else (None, None)."""
        if len(starts) == 0:
            return None, None
        i = int(np.searchsorted(starts, f, side="right") - 1)
        if i < 0:
            return None, None
        start, end, b = spans[i]
        return (b, i) if f <= end else (None, None)

    # Segment-level scrolling inset (built once); per-bout spatial inset is
    # (re)built on each bout change below.
    seg_inset = _TileDistanceInset(session, config) if (
        config.draw_traj_inset and config.inset_type == "tile_distance") else None
    skip = _skip_factor(config)

    out_file = os.path.join(
        output_dir,
        f"{resources.nickname}_{session.idx}_segment_{first_frame}_{last_frame}.mp4",
    )
    ffmpeg = _open_writer(out_file, w, h, FPS, config)

    cur_bout = None      # identity of the bout whose context is cached
    ctx = None
    hole_crossed = None
    bout_inset = None        # per-bout spatial inset (inset_type == "trajectory")
    last_inset_img = None    # frozen inset image, reused during gaps

    cap.set(1, int(first_frame - 1))
    print(f"Processing segment for {resources.nickname}, session {session.idx}, "
          f"frames {first_frame}-{last_frame} (speed {config.speed}x, keep 1/{skip})")

    p_i = first_frame
    progress = pb(total=last_frame - first_frame + 1)
    while p_i <= last_frame:
        ret, frame = cap.read()
        progress.update(1)
        if not ret or frame is None:
            break
        bout, _bi = bout_at(p_i)

        # Refresh per-bout context (+ spatial inset) on bout change, and track
        # hole crossings every frame so state is correct even on skipped frames.
        t_idx = None
        if bout is not None:
            if bout is not cur_bout:
                cur_bout = bout
                ctx = _bout_context(bout, session, config)
                hole_crossed = {hole: False for hole in mask.holes_list}
                bout_inset = _make_bout_inset(bout, config) if config.inset_type == "trajectory" else None
            t_idx = np.where(p_i >= ctx["frames"][:, 0])[0][-1]
            _update_hole_crossed(hole_crossed, ctx["coords"], t_idx)
        else:
            cur_bout = None

        if (p_i - first_frame) % skip != 0:  # frame-skip speed-up: drop this frame
            p_i += 1
            continue

        keypoint_data = resources.bgs_positions[p_i - 1, :]
        if config.draw_keypoints:
            _draw_keypoint_dots(frame, keypoint_data, resources, config)
        if bout is not None:
            if config.draw_keypoints:
                _draw_hole_circles(frame, hole_crossed, mask, resources, config)
            _put_text_lines(frame, _bout_text_lines(ctx, session, mask, p_i, FPS, t_idx, config),
                            resources, config)
        # else: gap frame -> keypoints only, no holes / no text
        _draw_speed_badge(frame, resources, config)

        frame_resized = cv2.resize(frame, (w, h))
        # inset: scrolling tile-distance (frame-keyed) or per-bout spatial path
        # (t_idx-keyed; frozen during gaps to avoid flicker).
        inset_img = None
        if seg_inset is not None:
            inset_img = seg_inset.render(p_i)
        elif bout_inset is not None and t_idx is not None:
            inset_img = last_inset_img = bout_inset.render(t_idx)
        elif last_inset_img is not None:
            inset_img = last_inset_img
        if inset_img is not None:
            frame_resized = _composite_inset(frame_resized, inset_img, config)

        ffmpeg.stdin.write(frame_resized.tobytes())
        if p_i % (10 * FPS) == 1:
            gc.collect()
        p_i += 1

    progress.close()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"  wrote {out_file}")
    return out_file


def clip_raw_video(video_path, start_frame, end_frame, fps, out_file, speed=1.0, crf=23,
                   resize_factor=1.0):
    """
    Extract an **unannotated** sub-clip of a raw video by absolute frame range.

    Parameters
    ----------
    video_path : str
        Source video file.
    start_frame, end_frame : int
        Absolute 1-based frame bounds; converted to seconds via ``frame / fps``.
    fps : float
        Recording frame rate.
    out_file : str
        Output ``.mp4`` path.
    speed : float, default 1.0
        Playback speed-up. When != 1, a ``setpts`` filter retimes the clip.
    crf : int, default 23
        libx264 quality. Pass the annotated clips' ``config.crf`` to keep quality
        (and file sizes) consistent across a supplementary video.
    resize_factor : float, default 1.0
        Downscale factor, matching ``VideoConfig.resize_factor`` for the annotated
        clips. > 1 shrinks the frame (output dims forced even for libx264). Pass
        the annotated ``config.resize_factor`` so the raw clip is not left at full
        resolution (which makes it much larger than the annotated clips).

    Returns
    -------
    str
        ``out_file``.

    Notes
    -----
    For an already-encoded source the ``setpts`` speed-up drops frames (fps
    unchanged) rather than raising the fps -- acceptable for a short unannotated
    filler clip such as a maze reconfiguration. Uses fast input seeking
    (``-ss`` before ``-i``), which snaps to the nearest keyframe. When sped up, a
    bottom-right "<n>x" badge is burned in (via ``drawtext``) to match the
    annotated clips.
    """
    start_s = float(start_frame) / fps
    dur_s = float(end_frame - start_frame) / fps
    cmd = ["ffmpeg", "-y", "-ss", f"{start_s:.3f}", "-i", video_path,
           "-t", f"{dur_s:.3f}", "-an"]
    vf = []
    if resize_factor and resize_factor != 1.0:
        # force even output dimensions (libx264 with yuv420p requires them)
        vf.append(f"scale=trunc(iw/{resize_factor}/2)*2:trunc(ih/{resize_factor}/2)*2")
    if speed and speed != 1.0:
        vf.append(f"setpts={1.0 / speed}*PTS")
        # bottom-right speed badge, matching the annotated clips' "<n>x"
        vf.append(f"drawtext=text='{_speed_text(speed)}':fontcolor=red:fontsize=28:"
                  f"x=w-text_w-15:y=h-text_h-15")
    if vf:
        cmd += ["-filter:v", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-crf", str(crf), out_file]
    subprocess.run(cmd, check=True)
    print(f"  wrote raw clip {out_file}")
    return out_file


# --- Public entry points ---------------------------------------------------
def generate_videos(bouts, data, output_dir, input_video_dir, preprocessing_path,
                    config=None,
                    processing_metadata_filename="manhattan_metadata-processing.csv",
                    concat_output=None, crop_offsets=None):
    """Render one annotated video per bout in ``bouts``.

    Parameters
    ----------
    bouts : iterable of Bout
        The bouts to render, in the desired order. May span multiple animals;
        per-animal video/tracking resources are opened once and reused.
    data : mm.DataLoader
    output_dir : str
        Directory for the per-bout ``.mp4`` files (created if missing).
    input_video_dir, preprocessing_path : str
        Local data locations (see :func:`load_video_resources`).
    config : VideoConfig, optional
    processing_metadata_filename : str
    concat_output : str, optional
        Path for the concatenated video when ``config.concatenate`` is True.
        Defaults to ``<output_dir>/concatenated_clips.mp4``.
    crop_offsets : dict, optional
        Maps ``nickname -> (x_cropped, y_cropped)`` to override the room-based
        crop offset for specific recordings (see :func:`load_video_resources`).
        Animals not in the dict use the default.

    Returns
    -------
    list of str
        Paths of the per-bout video files, in render order.
    """
    config = config or VideoConfig()
    bouts = list(bouts)
    crop_offsets = crop_offsets or {}
    os.makedirs(output_dir, exist_ok=True)

    resources_cache = {}
    written = []
    try:
        for bout in bouts:
            nn = bout.trajectory.name
            if nn not in resources_cache:
                resources_cache[nn] = load_video_resources(
                    nn, data, input_video_dir, preprocessing_path,
                    config=config,
                    processing_metadata_filename=processing_metadata_filename,
                    crop_offset=crop_offsets.get(nn),
                )
            written.append(render_bout(bout, resources_cache[nn], config, output_dir))
            print("--------------")
    finally:
        for res in resources_cache.values():
            res.release()

    if config.concatenate and written:
        concat_output = concat_output or os.path.join(output_dir, "concatenated_clips.mp4")
        list_path = os.path.join(output_dir, "files_to_concat.txt")
        with open(list_path, "w") as f:
            for file in written:
                f.write(f"file '{os.path.abspath(file)}'\n")
        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
               "-c", "copy", concat_output]
        subprocess.run(cmd, check=True)
        print(f"Concatenated {len(written)} clips -> {concat_output}")

    return written


def generate_bout_video(bout, data, output_dir, input_video_dir, preprocessing_path,
                        config=None, **kwargs):
    """
    Render a single bout. Thin wrapper over :func:`generate_videos`.

    Parameters are as in :func:`generate_videos`, with ``bout`` a single
    ``manhattan_maze.Bout`` instead of an iterable. Returns a one-element list
    with the written file path.
    """
    return generate_videos([bout], data, output_dir, input_video_dir,
                           preprocessing_path, config=config, **kwargs)


def generate_segment_video(session, data, output_dir, input_video_dir, preprocessing_path,
                           config=None,
                           processing_metadata_filename="manhattan_metadata-processing.csv",
                           crop_offsets=None):
    """
    Render one continuous video over a whole Session segment (including gaps).

    General, reusable entry point for any ``Session`` or sliced ``Session``
    (see :func:`render_segment`). Resolves the animal's video/tracking resources
    from ``session.trajectory.name`` and renders the full frame span.

    Parameters
    ----------
    session : manhattan_maze.Session
    data : mm.DataLoader
    output_dir, input_video_dir, preprocessing_path : str
    config : VideoConfig, optional
        For a scrolling tile-distance inset set ``inset_type="tile_distance"``.
    processing_metadata_filename : str
    crop_offsets : dict, optional
        Maps ``nickname -> (x_cropped, y_cropped)`` to override the room-based
        crop offset for specific recordings (see :func:`load_video_resources`).

    Returns
    -------
    str
        Path of the written ``.mp4``.
    """
    config = config or VideoConfig()
    crop_offsets = crop_offsets or {}
    os.makedirs(output_dir, exist_ok=True)
    nn = session.trajectory.name
    resources = load_video_resources(
        nn, data, input_video_dir, preprocessing_path, config=config,
        processing_metadata_filename=processing_metadata_filename,
        crop_offset=crop_offsets.get(nn),
    )
    try:
        return render_segment(session, resources, config, output_dir)
    finally:
        resources.release()


# --- Release-safety guard --------------------------------------------------
if __name__ == "__main__":
    print(
        "generate_annotated_videos.py is a library and cannot be run standalone.\n"
        "It requires local raw video files, DeepLabCut tracking CSVs and ROI\n"
        ".npy files that are NOT shipped with this repository.\n"
        "Import it from a local driver script (e.g. generate_supplementary_video_clips.py)\n"
        "that owns those paths and selects the bouts to render.",
        file=sys.stderr,
    )
    sys.exit(1)
