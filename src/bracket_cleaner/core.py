"""
core.py -- Bracket Cleaner core logic.

Scans a folder of RAW photos for exposure-bracket sets (AEB bursts shot as
a safety precaution, most of which turn out not to be needed), scores
every frame from its embedded preview, picks the single best-exposed
frame per set, and writes a reviewable HTML contact sheet plus a
machine-readable decisions file -- nothing is moved until you explicitly
apply those decisions.

This module is the shared logic used by both cli.py (the command-line
tool) and gui.py (the desktop app) -- it has no CLI or GUI dependency of
its own.

WORKFLOW
--------
1. Scan (dry run): for each folder that contains RAW capture files, writes
   three things into that folder:
       _bracket_report.html      - a dark-themed contact sheet to eyeball
       _bracket_decisions.json   - the machine-readable picks behind it
       _bracket_thumbs/          - the preview JPEGs the report displays
   Nothing is moved in this step.

2. Review the HTML report. If you disagree with a pick, open
   _bracket_decisions.json in a text editor and change the "action" field
   for the frame(s) you want to flip, then re-run step 3. Keep frames
   belonging to a set with a "merged_file" pointed at "keep" unless you
   really want to discard that individual frame too.

3. Apply: moves every frame marked "move" into a holding folder (default
   "_BracketCulls", created alongside the decisions file). Sidecar files
   (same base name, different extension -- .xmp and others, see
   SIDECAR_EXTS) travel with their RAW file automatically.

4. Rescanning a folder (e.g. after adding more photos to it) is safe:
   a folder marked "skip_folder" in its decisions file is left
   completely untouched, and otherwise every already-reviewed frame
   keeps its hand-picked action -- only new-since-last-scan frames get
   a fresh default to review (see carry_forward_overrides).

5. Cleanup: once you're done with a folder tree (reviewed and applied),
   cleanup_folder/discover_cleanup_folders remove this tool's own
   generated files (report, decisions file, thumbs directory) so
   something that walks the folder -- Lightroom Classic included --
   doesn't pick up the thumbnail JPEGs as real images. RAW files,
   sidecars, and the holding folder are never touched by cleanup.

Scanning a folder tree (recurse=True) treats every subfolder that
contains RAW files as its own independent shoot: bracket sets are never
grouped across folders, and each qualifying folder gets its own report,
decisions file and thumbs. An index page listing every folder scanned is
also written at the root when there's more than one.
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import math
from fractions import Fraction
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from typing import Callable, Optional

import cv2
import numpy as np
import rawpy
from PIL import Image, ImageOps

RAW_EXTS = {".raf", ".nef", ".cr2", ".cr3", ".arw", ".orf", ".rw2",
            ".crw", ".mrw", ".nrw", ".pef", ".srw"}   # no .dng: not used for bracketing

# Filename suffixes that mark a file as a *merged output*, not a raw capture
# frame -- e.g. "20240616 Thacher XS10.6253-HDR.dng". These are never
# grouped into bracket sets themselves; they're matched to the set that
# produced them.
# Matches one or more chained merge-suffix words at the END of a
# filename's stem -- "-HDR", "-Pano", or combinations like "-HDR-Pano"
# (Neil's own naming for a multi-stop HDR panorama: several triple
# brackets stitched and tone-mapped into one output, named after the
# first or last original frame, e.g. "...XT1A6789-HDR-Pano.dng").
MERGE_SUFFIX_RE = re.compile(r"(?:-(?:HDR|Pano|Panorama|Merge|Merged|Stack))+$", re.I)

# A merge/pano output isn't always another RAW format (a .dng) -- it's
# just as often a flattened .tif or .jpg once it's been through
# panorama/HDR software. These never count as raw capture frames (an
# ordinary unmerged bracket frame is always one of RAW_EXTS in Neil's
# workflow), only as possible merge markers.
MERGE_MARKER_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".dng"}

THUMB_SIZE = (480, 480)
HIGHLIGHT_THRESH = 250     # 0-255 gray value counted as "blown"
SHADOW_THRESH = 5          # 0-255 gray value counted as "crushed black"

# A drop to below this fraction of the previous frame's brightness means a
# new bracket ramp started back-to-back with no real time gap (two AEB
# bursts fired closer together than --gap).
BRIGHTNESS_RESET_RATIO = 0.6

# choose_keeper(): how close two frames' primary exposure metric (mean
# brightness when within budget, clip_hi_pct when falling back) has to be
# before sharpness decides between them instead. See choose_keeper's
# docstring for why this has to be a *tie* band, not a blanket sharpness
# filter across the whole set.
BRIGHTNESS_TIE_BAND = 8.0       # 0-255 gray levels
CLIP_PCT_TIE_BAND = 0.5         # percentage points

# A set counts as needing a manual HDR merge when its keeper had to sit
# below this fraction of the set's brightest frame to avoid blowing
# highlights -- i.e. there's real highlight detail above the keeper that a
# single developed frame can't capture.
HDR_RATIO_THRESH = 0.5

# A time-clustered group of frames only counts as an exposure bracket if
# its brightest frame is at least this many times brighter than its
# darkest -- that's the whole point of AEB (every real bracket tested had
# 4x-13x spread). A panorama sweep or a same-exposure burst shot within
# the same time gap will have a ratio near 1.0 (locked exposure) and is
# left untouched instead of having a "best" frame picked from it -- see
# ExcludedBurst.
MIN_BRACKET_SPREAD_RATIO = 2.5
# Neil's rules: a bracket has at least this many different exposures, each at
# least a minimum step (default 1/2 stop) from the next, judged from the camera
# settings. The preview brightness must move with them (an auto-exposure
# panorama changes settings to keep brightness level).
MIN_BRACKET_EXPOSURES = 3
DEFAULT_MIN_STEP = 0.5
# Cameras round shutter speeds, so a nominal 1/2 stop can read as 0.47.
STEP_TOLERANCE = 0.1
# Preview brightness must grow by at least 2 ** (spread / this) across the
# set. A plain gamma 2.2 rendering gives 2.2; 5 allows for flat tone curves
# and clipped highlights.
PREVIEW_STOPS_PER_DOUBLING = 5.0
SAME_EXPOSURE_STOPS = 0.25      # closer than this = the same exposure setting

# Neil's own camera/body prefix codes, verbatim from his nrs_photoutils
# library's PREFIXES constant (used there, case-sensitively, exactly
# like this). These routinely embed a digit inside the code itself
# (XT1A, N71K, XT20A, FZIK...), which is exactly why a naive "run of
# letters right before the frame number" guess can't reliably isolate
# the camera code from the frame digits that follow it -- a prior
# version of this regex failed to match any of these real codes at
# all, and only looked correct by coincidence when two cameras also
# happened to use different file extensions. Order matters: longer,
# more specific codes are tried before the generic single-letter
# fallback class at the end, same as his own regex.
_NRS_CAMERA_PREFIXES = (
    r"XS10|XH1A|XT1A?|XT(?:20|30)[AB]?|EM5ii|OMD(?:-EM5ii)?|PXL_|"
    r"N71?K|FZ[I1]?K|D6C|DPC|CRW_|IMG|DSC|GV|RX|S1C|[RSNXDYZ]"
)
CAMERA_TAG_RE = re.compile(rf"({_NRS_CAMERA_PREFIXES})")

DEFAULT_GAP_SECONDS = 6.0
# A series with any shutter speed slower than this is left alone: long
# exposures are a choice about movement (water), not exposure bracketing. 0 = off.
DEFAULT_SKIP_SLOWER_THAN = 0.25
# What a scan does with series slower than that: "skip" them, "include" them
# with the rest, or look at them "only".
LONG_EXPOSURE_MODES = ("skip", "include", "only")
LARGE_SUFFIX = ".large"
DEFAULT_RECOVERABLE_CLIP_PCT = 1.0
CHANNEL_CLIP_THRESH = 254   # any one colour channel this high counts too
CLIP_VERSION = 2            # how clip_hi_pct is measured, for cached scores
PANO_RUN_GAP_SECONDS = 30.0  # longest pause between the sweeps of a bracketed panorama
DEFAULT_HOLDING_FOLDER = "_BracketCulls"

REPORT_HTML_NAME = "_bracket_report.html"
DECISIONS_JSON_NAME = "_bracket_decisions.json"
THUMBS_DIR_NAME = "_bracket_thumbs"
# Thumbnails are JPEG data under an extension Lightroom Classic doesn't
# import; browsers recognise the content, and server.py labels it.
THUMB_EXT = ".thumb"
INDEX_HTML_NAME = "_bracket_report_index.html"

# RAW files carry their own shot-time orientation in rawpy's
# raw.sizes.flip (LibRaw/dcraw's internal convention, restricted to
# these four values -- NOT the same numbering as the dcraw -t CLI flag):
#   0 = no rotation needed, 3 = 180 deg, 5 = 90 deg CCW, 6 = 90 deg CW.
# The embedded preview JPEG rawpy hands back is stored sensor-native --
# it is NOT pre-rotated -- so without this, a portrait-held shot shows
# up sideways in the report, and worse, can get silently grouped into
# the same bracket set as landscape-held frames shot moments apart.
# Maps each non-zero flip value to the PIL transpose that makes the
# embedded thumbnail display upright.
ORIENTATION_ROTATE_FOR_FLIP = {
    3: Image.Transpose.ROTATE_180,
    5: Image.Transpose.ROTATE_90,
    6: Image.Transpose.ROTATE_270,
}

# A pairwise Hamming distance (out of 64 bits) above this between frames'
# content_hash suggests the camera panned: classify_close_exposure_group uses
# it to label a group as panorama or burst. Informational only (see
# ExcludedBurst.classification).
PANORAMA_CONTENT_HASH_THRESHOLD = 20

ProgressCB = Optional[Callable[[str], None]]


@dataclass
class Frame:
    path: Path
    mtime: float
    size_bytes: int = 0
    sharpness: float = 0.0
    mean_brightness: float = 0.0
    clip_hi_pct: float = 0.0
    clip_lo_pct: float = 0.0
    thumb_rel: str = ""
    large_rel: str = ""     # full-size copy of the preview, for click-to-enlarge
    clip_v: int = CLIP_VERSION
    large_dropped: bool = False   # that copy was removed: the frame was a single
    preview: object = field(default=None, repr=False, compare=False)    # held only until saved
    action: str = "move"          # "keep" or "move" -- default until scored
    reason: str = ""
    orientation: str = "landscape"   # "landscape" or "portrait" -- see score_frame
    focal_length_mm: Optional[float] = None   # see read_focal_length_mm; None if unreadable
    exposure_time: Optional[float] = None     # seconds, from EXIF
    f_number: Optional[float] = None          # None/0 with a manual lens
    iso: Optional[float] = None
    capture_time: Optional[float] = None      # EXIF DateTimeOriginal, see parse_capture_time
    width: Optional[int] = None               # RAW image size, as displayed
    height: Optional[int] = None
    content_hash: int = 0          # see content_hash_of -- 0 before scoring


@dataclass
class BracketSet:
    index: int
    frames: list = field(default_factory=list)
    merged_file: Optional[Path] = None
    repeats: bool = False       # two frames share an exposure setting
    over_limit: bool = False    # even the pick clips more than the limit
    run_note: str = ""          # set when part of a bracketed panorama run
    merged_views: list = field(default_factory=list)  # (name, thumb_rel, large_rel)
    needs_merge: bool = False
    # True when this set's brightness spread fell under
    # MIN_BRACKET_SPREAD_RATIO and a keeper was still picked only because
    # tiebreak_close_groups was turned on -- it may actually be a
    # panorama or burst, not a real bracket; flagged distinctly in the
    # report rather than looking like an ordinary confident pick.
    close_exposure: bool = False
    spread_ratio: float = 1.0
    # Set by a Scan and Apply scan on a doubtful set (see hold_reason):
    # every frame is "keep" until Neil checks some himself. suggested is
    # the filename the picker would have kept.
    held: bool = False
    suggested: str = ""
    sharper_darker: bool = False    # see darker_frame_is_sharper


# A darker frame normally reads less sharp than a brighter one, so one reading
# this much sharper than the pick suggests the pick is blurred.
SHARPER_DARKER_RATIO = 1.3


def darker_frame_is_sharper(frames, keeper) -> bool:
    stops = exposure_stops(frames)
    if stops is None or keeper.sharpness <= 0:
        return False
    mine = stops[frames.index(keeper)]
    return any(mine - s > SAME_EXPOSURE_STOPS and fr.sharpness > SHARPER_DARKER_RATIO * keeper.sharpness
               for fr, s in zip(frames, stops))


def settings_text(fr) -> str:
    """Shutter speed, aperture and ISO for the report; unknown ones are left out."""
    parts = []
    t = fr.exposure_time
    if t:
        parts.append(f"1/{round(1 / t)} s" if t < 0.3 else f"{round(t, 1):g} s")
    if fr.f_number:
        parts.append(f"f/{round(fr.f_number, 1):g}")
    if fr.iso:
        parts.append(f"ISO {fr.iso:g}")
    return " &middot; ".join(parts)


def ev_texts(frames) -> list:
    """Each frame's exposure in stops from the middle one of its group, as
    "EV +1" or "EV -1/2". Empty strings if the settings are incomplete."""
    stops = exposure_stops(frames)
    if stops is None:
        return [""] * len(frames)
    middle = sorted(stops)[(len(stops) - 1) // 2]
    texts = []
    for v in stops:
        d = v - middle
        # Snap to the half or third stop cameras step in.
        step = min((Fraction(round(d * n), n) for n in (2, 3)), key=lambda f: abs(float(f) - d))
        whole, rest = divmod(abs(step), 1)
        number = " ".join(str(x) for x in (whole, rest) if x) or "0"
        sign = "+" if step > 0 else "\u2212" if step < 0 else ""
        texts.append(f"EV {sign}{number}")
    return texts


def _settings_line(fr, ev: str) -> str:
    return " &middot; ".join(t for t in (settings_text(fr), ev) if t)


def _set_pick(bset: BracketSet, keeper: Frame, clip_limit: float) -> None:
    """Make keeper the set's pick and work out what that means for review."""
    for fr in bset.frames:
        fr.action = "keep" if fr is keeper else "move"
    bset.suggested = keeper.path.name
    bset.repeats = _repeats_a_setting(bset.frames)
    bset.over_limit = keeper.clip_hi_pct > clip_limit
    bset.sharper_darker = darker_frame_is_sharper(bset.frames, keeper)
    brightest = max(fr.mean_brightness for fr in bset.frames)
    bset.needs_merge = brightest > 0 and keeper.mean_brightness < HDR_RATIO_THRESH * brightest


def _same_run(a: BracketSet, b: BracketSet) -> bool:
    """Whether set b continues a's panorama: the same camera, lens setting,
    shape and bracket pattern, started soon after."""
    x, y = a.frames[0], b.frames[0]
    evs = sorted(ev_texts(a.frames))
    if a.close_exposure or b.close_exposure or "" in evs or evs != sorted(ev_texts(b.frames)):
        return False
    if (camera_tag(x.path) != camera_tag(y.path) or x.orientation != y.orientation
            or (x.width, x.height) != (y.width, y.height)
            or round(x.focal_length_mm or 0, 1) != round(y.focal_length_mm or 0, 1)):
        return False
    last = max(a.frames, key=shot_time)
    pause = min(map(shot_time, b.frames)) - shot_time(last) - 2 * (last.exposure_time or 0)
    return pause <= PANO_RUN_GAP_SECONDS


def match_panorama_runs(bracket_sets, clip_limit: float) -> None:
    """Back-to-back matching brackets are probably sweeps of one panorama, so
    all of them keep the same exposure: the brightest that stays within the
    clipping limit in every set, else the one that clips least."""
    runs = []
    for bset in bracket_sets:
        if runs and _same_run(runs[-1][-1], bset):
            runs[-1].append(bset)
        else:
            runs.append([bset])
    for run in runs:
        if len(run) < 2:
            continue
        by_ev = [dict(zip(ev_texts(s.frames), s.frames)) for s in run]

        def column(ev):
            return [d[ev] for d in by_ev]

        def brightness(ev):
            stops = [exposure_stops(s.frames) for s in run]
            return sum(v[s.frames.index(d[ev])] - sorted(v)[(len(v) - 1) // 2]
                       for s, d, v in zip(run, by_ev, stops)) / len(run)

        within = [ev for ev in by_ev[0] if all(f.clip_hi_pct <= clip_limit for f in column(ev))]
        if within:
            chosen = max(within, key=brightness)
        else:
            chosen = min(by_ev[0], key=lambda ev: max(f.clip_hi_pct for f in column(ev)))
        note = (f"Sets {run[0].index}\u2013{run[-1].index} look like one panorama run, "
                f"so they all keep {chosen}.")
        for bset, d in zip(run, by_ev):
            _set_pick(bset, d[chosen], clip_limit)
            bset.run_note = note


def hold_reason(bset: BracketSet) -> str:
    """Why a set should not be moved without review, or "" if it can be."""
    if bset.repeats:
        return "Several frames share an exposure, so this may include panorama frames."
    if bset.needs_merge and not bset.merged_file:
        return "High dynamic range: you may want the other exposures for a merge."
    if bset.over_limit:
        return "Even the suggested pick has more blown highlights than the clip limit."
    if bset.close_exposure:
        return "Did not pass the bracket test: it may be a panorama or burst."
    if bset.sharper_darker:
        return "A darker frame is much sharper, so the pick may be blurred."
    return ""


@dataclass
class ExcludedBurst:
    """A time-clustered group of frames that was NOT treated as an
    exposure bracket because its brightness barely varies -- most likely
    a panorama sweep or a locked-exposure burst, not AEB. Nothing in it is
    touched; it's surfaced in the report purely so you can confirm that's
    what it actually is.

    classification is a best-effort label from classify_close_exposure_group
    ("panorama_likely", "burst_likely", or "unknown") -- shown as a hint in
    the report, never trusted to decide anything by itself (it got a real
    panorama wrong -- see the Dec 2026 Elk Lake check). What actually
    happens to this group is always Neil's explicit per-group yes/no call
    (resolution), never automatic.

    Every frame still gets a proposed "keep"/"move" action (same
    choose_keeper call a real bracket set uses -- near-identical exposure
    puts every frame in one tie band, so sharpness alone decides), but
    those actions only take effect if resolution is flipped to
    "archive_best"; at "leave_alone" (the default, and the only thing a
    fresh scan ever sets), apply_folder ignores this group entirely, same
    as before this feature existed. index gives each group a stable
    identity across rescans, same role BracketSet.index plays, used to
    carry a hand-picked resolution forward (see
    carry_forward_excluded_resolutions)."""
    frames: list = field(default_factory=list)
    spread_ratio: float = 1.0
    classification: str = "unknown"
    max_content_hash_distance: int = 0
    index: int = 0
    resolution: str = "leave_alone"   # or "archive_best" -- Neil's explicit call only
    suggested: str = ""    # the filename the picker would keep


@dataclass
class ScanResult:
    folder: Path
    bracket_sets: list = field(default_factory=list)
    singles: list = field(default_factory=list)
    excluded_bursts: list = field(default_factory=list)
    n_raw: int = 0
    n_merges: int = 0
    html_path: Optional[Path] = None
    json_path: Optional[Path] = None
    # True when this folder's _existing_ decisions file already had
    # "skip_folder": true -- the scan bailed out immediately, before
    # touching raws/thumbs/report/json at all, so every other field here
    # is left at its default (n_raw included, even if the folder does
    # have RAW files -- they were simply never looked at).
    skipped: bool = False
    n_slow_series: int = 0    # series left alone for their long shutter speeds
    n_fast_series: int = 0    # series left alone by a long-exposures-only scan
    # Frames kept from a group whose others were moved: name -> moved names.
    settled: dict = field(default_factory=dict)

    @property
    def n_hard(self) -> int:
        return sum(1 for s in self.bracket_sets if s.needs_merge and not s.merged_file)

    @property
    def n_close_exposure(self) -> int:
        return sum(1 for s in self.bracket_sets if s.close_exposure)

    @property
    def n_panorama_likely(self) -> int:
        return sum(1 for b in self.excluded_bursts if b.classification == "panorama_likely")

    @property
    def n_burst_likely(self) -> int:
        return sum(1 for b in self.excluded_bursts if b.classification == "burst_likely")

    @property
    def n_keep(self) -> int:
        return sum(1 for s in self.bracket_sets for f in s.frames if f.action == "keep")

    @property
    def n_move(self) -> int:
        return sum(1 for s in self.bracket_sets for f in s.frames if f.action == "move")

    @property
    def move_bytes(self) -> int:
        """Approximate total size of frames currently marked "move" --
        RAW files only, not their (much smaller) sidecars. Excludes
        excluded_bursts, since nothing in those is marked for moving."""
        return sum(
            f.size_bytes for s in self.bracket_sets for f in s.frames if f.action == "move"
        )


@dataclass
class ApplyResult:
    folder: Path
    moved: int = 0
    errors: list = field(default_factory=list)   # list[(Path, str)]
    holding_dir: Optional[Path] = None
    moved_names: list = field(default_factory=list)
    # True when this folder's decisions file had "skip_folder": true --
    # nothing in it was touched, regardless of any frame's own "action".
    skipped: bool = False


@dataclass
class RunSummary:
    """Aggregate across every folder touched by one scan or apply run."""
    scan_results: list = field(default_factory=list)      # list[ScanResult]
    apply_results: list = field(default_factory=list)      # list[ApplyResult]
    index_path: Optional[Path] = None
    log_path: Optional[Path] = None


def is_merge_output(path: Path) -> bool:
    return bool(MERGE_SUFFIX_RE.search(path.stem))


def frame_number(path: Path) -> Optional[str]:
    """The trailing frame-number digits for a file, after stripping any
    merge suffix -- lets a merge output's number be matched back to the
    original frame it corresponds to, across either of Neil's filename
    conventions: digits fused onto a camera code ("XT1A6789.RAF") or
    separated by a period ("name.6253-HDR.dng"). Used as an exact match,
    not a substring check, so e.g. frame "67" can't accidentally match
    inside "XT1A6789"."""
    stem = MERGE_SUFFIX_RE.sub("", path.stem)
    m = re.search(r"(\d+)$", stem)
    return m.group(1) if m else None


def find_raw_files(folder: Path):
    """Split folder's own files (not subfolders) into (raw capture frames,
    merged-output files). A merge/pano output can be another RAW format
    (a re-saved .dng) or a flattened .tif/.jpg -- either counts as a
    merge marker if its name ends in a merge suffix, but only a RAW_EXTS
    file with no merge suffix ever counts as a raw capture frame."""
    raws, merges = [], []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in RAW_EXTS:
            if is_merge_output(p):
                merges.append(p)
            else:
                raws.append(p)
        elif ext in MERGE_MARKER_EXTS and is_merge_output(p):
            merges.append(p)
    return raws, merges


def _skip_walk_dir(name: str, holding_name: str) -> bool:
    """True if a subfolder name should never be walked into as its own
    shoot/cleanup/decisions target -- this tool's own thumbs/report output
    (the "_bracket" prefix), dotfolders, and -- explicitly, by name, not
    just by a naming-convention coincidence -- the actual configured
    holding folder, default or custom. Relying on the "_bracket" prefix
    alone only happened to work for the default holding-folder name
    ("_BracketCulls" lowercases to "_bracketculls", which does start with
    "_bracket"); a custom --holding-folder name that doesn't start with
    "_bracket" was NOT excluded before this, so a recursive re-scan could
    wrongly treat already-culled photos sitting in it as their own fresh
    shoot folder."""
    lname = name.lower()
    return lname.startswith("_bracket") or lname == holding_name.lower() or name.startswith(".")


def default_archive_root(photo_root: Path) -> Path:
    """E:\\Photos -> E:\\PhotosRetired: a sibling, so the two sort together
    and the archive stays outside the photo tree."""
    if not photo_root.name:
        raise ValueError(f"{photo_root}: a whole drive has no name to add \"Retired\" to -- "
                         "give the archive folder explicitly (photo folder = archive folder)")
    return photo_root.with_name(photo_root.name + "Retired")


def parse_archive_pairs(lines) -> list:
    """Turn "photo folder = archive folder" lines into validated
    (photo_root, archive_root) pairs, both resolved (junctions followed).
    A line with no "=" gets the default sibling name. Blank lines are
    ignored. Raises ValueError for anything that could put culled files
    back inside a photo tree."""
    pairs = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        photo_text, sep, archive_text = line.partition("=")
        photo_text = photo_text.strip().strip('"')
        archive_text = archive_text.strip().strip('"')
        if not photo_text or (sep and not archive_text):
            raise ValueError(f"Not a \"photo folder = archive folder\" line: {line}")
        photo = Path(photo_text)
        if not photo.is_absolute() or (archive_text and not Path(archive_text).is_absolute()):
            raise ValueError(f"Use full paths, including the drive: {line}")
        photo = photo.resolve()
        archive = Path(archive_text).resolve() if archive_text else default_archive_root(photo)
        pairs.append((photo, archive))

    photos = [p for p, _ in pairs]
    if len(set(photos)) != len(photos):
        raise ValueError("The same photo folder is listed twice.")
    for _, archive in pairs:
        for photo in photos:
            if archive == photo or photo in archive.parents:
                raise ValueError(f"Archive folder {archive} is inside photo folder {photo}.")
    return pairs


def holding_dir_for(folder: Path, holding_name: str = DEFAULT_HOLDING_FOLDER, archive_pairs=()) -> Path:
    """Where culled files from this shoot folder go. Under a configured
    photo root: the same relative path under that root's archive folder
    (the most specific photo root wins). Otherwise: the holding subfolder
    inside the shoot folder. The folder is resolved first, so reaching it
    through a junction gives the same answer as its real path."""
    real = folder.resolve()
    for photo, archive in sorted(archive_pairs, key=lambda pair: len(pair[0].parts), reverse=True):
        if real == photo or photo in real.parents:
            return archive / real.relative_to(photo)
    return folder / holding_name


def _prune_walk(dirpath: str, dirnames: list, holding_name: str, archive_pairs=()) -> None:
    """Drop, in place, the subfolders os.walk should not descend into."""
    archives = {archive for _, archive in archive_pairs}
    dirnames[:] = [
        d for d in dirnames
        if not _skip_walk_dir(d, holding_name)
        and not (archives and (Path(dirpath) / d).resolve() in archives)
    ]


def discover_shoot_folders(
    root: Path, recurse: bool, holding_name: str = DEFAULT_HOLDING_FOLDER, archive_pairs=()
) -> list:
    """Folders to treat as independent shoots: root itself, plus every
    subfolder (recurse=True) that directly contains at least one RAW file.
    The holding folder (by its actual configured name) and any thumbs
    folder are always skipped so a re-scan never tries to treat its own
    output, or already-culled photos, as a fresh shoot."""
    root = root.resolve()
    if not recurse:
        return [root]

    folders = []
    for dirpath, dirnames, filenames in os.walk(root):
        _prune_walk(dirpath, dirnames, holding_name, archive_pairs)
        p = Path(dirpath)
        if any(Path(name).suffix.lower() in RAW_EXTS for name in filenames):
            folders.append(p)
    return sorted(folders)


def _find_exiftool() -> Optional[str]:
    """Locate an exiftool executable: bundled next to a frozen (PyInstaller
    --onefile) build first, falling back to one already on PATH (useful in
    dev environments and the test/CI job, where exiftool may be installed
    system-wide). Returns None if neither is found -- callers must treat
    that as "focal length unavailable", never raise."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "exiftool_bin" / "exiftool.exe"
            if bundled.exists():
                return str(bundled)
    return shutil.which("exiftool")


def parse_capture_time(value, subsec=None) -> Optional[float]:
    """EXIF DateTimeOriginal ("2006:01:01 14:30:05") as a number of seconds,
    or None if missing or unreadable."""
    try:
        when = datetime.strptime(str(value)[:19], "%Y:%m:%d %H:%M:%S")
        seconds = when.timestamp()
    except (ValueError, OverflowError, OSError):
        return None
    digits = str(subsec).strip() if subsec is not None else ""
    if digits.isdigit():
        seconds += float("0." + digits)
    return seconds


EXIF_BATCH_SIZE = 500


def read_exif_batch(paths: list[Path]) -> dict[str, dict]:
    """Read EXIF FocalLength and the exposure settings (ExposureTime,
    FNumber, ISO) for many files in a single exiftool call, keyed by
    filename; a missing or unreadable value is None. Deliberately NOT
    rawpy's raw.other.focal_length, which triggers LibRaw's full raw-sensor
    unpack (self.p.unpack()) just to expose that one field, a genuinely
    expensive extra step beyond the embedded-thumbnail read score_frame
    already does (confirmed by reading rawpy's own _rawpy.pyx source).

    Was previously read with the `exifread` library, which turned out
    unable to parse Fuji .RAF files at all -- confirmed directly against
    one of Neil's real RAF files: exifread returns zero tags ("File format
    not recognized") rather than raising, so every focal length silently
    came back None and the grouping split never fired. exiftool has
    genuinely comprehensive raw-format support and is used here instead.

    Batched into one subprocess call per scan (via an -@ argfile, so very
    long file lists don't hit a command-line length limit) rather than one
    call per file, both because repeated process-spawn overhead would
    undercut the scoring parallelization and because a single exiftool
    process is not meant to be shared across the scoring thread pool.
    Returns {} (so every .get() comes back None) if exiftool isn't found
    or the call fails for any reason -- this must never raise, since
    focal-length grouping is a best-effort signal, not a requirement."""
    result: dict[str, dict] = {}
    if not paths:
        return result
    exe = _find_exiftool()
    if not exe:
        return result
    # In pieces, so a very large folder can't run into the timeout and come
    # back with nothing.
    for start in range(0, len(paths), EXIF_BATCH_SIZE):
        result.update(_run_exiftool(exe, paths[start:start + EXIF_BATCH_SIZE]))
    return result


def _exif_number(v) -> Optional[float]:
    """A number from exiftool's JSON. It puts quotes around one with more than
    16 decimal places (a 1/108 s shutter time, say), so text counts too."""
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _run_exiftool(exe: str, paths: list[Path]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    argfile_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as argfile:
            for p in paths:
                argfile.write(str(p) + "\n")
            argfile_path = argfile.name
        proc = subprocess.run(
            [exe, "-j", "-n", "-FocalLength", "-ExposureTime", "-FNumber", "-ISO",
             "-DateTimeOriginal", "-SubSecTimeOriginal",
             "-@", argfile_path],
            capture_output=True, text=True, timeout=120,
            # Without this the windowed Windows app opens a console window
            # for every folder scanned. The flag only exists on Windows.
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        entries = json.loads(proc.stdout) if proc.stdout.strip() else []
        for entry in entries:
            src = entry.get("SourceFile")
            if not src:
                continue
            values = {}
            for key, tag in (("focal_length_mm", "FocalLength"), ("exposure_time", "ExposureTime"),
                             ("f_number", "FNumber"), ("iso", "ISO")):
                values[key] = _exif_number(entry.get(tag))
            values["capture_time"] = parse_capture_time(
                entry.get("DateTimeOriginal"), entry.get("SubSecTimeOriginal"))
            result[Path(src).name] = values
    except Exception:
        return {}
    finally:
        if argfile_path:
            try:
                os.unlink(argfile_path)
            except OSError:
                pass
    return result


def read_focal_lengths_batch(paths: list[Path]) -> dict[str, Optional[float]]:
    """FocalLength only, from read_exif_batch."""
    return {name: v["focal_length_mm"] for name, v in read_exif_batch(paths).items()}


def read_focal_length_mm(path: Path) -> Optional[float]:
    """Single-file convenience wrapper around read_focal_lengths_batch, for
    tests and one-off lookups. Spawns one exiftool process per call -- when
    scoring many files, call read_focal_lengths_batch directly instead."""
    return read_focal_lengths_batch([path]).get(path.name)


def content_hash_of(gray: np.ndarray) -> int:
    """Cheap average-hash scene signature computed from the grayscale
    array score_frame already decoded -- no extra image read. Downsamples
    to 8x8, thresholds each cell against the whole-image mean, and packs
    the 64 yes/no bits into one int. Two frames whose hashes differ in
    only a few bits are probably the same scene at a different exposure;
    a large hamming_distance says the composition changed outright (see
    PANORAMA_CONTENT_HASH_THRESHOLD)."""
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    avg = small.mean()
    h = 0
    for v in small.flatten():
        h = (h << 1) | int(v > avg)
    return h


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def classify_close_exposure_group(
    frames, threshold: float = PANORAMA_CONTENT_HASH_THRESHOLD
) -> tuple[str, int]:
    """Best-effort label for a close-exposure (excluded) group: is this
    probably a panorama sweep, or a same-framing safety burst?

    Both look identical by exposure alone -- that's *why* scan_folder
    left the whole group untouched in the first place (see
    MIN_BRACKET_SPREAD_RATIO). The signal that tells them apart is scene
    content, not brightness: a panorama's composition drifts steadily as
    the camera pans, so its frames' content_hash values spread apart from
    each other; a safety burst holds the same framing throughout, so its
    content_hash values stay close together across the whole group, not
    just between neighbors.

    Returns (classification, max_pairwise_hamming_distance), where
    classification is "panorama_likely" if the largest hamming distance
    between ANY two frames in the group exceeds threshold, else
    "burst_likely". Needs at least 2 frames; returns ("unknown", 0)
    otherwise. content_hash is 0 for a frame that failed to decode (see
    Frame's docstring) -- so this does
    not special-case that: a 0 is compared like any other hash value,
    since a frame that failed to read has no better signal to fall back
    on anyway.

    This uses the scene signature from content_hash_of
    rather than inventing a second scheme -- the difference here is that a
    *whole-group* max is taken (every pair, not just neighbors), since a
    pano's first and last frame are the pair most likely to differ, and
    they are rarely neighbors.

    threshold has not been verified against real shoots yet -- see
    PANORAMA_CONTENT_HASH_THRESHOLD's docstring. Until it has, treat this
    as something to check against known examples, not something to trust
    for an automatic decision."""
    if len(frames) < 2:
        return "unknown", 0
    max_dist = max(
        hamming_distance(a.content_hash, b.content_hash)
        for i, a in enumerate(frames) for b in frames[i + 1:]
    )
    classification = "panorama_likely" if max_dist > threshold else "burst_likely"
    return classification, max_dist


def clipped_highlights_pct(rgb, gray) -> float:
    """Share of the picture that is blown, in overall brightness or in any one
    colour channel (a blue sky can clip while its brightness looks safe)."""
    blown = (gray >= HIGHLIGHT_THRESH) | (rgb.max(axis=2) >= CHANNEL_CLIP_THRESH)
    return float(blown.mean() * 100)


def score_frame(path: Path, focal_length_mm: Optional[float] = None):
    """Read a RAW file's embedded preview and score it. Returns a bare
    Frame on read failure (with .reason set), or (Frame, small_PIL_image)
    on success for thumbnail generation.

    focal_length_mm is looked up by the caller (see scan_folder), via a
    single batched read_focal_lengths_batch() call for every file being
    scored this run, rather than read here per-file -- exiftool is a
    subprocess call, and one per file would undercut the scoring thread
    pool's parallelization. Pass None (the default) when no batch lookup
    was done, e.g. in tests or one-off calls; that's a normal, supported
    "focal length unknown" state, same as an unreadable EXIF tag."""
    st = path.stat()
    f = Frame(path=path, mtime=st.st_mtime, size_bytes=st.st_size)
    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            flip = raw.sizes.flip
            width, height = raw.sizes.width, raw.sizes.height
        if thumb.format.name != "JPEG":
            raise ValueError(f"non-JPEG thumb ({thumb.format.name})")
        img = Image.open(io.BytesIO(thumb.data)).convert("RGB")
    except Exception as e:
        f.reason = f"could not read preview ({e})"
        return f

    rotate = ORIENTATION_ROTATE_FOR_FLIP.get(flip)
    if rotate is not None:
        img = img.transpose(rotate)
    # The shape as displayed, which a rotation flag alone can get wrong
    # (a processed file may be rotated already, with no flag).
    f.orientation = "portrait" if img.height > img.width else "landscape"
    short, long = sorted((width, height))
    f.width, f.height = (short, long) if f.orientation == "portrait" else (long, short)
    f.focal_length_mm = focal_length_mm

    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    f.sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    f.mean_brightness = float(gray.mean())
    f.clip_hi_pct = clipped_highlights_pct(arr, gray)
    f.clip_lo_pct = float((gray <= SHADOW_THRESH).mean() * 100)
    f.content_hash = content_hash_of(gray)

    small = img.copy()
    small.thumbnail(THUMB_SIZE)
    f.preview = img
    return f, small


def camera_tag(path: Path) -> str:
    """Same-camera tag for a frame, matched against Neil's own
    archive-naming camera/body codes (see _NRS_CAMERA_PREFIXES above),
    plus its extension -- e.g. "xt1a.raf" for "...XT1A6874.RAF",
    "n71k.nef" for "...N71K7504.NEF". Frames from two different tags are
    never merged into one bracket set even if they land in the same
    time/brightness window -- real-world case: a Nikon body and a Fuji
    body shooting the same scene, their frames interleaving within
    --gap by coincidence, with brightness that happened to ramp across
    the mixed set (see Set 6, Thacher Park 2016-10-25: two Nikon frames
    + two Fuji frames wrongly merged). When no known code is found,
    this falls back to the extension alone, which still separates
    different RAW formats shot the same day -- though two bodies
    sharing both an unrecognized code pattern and an extension would
    not be told apart; send over more of the naming scheme if that
    comes up."""
    m = CAMERA_TAG_RE.search(path.stem)
    code = m.group(1) if m else ""
    return f"{code.lower()}{path.suffix.lower()}"


def exposure_stops(frames) -> Optional[list]:
    """Each frame's exposure setting in stops (higher = brighter picture),
    from shutter, aperture and ISO. None if any frame lacks shutter or ISO,
    or only some frames have an aperture. With no aperture on any frame
    (manual lens) it is treated as unchanged."""
    apertures = [fr.f_number or 0 for fr in frames]
    if any(apertures) and not all(apertures):
        return None
    values = []
    for fr, n in zip(frames, apertures):
        if not fr.exposure_time or not fr.iso or fr.exposure_time <= 0 or fr.iso <= 0:
            return None
        values.append(math.log2(fr.exposure_time * fr.iso / 100 / ((n or 1) ** 2)))
    return values


def brightness_spread_ratio(frames) -> float:
    brightest = max(fr.mean_brightness for fr in frames)
    darkest = min(fr.mean_brightness for fr in frames)
    return brightest / darkest if darkest > 0 else float("inf")


def count_exposures(stops, apart: float = SAME_EXPOSURE_STOPS) -> int:
    """How many exposures in a list of stops are each more than `apart` from
    the one counted before."""
    count, last = 0, None
    for v in sorted(stops):
        if last is None or v - last > apart:
            count, last = count + 1, v
    return count


def is_exposure_bracket(frames, min_step: float = DEFAULT_MIN_STEP) -> bool:
    """Whether a group of frames is an exposure bracket, judged from the
    camera settings: at least MIN_BRACKET_EXPOSURES of them, each min_step
    stops from the next. Without settings it is not a bracket.
    Preview brightness can only veto."""
    stops = exposure_stops(frames)
    apart = max(min_step - STEP_TOLERANCE, SAME_EXPOSURE_STOPS)
    if stops is None or count_exposures(stops, apart) < MIN_BRACKET_EXPOSURES:
        return False
    spread = max(stops) - min(stops)
    # No frame given clearly more exposure may come out darker.
    for a, ea in zip(frames, stops):
        for b, eb in zip(frames, stops):
            if ea - eb > SAME_EXPOSURE_STOPS and a.mean_brightness < b.mean_brightness - 1.0:
                return False
    most = frames[stops.index(max(stops))].mean_brightness
    least = frames[stops.index(min(stops))].mean_brightness
    return most >= least * 2 ** (spread / PREVIEW_STOPS_PER_DOUBLING)


def _new_bracket_starts(current: list, fr, min_step: float = DEFAULT_MIN_STEP) -> Optional[bool]:
    """Whether fr begins another bracket after the frames in current, judged
    from exposure settings. None if EXIF can't say (the caller then falls
    back to the brightness drop)."""
    stops = exposure_stops(current + [fr])
    if stops is None:
        return None
    if len(current) < 2 or not is_exposure_bracket(current, min_step):
        return False
    *seen, new = stops
    # A bracket never repeats a setting.
    if any(abs(new - v) <= SAME_EXPOSURE_STOPS for v in seen):
        return True
    # Light drifting between sweep positions: jumps from the top of the
    # range most of the way back down.
    spread = max(seen) - min(seen)
    return len(seen) >= 3 and seen[-1] - new >= 0.75 * spread


def shot_time(fr: Frame) -> float:
    """When the picture was taken. The file date is only a stand-in for
    files with no capture time: copying or processing a file can change it."""
    return fr.capture_time if fr.capture_time is not None else fr.mtime


def is_slow_series(frames, slower_than: float) -> bool:
    """Whether any shutter speed in a series is longer than
    slower_than seconds. False when the check is off (0) or unknown."""
    times = [fr.exposure_time for fr in frames if fr.exposure_time]
    return bool(slower_than > 0 and times and max(times) > slower_than * 1.001)


def _repeats_a_setting(frames) -> bool:
    stops = exposure_stops(frames)
    return stops is not None and count_exposures(stops) < len(frames)


def _split_off_repeats(frames, min_step: float) -> list:
    """A bracket never repeats a setting, so frames ahead of one that do are
    something else: panorama sweeps, or what was kept from earlier brackets."""
    for i in range(len(frames)):
        if not _repeats_a_setting(frames[i:]):
            if i and is_exposure_bracket(frames[i:], min_step):
                return [frames[:i], frames[i:]]
            break
    return [frames]


def group_into_sets(raws, gap_seconds: float, min_step: float = DEFAULT_MIN_STEP):
    """Group raw frames into bracket sets by capture-time proximity, then
    split where the next bracket starts (see _new_bracket_starts) or, without
    EXIF exposure data, on a sudden brightness drop -- AEB brackets fired back to
    back with too little pause to separate by timestamp alone still show a
    clear ramp reset (dark end of one bracket to dark start of the next) --
    on a change of camera_tag, so two cameras' frames that happen to
    interleave in time are never merged into one set, on a change of
    orientation (landscape vs portrait), so a camera rotated between shots
    -- e.g. mid-panorama -- never has a portrait frame merged into an
    otherwise-landscape set or vice versa, and on a change of focal length
    (when both frames have a readable one), since a real AEB bracket is
    never shot mid-zoom."""
    frames_sorted = sorted(raws, key=shot_time)
    time_runs, current = [], []
    for fr in frames_sorted:
        # Measured from the previous start, less twice its shutter time: the
        # exposure itself, then long-exposure noise reduction, which takes as
        # long again before the next frame can begin.
        if current and (shot_time(fr) - shot_time(current[-1])
                        - 2 * (current[-1].exposure_time or 0)) > gap_seconds:
            time_runs.append(current)
            current = []
        current.append(fr)
    if current:
        time_runs.append(current)

    sets = []
    for run in time_runs:
        sub, cur = [], [run[0]]
        for prev, fr in zip(run, run[1:]):
            reset = _new_bracket_starts(cur, fr, min_step)
            if reset is None:
                reset = (
                    prev.mean_brightness > 0
                    and fr.mean_brightness < prev.mean_brightness * BRIGHTNESS_RESET_RATIO
                )
            camera_changed = camera_tag(prev.path) != camera_tag(fr.path)
            orientation_changed = (
                prev.orientation != fr.orientation
                or (prev.width, prev.height) != (fr.width, fr.height)
            )
            focal_changed = (
                prev.focal_length_mm is not None and fr.focal_length_mm is not None
                and round(prev.focal_length_mm, 1) != round(fr.focal_length_mm, 1)
            )
            if reset or camera_changed or orientation_changed or focal_changed:
                sub.append(cur)
                cur = []
            cur.append(fr)
        sub.append(cur)
        sets.extend(sub)
    return [part for g in sets for part in _split_off_repeats(g, min_step)]


def choose_keeper(frames, recoverable_clip_pct: float):
    """Pick the best frame: among the frames tied for best exposure, the
    SHARPEST one.

    "Best exposure" is picked first, same as before: the brightest frame
    whose clipped-highlight area still stays within recoverable_clip_pct
    -- i.e. push exposure as far right as the clipping budget allows
    (ETTR) -- or, if every frame exceeds the budget (a genuinely
    high-contrast scene), whichever frame clips least.

    Sharpness only breaks ties *within* a band around that best exposure
    value (BRIGHTNESS_TIE_BAND gray levels, or CLIP_PCT_TIE_BAND
    percentage points in the over-budget fallback) -- it never overrides
    a real exposure difference. This was a deliberate, considered choice,
    not an oversight: sharpness here is a Laplacian-variance measure on
    the frame's embedded preview, and that measure is itself confounded
    by brightness -- a genuinely darker frame in an ordinary AEB bracket
    reads as "less sharp" simply because there's less visible contrast in
    its shadows, with no connection to actual focus. Letting sharpness
    compete across the *whole* set would risk this picking a darker,
    worse-exposed frame from a real exposure bracket for the wrong
    reason. Restricting it to a tie band sidesteps that: frames within
    the band are close enough in brightness that the confound is small,
    so a real sharpness difference there is much more likely to reflect
    an actual focus/shake difference between frames than an exposure
    artifact.

    This matters most for close-exposure sets scanned with
    tiebreak_close_groups on (see scan_folder) -- a safety/focus bracket
    or burst where every frame sits in essentially the same exposure band
    by nature, so without this, exposure gave almost no real signal and
    the keeper was picked close to arbitrarily, with sharpness -- despite
    being scored on every frame -- never once considered."""
    within_budget = [fr for fr in frames if fr.clip_hi_pct <= recoverable_clip_pct]
    stops = exposure_stops(frames)
    if within_budget and stops is not None and max(stops) - min(stops) <= SAME_EXPOSURE_STOPS:
        # Same camera settings: a brightness difference comes from framing or
        # light, not from a better exposure, so only sharpness decides.
        return max(within_budget, key=lambda fr: fr.sharpness)
    if within_budget:
        best = max(fr.mean_brightness for fr in within_budget)
        tied = [fr for fr in within_budget if best - fr.mean_brightness <= BRIGHTNESS_TIE_BAND]
    else:
        best = min(fr.clip_hi_pct for fr in frames)
        tied = [fr for fr in frames if fr.clip_hi_pct - best <= CLIP_PCT_TIE_BAND]
    return max(tied, key=lambda fr: fr.sharpness)


def load_existing_decisions(folder: Path, progress_cb: ProgressCB = None) -> Optional[dict]:
    """Read this folder's _bracket_decisions.json if one is already
    sitting there (e.g. from a previous scan), else None. A corrupt file
    is treated the same as no file -- logged, not raised -- so a rescan
    never crashes over hand-editing gone wrong."""
    path = folder / DECISIONS_JSON_NAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        if progress_cb:
            progress_cb(
                f"{folder}: couldn't read existing {DECISIONS_JSON_NAME} ({e}) "
                "-- treating this as a fresh scan"
            )
        return None


def _untouched(record: dict) -> bool:
    """Whether a saved set still shows just what the tool itself proposed."""
    actions = {f.get("path"): f.get("action") for f in record.get("frames", [])}
    if record.get("held"):
        return all(a == "keep" for a in actions.values())
    suggested = record.get("suggested")
    return suggested in actions and all(
        a == ("keep" if name == suggested else "move") for name, a in actions.items())


def carry_forward_overrides(result: ScanResult, previous: dict) -> int:
    """Re-apply any hand-picked per-frame "action" from a previous
    _bracket_decisions.json onto this fresh scan result, matched by
    filename, so re-scanning a folder (e.g. after adding more photos to
    it) doesn't wipe out overrides you already made for files that were
    already reviewed -- a file with no prior record (new since the last
    scan) simply keeps its freshly computed default, ready for you to
    review. Returns how many frames were overridden, for a readable scan
    summary line.

    Mutates result.bracket_sets in place. Singles have no action to
    preserve; excluded_bursts carry a group-level "resolution" instead of
    a per-frame override -- see carry_forward_excluded_resolutions for
    that one."""
    prev_actions = {}
    for s in previous.get("sets", []):
        # A set nobody touched is not a decision -- pick it afresh.
        if _untouched(s):
            continue
        for fr in s.get("frames", []):
            prev_actions[fr["path"]] = fr.get("action")

    prev_memberships = {
        frozenset(fr["path"] for fr in s.get("frames", [])) for s in previous.get("sets", [])
    }
    n_overridden = 0
    for bset in result.bracket_sets:
        fresh = [fr.action for fr in bset.frames]
        changed = 0
        for fr in bset.frames:
            prior = prev_actions.get(fr.path.name)
            if prior in ("keep", "move") and prior != fr.action:
                fr.action = prior
                changed += 1
        # If the frames are grouped differently than last time, old picks can
        # leave a set with nothing kept. Use the fresh picks then. (All "move"
        # on the same set as before was your own choice, and stays.)
        if (all(fr.action == "move" for fr in bset.frames)
                and frozenset(fr.path.name for fr in bset.frames) not in prev_memberships):
            for fr, action in zip(bset.frames, fresh):
                fr.action = action
            changed = 0
        n_overridden += changed
    return n_overridden


def carry_forward_excluded_resolutions(result: ScanResult, previous: dict) -> int:
    """Re-apply any hand-picked "resolution" ("leave_alone" or
    "archive_best") from a previous _bracket_decisions.json onto this
    fresh scan's excluded_bursts, so re-scanning a folder doesn't reset an
    already-reviewed panorama/burst group back to "leave_alone".

    Matched by the exact set of frame filenames in the group (excluded
    bursts have no per-frame overrides to key off, unlike bracket sets --
    the whole group gets one resolution), not by index, since a fresh
    scan's excluded_bursts are renumbered in whatever order group_into_sets
    produces them in, which an added-or-removed file elsewhere in the
    folder can shift. A group whose frame set doesn't exactly match any
    previous group (new since the last scan, or its membership changed)
    simply keeps its fresh default ("leave_alone"). Returns how many
    groups were overridden."""
    prev_by_frameset = {}
    for b in previous.get("excluded_bursts", []):
        key = frozenset(fr["path"] for fr in b.get("frames", []))
        prev_by_frameset[key] = b

    n_overridden = 0
    for burst in result.excluded_bursts:
        key = frozenset(fr.path.name for fr in burst.frames)
        previous_burst = prev_by_frameset.get(key, {})
        prior = previous_burst.get("resolution")
        # In an approved group the per-frame actions are your picks. In a
        # "leave_alone" group they are only proposals, so use the fresh ones.
        if prior == "archive_best":
            actions = {fr["path"]: fr.get("action") for fr in previous_burst.get("frames", [])}
            for fr in burst.frames:
                if actions.get(fr.path.name) in ("keep", "move"):
                    fr.action = actions[fr.path.name]
        if prior in ("leave_alone", "archive_best") and prior != burst.resolution:
            burst.resolution = prior
            n_overridden += 1
    return n_overridden


def cleanup_folder(folder: Path) -> list:
    """Remove this tool's own generated files from one folder -- the
    report, the decisions file, and the thumbnail directory -- so
    something that walks the folder (Lightroom Classic included) doesn't
    pick up the thumbnail JPEGs as real images. Never touches RAW files,
    sidecars, or the holding folder: those are real photos, not cleanup
    output. Returns the paths actually removed."""
    removed = []
    html_path = folder / REPORT_HTML_NAME
    json_path = folder / DECISIONS_JSON_NAME
    thumbs_dir = folder / THUMBS_DIR_NAME
    if html_path.exists():
        html_path.unlink()
        removed.append(html_path)
    if json_path.exists():
        json_path.unlink()
        removed.append(json_path)
    if thumbs_dir.is_dir():
        shutil.rmtree(thumbs_dir)
        removed.append(thumbs_dir)
    return removed


def discover_cleanup_folders(
    root: Path, recurse: bool, holding_name: str = DEFAULT_HOLDING_FOLDER, archive_pairs=()
) -> list:
    """Folders under root that actually hold bracket-cleaner artifacts
    (a report, a decisions file, or a thumbs dir) worth cleaning up."""
    root = root.resolve()

    def has_artifacts(folder: Path) -> bool:
        return (
            (folder / REPORT_HTML_NAME).exists()
            or (folder / DECISIONS_JSON_NAME).exists()
            or (folder / THUMBS_DIR_NAME).is_dir()
        )

    if not recurse:
        return [root] if has_artifacts(root) else []
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        _prune_walk(dirpath, dirnames, holding_name, archive_pairs)
        p = Path(dirpath)
        if has_artifacts(p):
            found.append(p)
    return sorted(found)


def read_merged_preview(path: Path) -> Optional[Image.Image]:
    """The picture to show for an existing HDR or panorama file: the file
    itself for JPEG and TIFF, else the largest preview inside a DNG. None if
    nothing can be read."""
    ext = path.suffix.lower()
    if ext not in RAW_EXTS:
        try:
            with Image.open(path) as im:
                return ImageOps.exif_transpose(im).convert("RGB")
        except Exception:
            return None
    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            flip = raw.sizes.flip
        if thumb.format.name == "JPEG":
            img = Image.open(io.BytesIO(thumb.data)).convert("RGB")
            rotate = ORIENTATION_ROTATE_FOR_FLIP.get(flip)
            return img.transpose(rotate) if rotate is not None else img
    except Exception:
        pass
    # A Lightroom merge can be beyond LibRaw; exiftool can still pull its preview.
    exe = _find_exiftool()
    if not exe:
        return None

    def _run(*args):
        return subprocess.run([exe, *args, str(path)], capture_output=True, timeout=60,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout

    best = None
    for tag in ("-JpgFromRaw", "-PreviewImage", "-OtherImage", "-ThumbnailImage"):
        try:
            img = Image.open(io.BytesIO(_run("-b", tag))).convert("RGB")
        except Exception:
            continue
        if best is None or img.width * img.height > best.width * best.height:
            best = img
    if best is not None:
        try:
            flip = {"3": Image.Transpose.ROTATE_180, "6": Image.Transpose.ROTATE_270,
                    "8": Image.Transpose.ROTATE_90}.get(_run("-s3", "-n", "-Orientation").decode().strip())
        except Exception:
            flip = None
        if flip is not None:
            best = best.transpose(flip)
    return best


def _merged_thumbs(path: Path, thumbs_dir: Path) -> tuple:
    """(thumb_rel, large_rel) for a merged file, or ("", "") if unreadable."""
    names = (f"{path.stem}{THUMB_EXT}", f"{path.stem}{LARGE_SUFFIX}{THUMB_EXT}")
    targets = [thumbs_dir / n for n in names]
    if not all(t.exists() and t.stat().st_mtime >= path.stat().st_mtime for t in targets):
        img = read_merged_preview(path)
        if img is None:
            return "", ""
        img.save(targets[1], format="JPEG", quality=85)
        img.thumbnail(THUMB_SIZE)
        img.save(targets[0], format="JPEG", quality=85)
    return tuple(f"{THUMBS_DIR_NAME}/{n}" for n in names)


def _reclip(fr: Frame, preview_path: Path) -> None:
    try:
        with Image.open(preview_path) as im:
            rgb = np.array(im.convert("RGB"))
    except Exception:
        return    # keeps the old figure, and tries again next scan
    fr.clip_hi_pct = clipped_highlights_pct(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    fr.clip_v = CLIP_VERSION


def _keep_large_previews_for(shown, singles, thumbs_dir: Path) -> None:
    """Full-size previews are megabytes each, so keep them only for frames that
    can be enlarged in the report."""
    for fr in singles:
        (thumbs_dir / f"{fr.path.stem}{LARGE_SUFFIX}{THUMB_EXT}").unlink(missing_ok=True)
        fr.large_dropped = fr.large_dropped or bool(fr.large_rel)
        fr.large_rel = ""
    for fr in shown:
        if fr.large_dropped:    # was a single on an earlier scan
            scored = score_frame(fr.path)
            if isinstance(scored, tuple) and scored[0].preview is not None:
                name = f"{fr.path.stem}{LARGE_SUFFIX}{THUMB_EXT}"
                scored[0].preview.save(thumbs_dir / name, format="JPEG", quality=85)
                fr.large_rel = f"{THUMBS_DIR_NAME}/{name}"
                fr.large_dropped = False
                fr.clip_hi_pct, fr.clip_v = scored[0].clip_hi_pct, CLIP_VERSION


def _set_exposure(fr: Frame, exif: Optional[dict]) -> None:
    """Copy the camera settings read from a file onto its frame. A value
    that couldn't be read leaves the frame's as it was."""
    for name in ("exposure_time", "f_number", "iso", "capture_time"):
        if exif and exif.get(name) is not None:
            setattr(fr, name, exif[name])


def scan_folder(
    folder: Path,
    gap_seconds: float = DEFAULT_GAP_SECONDS,
    recoverable_clip_pct: float = DEFAULT_RECOVERABLE_CLIP_PCT,
    progress_cb: ProgressCB = None,
    tiebreak_close_groups: bool = False,
    hold_doubtful: bool = False,
    skip_slower_than: float = DEFAULT_SKIP_SLOWER_THAN,
    long_exposures: str = "skip",
    min_step: float = DEFAULT_MIN_STEP,
) -> ScanResult:
    """Scan one folder (not its subfolders) for bracket sets, score every
    frame, pick a keeper per set, and write the report/decisions/thumbs
    into that folder. Returns the ScanResult even if nothing was found
    (n_raw == 0) -- callers decide whether that's worth reporting.

    If this folder already has a _bracket_decisions.json from a previous
    scan: a "skip_folder": true in it short-circuits everything (nothing
    is read, scored, or rewritten -- see ScanResult.skipped); otherwise,
    any frame that was already reviewed last time keeps its hand-picked
    "action" across this rescan (see carry_forward_overrides), so adding
    more photos to an already-reviewed folder and scanning again only
    asks you to review what's new.

    tiebreak_close_groups: when a time-clustered group's brightness
    spread falls under MIN_BRACKET_SPREAD_RATIO (so it isn't a confident
    AEB bracket -- more likely a panorama sweep or same-exposure burst),
    the default is to leave every frame in it alone. Turning this on
    picks one "best" frame from it anyway and moves the rest, same as a
    real bracket -- useful when you can see by eye that one frame in a
    close-exposure group is clearly the keeper, but it comes with the
    real risk of wrongly culling frames from an actual panorama, since
    this tool has no way to tell the two apart by exposure alone.

    Per-file scoring runs on a small thread pool (rawpy/cv2/numpy mostly
    release the GIL for their C-level work), and reuses a previous scan's
    scores for any file whose mtime/size haven't changed since (and whose
    thumbnail JPEG is still on disk) -- a rescan of an already-reviewed
    folder only re-decodes files that are actually new or changed."""
    folder = folder.resolve()
    existing = load_existing_decisions(folder, progress_cb)
    if existing and existing.get("skip_folder"):
        if progress_cb:
            progress_cb(f"{folder}: skipped (marked \"don't process this folder\") -- left untouched")
        return ScanResult(folder=folder, skipped=True)

    raws, merges = find_raw_files(folder)
    result = ScanResult(folder=folder, n_raw=len(raws), n_merges=len(merges))
    if not raws:
        return result

    if progress_cb:
        progress_cb(f"{folder}: scoring {len(raws)} frame(s)...")

    thumbs_dir = folder / THUMBS_DIR_NAME
    thumbs_dir.mkdir(exist_ok=True)
    # .jpg thumbnails from before 1.6.1, which Lightroom would import.
    for old in thumbs_dir.glob("*.jpg"):
        old.unlink()
    frame_cache = (existing or {}).get("frame_cache", {})

    def _cache_hit(p: Path, st) -> Optional[dict]:
        thumb_path = thumbs_dir / f"{p.stem}{THUMB_EXT}"
        cached = frame_cache.get(p.name)
        large_path = thumbs_dir / f"{p.stem}{LARGE_SUFFIX}{THUMB_EXT}"
        if (
            cached
            and "width" in cached    # older entries have no dimensions
            and cached.get("mtime") == st.st_mtime
            and cached.get("size_bytes") == st.st_size
            and thumb_path.exists()
            and "has_large" in cached
            and (not cached["has_large"] or large_path.exists())
        ):
            return cached
        return None

    # One stat() per file up front, reused for both the cache check and the
    # scoring pass below, so files whose cache is still valid are never
    # touched again. Only genuine cache misses get a (batched) exiftool
    # focal-length lookup -- an unchanged file costs nothing extra here.
    stats = {p: p.stat() for p in raws}
    cache_hits = {p: _cache_hit(p, stats[p]) for p in raws}
    cache_miss_paths = [p for p in raws if cache_hits[p] is None]
    # Older cache entries lack exposure settings or capture time: read those too.
    exif_map = read_exif_batch(
        [p for p in raws if cache_hits[p] is None or cache_hits[p].get("exposure_time") is None
         or cache_hits[p].get("capture_time") is None]
    )

    if not _find_exiftool() and progress_cb:
        progress_cb("WARNING: exiftool not found, so camera settings can't be read "
                    "and nothing will be treated as a bracket.")

    def _score_one(p: Path):
        thumb_name = f"{p.stem}{THUMB_EXT}"
        thumb_path = thumbs_dir / thumb_name
        cached = cache_hits[p]
        if cached:
            st = stats[p]
            fr = Frame(
                path=p, mtime=st.st_mtime, size_bytes=st.st_size,
                sharpness=cached.get("sharpness", 0.0),
                mean_brightness=cached.get("mean_brightness", 0.0),
                clip_hi_pct=cached.get("clip_hi_pct", 0.0),
                clip_lo_pct=cached.get("clip_lo_pct", 0.0),
                orientation=cached.get("orientation", "landscape"),
                focal_length_mm=cached.get("focal_length_mm"),
                content_hash=cached.get("content_hash", 0),
                exposure_time=cached.get("exposure_time"),
                f_number=cached.get("f_number"),
                iso=cached.get("iso"),
                capture_time=cached.get("capture_time"),
                width=cached.get("width"),
                height=cached.get("height"),
                large_dropped=cached.get("large_dropped", False),
                clip_v=cached.get("clip_v", 1),
            )
            _set_exposure(fr, exif_map.get(p.name))
            fr.thumb_rel = f"{THUMBS_DIR_NAME}/{thumb_name}"
            if cached.get("has_large"):
                fr.large_rel = f"{THUMBS_DIR_NAME}/{p.stem}{LARGE_SUFFIX}{THUMB_EXT}"
                if fr.clip_v < CLIP_VERSION:    # measure again from the saved preview
                    _reclip(fr, thumbs_dir / f"{p.stem}{LARGE_SUFFIX}{THUMB_EXT}")
            return fr
        exif = exif_map.get(p.name)
        scored_result = score_frame(p, focal_length_mm=(exif or {}).get("focal_length_mm"))
        if isinstance(scored_result, tuple):
            fr, small_img = scored_result
            small_img.save(thumb_path, format="JPEG", quality=85)
            fr.thumb_rel = f"{THUMBS_DIR_NAME}/{thumb_name}"
            if fr.preview is not None:
                large_name = f"{p.stem}{LARGE_SUFFIX}{THUMB_EXT}"
                fr.preview.save(thumbs_dir / large_name, format="JPEG", quality=85)
                fr.large_rel = f"{THUMBS_DIR_NAME}/{large_name}"
                fr.preview = None
        else:
            fr = scored_result
        _set_exposure(fr, exif)
        return fr

    max_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        scored = list(executor.map(_score_one, raws))

    settled = _settled_frames(folder, existing or {})
    result.settled = settled
    groups = group_into_sets([fr for fr in scored if fr.path.name not in settled], gap_seconds, min_step)
    groups += [[fr] for fr in scored if fr.path.name in settled]

    bracket_sets, singles, excluded_bursts = [], [], []
    set_idx = 0
    excluded_idx = 0
    for g in groups:
        if len(g) < 2:
            singles.extend(g)
            continue

        slow = is_slow_series(g, skip_slower_than)
        if slow and long_exposures == "skip":
            singles.extend(g)    # kept, and never listed for review
            result.n_slow_series += 1
            continue
        if not slow and long_exposures == "only" and skip_slower_than > 0:
            singles.extend(g)
            result.n_fast_series += 1
            continue

        brightest_val = max(fr.mean_brightness for fr in g)
        spread_ratio = brightness_spread_ratio(g)

        is_close_exposure = not is_exposure_bracket(g, min_step)
        if is_close_exposure and not tiebreak_close_groups:
            # Time-clustered, but exposure barely varies -- not a
            # confident AEB bracket (a panorama sweep or same-exposure
            # burst). Still propose a keeper (near-identical exposure
            # means every frame sits in one tie band, so choose_keeper
            # picks on sharpness alone) -- but it's only a proposal.
            # Nothing is moved unless Neil explicitly flips this group's
            # resolution to "archive_best" in the report; a fresh scan
            # always defaults to "leave_alone", same as before this
            # feature existed.
            keeper = choose_keeper(g, recoverable_clip_pct)
            for fr in g:
                fr.action = "keep" if fr is keeper else "move"
            excluded_idx += 1
            classification, max_dist = classify_close_exposure_group(g)
            excluded_bursts.append(ExcludedBurst(
                frames=g, spread_ratio=spread_ratio, index=excluded_idx,
                classification=classification, max_content_hash_distance=max_dist,
                suggested=keeper.path.name,
            ))
            continue

        set_idx += 1
        bset = BracketSet(index=set_idx, frames=g, close_exposure=is_close_exposure, spread_ratio=spread_ratio)

        # does a merged output exist whose frame number exactly matches a
        # frame in this set? (named after the first frame of a bracket,
        # or occasionally the first/last frame of a whole multi-bracket
        # HDR panorama run -- either way this set's own keeper is still
        # picked independently; the merge is only noted for reference.)
        for m in merges:
            target_num = frame_number(m)
            if target_num and any(frame_number(fr.path) == target_num for fr in g):
                bset.merged_file = bset.merged_file or m
                bset.merged_views.append((m.name, *_merged_thumbs(m, thumbs_dir)))

        _set_pick(bset, choose_keeper(g, recoverable_clip_pct), recoverable_clip_pct)
        bracket_sets.append(bset)

    for fr in singles:
        fr.action = "keep"

    match_panorama_runs(bracket_sets, recoverable_clip_pct)

    _keep_large_previews_for(
        [fr for s in bracket_sets for fr in s.frames] + [fr for b in excluded_bursts for fr in b.frames],
        singles, thumbs_dir)

    result.bracket_sets = bracket_sets
    result.singles = singles
    result.excluded_bursts = excluded_bursts

    n_overridden = carry_forward_overrides(result, existing) if existing else 0
    n_resolutions_kept = carry_forward_excluded_resolutions(result, existing) if existing else 0

    # A doubtful set is held under "Your call" with nothing marked. A
    # long-exposures-only pass is for reviewing, so Scan and Apply holds it all.
    def _should_hold(bset):
        return bool(hold_reason(bset)) or (hold_doubtful and long_exposures == "only")

    if any(_should_hold(b) for b in bracket_sets):
        reviewed = {
            fr["path"]
            for s in (existing or {}).get("sets", [])
            if not _untouched(s)
            for fr in s.get("frames", [])
        }
        for bset in bracket_sets:
            if _should_hold(bset) and not any(fr.path.name in reviewed for fr in bset.frames):
                bset.held = True
                for fr in bset.frames:
                    fr.action = "keep"

    result.html_path = folder / REPORT_HTML_NAME
    result.json_path = folder / DECISIONS_JSON_NAME
    build_report(result, applying_now=hold_doubtful)
    if progress_cb:
        excluded_note = f", {len(excluded_bursts)} pano/burst group(s) left alone" if excluded_bursts else ""
        override_note = f", kept {n_overridden} previous override(s)" if n_overridden else ""
        if n_resolutions_kept:
            override_note += f", kept {n_resolutions_kept} previous pano/burst decision(s)"
        if result.n_slow_series:
            excluded_note += f", {result.n_slow_series} long-exposure series skipped"
        if result.n_fast_series:
            excluded_note += f", {result.n_fast_series} faster series skipped"
        progress_cb(
            f"{folder}: {len(bracket_sets)} bracket set(s), {len(singles)} file(s) left alone"
            f"{excluded_note}{override_note}"
        )
    return result


def human_size(num_bytes: int) -> str:
    """Approximate, human-readable size, e.g. 1_500_000_000 -> '1.40 GB'."""
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.1f} MB"
    if num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.0f} KB"
    return f"{num_bytes} B"


# JavaScript embedded in every report, making its per-frame checkboxes
# (and the folder-level "don't process this folder" checkbox) live.
#
# Two modes, detected from location.protocol:
#
# - Server mode (page served over http:// by bracket_cleaner.server):
#   on load, fetches this folder's _current_ _bracket_decisions.json
#   from the server (GET /__decisions__) and syncs every checkbox to
#   that -- so reloading the page always shows the true on-disk state,
#   not the scan-time snapshot baked into the HTML. "Save my overrides"
#   POSTs the updated JSON straight to /__save__, which the server
#   writes directly to the exact decisions file for this folder. No
#   dialog, no guessing whether it actually landed -- the response
#   confirms the exact path written.
#
# - File mode (page opened directly as a local file, no server): works
#   from the snapshot embedded in the page at scan time (see the
#   <script type="application/json" id="decisions-data"> tag
#   build_report writes). "Save my overrides" tries
#   window.showSaveFilePicker (lets you pick where to save, e.g.
#   straight back over the original -- Chrome/Edge only) and falls back
#   to a plain download otherwise, which you then move into place
#   yourself.
#
# Either way, excluded_bursts aren't covered by checkboxes -- hand-edit
# the JSON for those.
#
# Built as a plain string (not an f-string) so its many literal { }
# braces need no doubling; only the __DECISIONS_JSON__ placeholder is
# substituted in, via str.replace, when build_report writes the page.
REPORT_SCRIPT = """
<script type="application/json" id="decisions-data">__DECISIONS_JSON__</script>
<script>
(function () {
  let decisions = JSON.parse(document.getElementById('decisions-data').textContent);
  const serverMode = location.protocol === 'http:' || location.protocol === 'https:';
  // This page's own folder, relative to the server root -- e.g. a page
  // at /2016-10-25 Thacher Park/_bracket_report.html has rel
  // "/2016-10-25 Thacher Park". Only meaningful in server mode.
  const rel = decodeURIComponent(location.pathname).replace(/\\/[^\\/]*$/, '');

  function humanSize(bytes) {
    if (bytes >= 1e9) return (bytes / 1e9).toFixed(2) + ' GB';
    if (bytes >= 1e6) return (bytes / 1e6).toFixed(1) + ' MB';
    if (bytes >= 1e3) return (bytes / 1e3).toFixed(0) + ' KB';
    return bytes + ' B';
  }

  const groups = Array.from(document.querySelectorAll('.group:not([data-done])'));

  function boxes(group) { return Array.from(group.querySelectorAll('.keep-box')); }

  // Nothing ticked means undecided, so everything stays. Ticked frames stay
  // and the rest move. "Move all" is the only way to move a whole group.
  function movedBoxes(group) {
    const all = boxes(group);
    if (group.dataset.moveAll) return all;
    if (!all.some(function (cb) { return cb.checked; })) return [];
    return all.filter(function (cb) { return !cb.checked; });
  }

  function paint(group) {
    const moved = movedBoxes(group);
    const all = boxes(group);
    const undecided = !group.dataset.moveAll && !all.some(function (cb) { return cb.checked; });
    all.forEach(function (cb) {
      const frame = cb.closest('.frame');
      const isMoved = moved.indexOf(cb) !== -1;
      const suggested = cb.dataset.path === group.dataset.suggested;
      const label = frame.querySelector('.label');
      label.textContent = isMoved ? 'move \u2192 holding'
        : undecided ? (suggested ? 'suggested' : 'stays') : 'KEEP';
      const color = !isMoved && (!undecided || suggested) ? '#2e7d32' : '#888';
      label.style.color = color;
      frame.querySelector('img').style.borderColor = color;
    });
    group.querySelector('.group-status').textContent = moved.length
      ? (moved.length === all.length ? 'All ' + all.length : moved.length + ' of ' + all.length) + ' will move.'
      : 'Nothing here will move.';
  }

  function recompute() {
    const skipCb = document.getElementById('skip-folder-checkbox');
    const skipped = skipCb && skipCb.checked;
    let bytes = 0;
    const counts = { brackets: 0, your_call: 0, panos: 0 };
    groups.forEach(function (group) {
      paint(group);
      if (skipped) return;
      movedBoxes(group).forEach(function (cb) {
        bytes += parseInt(cb.dataset.size, 10) || 0;
        counts[group.closest('.tab').dataset.tab] += 1;
      });
    });
    const el = document.getElementById('live-count');
    if (el) {
      el.textContent = skipped
        ? 'This whole folder is marked to skip -- nothing will be moved here on Apply.'
        : 'Marked to move: Brackets ' + counts.brackets + ', Your call ' + counts.your_call
          + ', Panos and bursts ' + counts.panos + ' \u2192 ~' + humanSize(bytes);
    }
  }

  function findRecord(group) {
    const index = parseInt(group.dataset.index, 10);
    return group.dataset.kind === 'set'
      ? decisions.sets.find(function (s) { return s.set === index; })
      : (decisions.excluded_bursts || []).find(function (b) { return b.burst === index; });
  }

  function syncCheckboxesFromDecisions() {
    groups.forEach(function (group) {
      const record = findRecord(group);
      if (!record) return;
      const approved = group.dataset.kind === 'set' || record.resolution === 'archive_best';
      const action = {};
      record.frames.forEach(function (f) { action[f.path] = approved ? f.action : 'keep'; });
      const all = boxes(group);
      const moving = all.filter(function (cb) { return action[cb.dataset.path] === 'move'; }).length;
      delete group.dataset.moveAll;
      if (all.length && moving === all.length) group.dataset.moveAll = '1';
      all.forEach(function (cb) {
        cb.checked = moving > 0 && moving < all.length && action[cb.dataset.path] !== 'move';
      });
    });
    const skipCb = document.getElementById('skip-folder-checkbox');
    if (skipCb) skipCb.checked = !!decisions.skip_folder;
  }

  groups.forEach(function (group) {
    boxes(group).forEach(function (cb) {
      cb.addEventListener('change', function () {
        delete group.dataset.moveAll;
        recompute();
      });
    });
    function button(selector, ticked, moveAll) {
      group.querySelector(selector).addEventListener('click', function () {
        delete group.dataset.moveAll;
        if (moveAll) group.dataset.moveAll = '1';
        boxes(group).forEach(function (cb) { cb.checked = ticked(cb); });
        recompute();
      });
    }
    button('.group-all-keep', function () { return true; }, false);
    button('.group-keep-suggested', function (cb) { return cb.dataset.path === group.dataset.suggested; }, false);
    button('.group-all-move', function () { return false; }, true);
  });

  function showTab(name) {
    document.querySelectorAll('.tab').forEach(function (tab) { tab.hidden = tab.dataset.tab !== name; });
    document.querySelectorAll('.tab-btn').forEach(function (btn) {
      btn.classList.toggle('active', btn.dataset.tab === name);
    });
    try { sessionStorage.setItem('bracketTab', name); } catch (e) {}
  }
  document.querySelectorAll('.tab-btn').forEach(function (btn) {
    btn.addEventListener('click', function () { showTab(btn.dataset.tab); });
  });
  let startTab = null;
  try { startTab = sessionStorage.getItem('bracketTab'); } catch (e) {}
  showTab(startTab || 'brackets');

  // Click a thumbnail to enlarge it, click the picture again for full size.
  // Arrows (buttons or keys) step through the same group, K ticks "keep",
  // Esc or a click outside the picture closes.
  let viewer = null;
  function closeViewer() {
    if (viewer) { viewer.overlay.remove(); viewer = null; }
  }

  function element(tag, css, text) {
    const el = document.createElement(tag);
    el.style.cssText = css;
    if (text) el.textContent = text;
    return el;
  }

  function openViewer(img) {
    closeViewer();
    const group = img.closest('.group');
    const images = Array.from((group || document).querySelectorAll('.frame img'));
    const overlay = element('div', 'position:fixed;inset:0;background:rgba(0,0,0,.94);z-index:10;'
      + 'display:flex;flex-direction:column;');
    overlay.className = 'viewer';
    const scroller = element('div', 'flex:1;min-height:0;overflow:auto;display:flex;cursor:zoom-out');
    const big = element('img', '');
    const bar = element('div', 'display:flex;gap:1em;align-items:center;justify-content:center;padding:.5em');
    const button = 'font-size:1.6em;padding:.1em .9em;cursor:pointer';
    const prev = element('button', button, '\\u2190');
    const next = element('button', button, '\\u2192');
    const caption = element('div', 'min-width:24em;text-align:center');
    const keep = element('button', 'padding:.4em 1em;cursor:pointer');
    bar.append(prev, caption, keep, next);
    scroller.appendChild(big);
    overlay.append(scroller, bar);
    document.body.appendChild(overlay);
    viewer = { overlay: overlay, index: images.indexOf(img), full: false, wanted: 0 };

    function size() {
      big.style.cssText = viewer.full
        ? 'margin:auto;max-width:none;flex:none;align-self:flex-start;cursor:zoom-out'
        : 'margin:auto;max-height:100%;max-width:100%;object-fit:contain;min-height:0;cursor:zoom-in';
    }
    function describe() {
      const frame = images[viewer.index].closest('.frame');
      const text = function (sel) { const el = frame.querySelector(sel); return el ? el.textContent : ''; };
      const cb = frame.querySelector('.keep-box');
      caption.textContent = [(viewer.index + 1) + ' of ' + images.length, text('.name'),
        text('.settings'), cb ? text('.label') : 'merged file'].filter(Boolean).join('  \\u00b7  ');
      keep.hidden = !cb;
      if (cb) keep.textContent = (cb.checked ? '\\u2611' : '\\u2610') + ' keep (K)';
    }
    // The picture on screen stays until the next one has loaded, and at full
    // size the same spot stays in view.
    function show(index) {
      const count = images.length;
      index = (index + count) % count;
      const ticket = ++viewer.wanted;
      const src = images[index].dataset.large || images[index].src;
      const loader = new Image();
      loader.onload = loader.onerror = function () {
        if (!viewer || ticket !== viewer.wanted) return;
        const left = scroller.scrollLeft, top = scroller.scrollTop;
        viewer.index = index;
        big.src = src;
        const restore = function () { scroller.scrollLeft = left; scroller.scrollTop = top; };
        restore();
        big.onload = restore;
        describe();
      };
      loader.src = src;
    }
    function toggleKeep() {
      const cb = images[viewer.index].closest('.frame').querySelector('.keep-box');
      if (cb) { cb.click(); describe(); }
    }

    big.addEventListener('click', function (e) {
      e.stopPropagation();
      const x = e.offsetX / big.clientWidth, y = e.offsetY / big.clientHeight;
      viewer.full = !viewer.full;
      size();
      if (viewer.full) {
        scroller.scrollLeft = x * big.clientWidth - scroller.clientWidth / 2;
        scroller.scrollTop = y * big.clientHeight - scroller.clientHeight / 2;
      }
    });
    scroller.addEventListener('click', closeViewer);
    prev.addEventListener('click', function () { show(viewer.index - 1); });
    next.addEventListener('click', function () { show(viewer.index + 1); });
    keep.addEventListener('click', toggleKeep);
    viewer.key = function (e) {
      if (e.key === 'Escape') closeViewer();
      else if (e.key === 'ArrowLeft') show(viewer.index - 1);
      else if (e.key === 'ArrowRight') show(viewer.index + 1);
      else if (e.key === 'k' || e.key === 'K') toggleKeep();
      else return;
      e.preventDefault();
    };
    size();
    big.src = img.dataset.large || img.src;
    describe();
  }

  document.querySelectorAll('.frame img').forEach(function (img) {
    img.style.cursor = 'zoom-in';
    img.addEventListener('click', function () { openViewer(img); });
  });
  document.addEventListener('keydown', function (e) {
    if (viewer && !e.ctrlKey && !e.metaKey && !e.altKey) viewer.key(e);
  });
  const skipCbInit = document.getElementById('skip-folder-checkbox');
  if (skipCbInit) skipCbInit.addEventListener('change', recompute);

  const shade = document.createElement('style');
  shade.textContent = '.tab .bracket-set:nth-child(even of .group:not([data-done])) { background:#292929; }';
  document.head.appendChild(shade);

  // One button for every untouched "Your call" set. Panoramas are left out:
  // there every frame is usually wanted.
  const waiting = groups.filter(function (g) { return g.closest('.tab').dataset.tab === 'your_call'; });
  const tabBar = document.querySelector('.tabs');
  if (tabBar && waiting.length) {
    const all = document.createElement('button');
    all.type = 'button';
    all.className = 'tab-btn keep-all-suggested';
    all.textContent = 'Keep suggested: all Your call';
    all.style.marginLeft = '2em';
    all.addEventListener('click', function () {
      let n = 0;
      waiting.forEach(function (g) {
        if (g.textContent.includes('share an exposure') || g.dataset.moveAll || boxes(g).some(function (cb) { return cb.checked; })) return;
        g.querySelector('.group-keep-suggested').click();
        n += 1;
      });
      showTab('your_call');
      all.textContent = 'Ticked ' + n + ' set(s): review, then Save';
    });
    tabBar.appendChild(all);
  }

  function setStatus(text) {
    const el = document.getElementById('save-status');
    if (el) el.textContent = text;
  }

  syncCheckboxesFromDecisions();

  if (serverMode) {
    fetch('/__decisions__?rel=' + encodeURIComponent(rel))
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (data) {
          decisions = data;
          syncCheckboxesFromDecisions();
          setStatus('Loaded current picks from disk.');
        }
        recompute();
      })
      .catch(function () { recompute(); });
  } else {
    recompute();
  }

  async function saveEdits() {
    groups.forEach(function (group) {
      const record = findRecord(group);
      if (!record) return;
      const moved = movedBoxes(group).map(function (cb) { return cb.dataset.path; });
      if (group.dataset.kind === 'burst') {
        record.resolution = moved.length ? 'archive_best' : 'leave_alone';
      }
      record.frames.forEach(function (f) {
        // An untouched burst keeps the proposal in the file for next time.
        f.action = group.dataset.kind === 'burst' && !moved.length
          ? (f.path === group.dataset.suggested ? 'keep' : 'move')
          : (moved.indexOf(f.path) !== -1 ? 'move' : 'keep');
      });
    });
    const skipCb = document.getElementById('skip-folder-checkbox');
    decisions.skip_folder = !!(skipCb && skipCb.checked);

    const text = JSON.stringify(decisions, null, 2);
    const filename = '_bracket_decisions.json';

    if (serverMode) {
      try {
        const resp = await fetch('/__save__?rel=' + encodeURIComponent(rel), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: text,
        });
        const data = await resp.json();
        if (resp.ok && data.ok) {
          setStatus('Saved to ' + data.path + ' (' + new Date().toLocaleTimeString() + ').');
        } else {
          setStatus('Save failed: ' + (data.error || resp.status));
        }
      } catch (e) {
        setStatus('Save failed: ' + e);
      }
      return;
    }

    if (window.showSaveFilePicker) {
      try {
        const handle = await window.showSaveFilePicker({ suggestedName: filename });
        const writable = await handle.createWritable();
        await writable.write(text);
        await writable.close();
        setStatus('Saved. Run the apply step whenever you are ready.');
        return;
      } catch (e) {
        // cancelled or unsupported in this context -- fall through
      }
    }

    const blob = new Blob([text], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setStatus('Downloaded ' + filename + ' -- move it into this folder, overwriting the original, before you run Apply.');
  }

  const btn = document.getElementById('save-edits-btn');
  if (btn) btn.addEventListener('click', saveEdits);
})();
</script>
"""


def lightroom_link(folder: Path, frames) -> str:
    """A link the Show in Lightroom plugin answers by selecting these photos."""
    names = "".join(f"&amp;n={quote(fr.path.name, safe='')}" for fr in frames)
    return (f'<a class="lr-link" style="color:#64b5f6" '
            f'href="lightroom://com.nrs.showinlrc/show?d={quote(str(folder), safe="")}{names}">'
            f'Show in Lightroom</a>')


def build_report(result: ScanResult, applying_now: bool = False) -> None:
    """Write _bracket_report.html and _bracket_decisions.json for one
    already-scanned ScanResult."""
    folder = result.folder
    sets = result.bracket_sets
    singles = result.singles

    decisions = {"_comment": (
        "Edit \"action\" to \"keep\" or \"move\" for any frame you want to "
        "flip, then re-apply. Do not edit set numbers or paths. "
        "excluded_bursts each carry a group-level \"resolution\": "
        "\"leave_alone\" (the default -- apply ignores this group entirely, "
        "whatever any individual frame's \"action\" says) or \"archive_best\" "
        "(apply moves every frame in the group marked \"move\", keeping the "
        "one marked \"keep\" -- same proposed keeper a real bracket set "
        "would get). Flip resolution only for a group you've actually "
        "looked at; its \"classification\" hint is not reliable enough to "
        "trust on its own. "
        "Or just check/uncheck boxes in _bracket_report.html and use its "
        "\"Save my overrides\" button instead of hand-editing this file. "
        "skip_folder: true means ignore every frame's action here and move "
        "nothing in this folder at all -- and a rescan of a skipped folder "
        "is a no-op, nothing here is touched. Otherwise, rescanning a "
        "folder (e.g. after adding more photos to it) keeps every "
        "already-reviewed frame's action and every excluded_bursts group's "
        "resolution exactly as you left it; only frames/groups new since "
        "the last scan get a fresh default."
    ), "sets": [], "excluded_bursts": [], "approx_move_bytes": result.move_bytes,
        "skip_folder": False, "frame_cache": {}, "settled": result.settled}

    rows_html = []
    held_html = []
    for bset in sets:
        set_rows = []
        for fr in bset.frames:
            set_rows.append({
                "path": str(fr.path.name),
                "action": fr.action,
                "clip_hi_pct": round(fr.clip_hi_pct, 2),
                "clip_lo_pct": round(fr.clip_lo_pct, 2),
                "mean_brightness": round(fr.mean_brightness, 1),
                "sharpness": round(fr.sharpness, 1),
                "reason": fr.reason,
            })
        decisions["sets"].append({
            "set": bset.index,
            "merged_file": str(bset.merged_file.name) if bset.merged_file else None,
            "needs_manual_hdr_merge": bset.needs_merge,
            "close_exposure": bset.close_exposure,
            "held": bset.held,
            "repeats": bset.repeats,
            "suggested": bset.suggested,
            "frames": set_rows,
        })

        thumbs_html = ""
        for fr, ev in zip(bset.frames, ev_texts(bset.frames)):
            border = "#2e7d32" if fr.action == "keep" else "#999"
            label = "KEEP" if fr.action == "keep" else "move \u2192 holding"
            if bset.held:
                is_pick = fr.path.name == bset.suggested
                border = "#2e7d32" if is_pick else "#888"
                label = "suggested KEEP" if is_pick else "suggested archive"
            orientation_note = (
                ' &middot; <b style="color:#c9a227">portrait</b>' if fr.orientation == "portrait" else ""
            )
            thumbs_html += f"""
            <div class="frame">
              <img src="{fr.thumb_rel}" data-large="{fr.large_rel}" style="border:4px solid {border}">
              <div class="label" style="color:{border}">{label}</div>
              <div class="meta"><span class="name">{fr.path.name}</span><br>
                <span class="settings">{_settings_line(fr, ev)}</span><br>
                clip-hi {fr.clip_hi_pct:.1f}% &middot; clip-lo {fr.clip_lo_pct:.1f}%<br>
                brightness {fr.mean_brightness:.0f} &middot; sharpness {fr.sharpness:.0f}{orientation_note}
              </div>
              <label class="cb-label">
                <input type="checkbox" class="keep-box" data-path="{fr.path.name}" data-size="{fr.size_bytes}">
                keep
              </label>
            </div>"""

        sharp_note = (
            '<div class="hard-note">A darker frame is much sharper than the suggested pick, '
            'so the pick may be blurred. Click the frames to compare.</div>'
            if bset.sharper_darker else ""
        )
        merged_items = "".join(
            '<div class="frame">'
            + (f'<img src="{thumb}" data-large="{large}">' if thumb
               else '<div class="meta">(no preview could be read)</div>')
            + f'<div class="meta"><span class="name">{name}</span></div></div>'
            for name, thumb, large in bset.merged_views
        )
        merged_panel = (
            '<div class="merged-panel"><div class="merged-title">Already merged '
            f'(never moved)</div>{merged_items}</div>'
            if bset.merged_views else ""
        )
        hard_note = (
            '<div class="hard-note">High dynamic range \u2014 the kept frame sits well below this '
            'set\u2019s brightest exposure to avoid blowing highlights. Real detail likely exists up '
            'there that this single frame can\u2019t capture; consider a manual HDR merge for this set.</div>'
            if (bset.needs_merge and not bset.merged_file) else ""
        )
        blur_note = (
            '<div class="blur-note">Sharpness numbers aren\'t directly '
            'comparable across frames at different exposures (darker frames '
            'always read "less sharp") \u2014 judge focus by eye from the '
            'thumbnails, not from the sharpness number alone.</div>'
        )
        close_exposure_note = (
            f'<div class="close-note">This set did not pass the bracket test '
            f'({bset.spread_ratio:.2f}&times; spread) \u2014 this may be a panorama sweep or '
            f'same-exposure burst rather than a real bracket. A keeper was picked anyway because '
            f'tie-break is turned on; double-check this set before applying.</div>'
            if bset.close_exposure else ""
        )
        run_note = f'<div class="close-note">{bset.run_note}</div>' if bset.run_note else ""
        reason = hold_reason(bset) if bset.held else ""
        reason_note = f'<div class="excluded-note">{reason}</div>' if reason else ""
        group_toggle = """
          <div class="group-toggle">
            <button type="button" class="group-all-keep">Keep all</button>
            <button type="button" class="group-keep-suggested">Keep suggested</button>
            <button type="button" class="group-all-move">Move all</button>
          </div>"""

        (held_html if bset.held else rows_html).append(f"""
        <div class="bracket-set group" data-kind="set" data-index="{bset.index}" data-suggested="{bset.suggested}">
          <h3>Set {bset.index} &mdash; {len(bset.frames)} frames</h3>
          {lightroom_link(folder, bset.frames)}
          {run_note}
          {reason_note}
          {hard_note}
          {sharp_note}
          {close_exposure_note}
          {blur_note}
          {group_toggle}
          <div class="set-body"><div class="frames">{thumbs_html}</div>{merged_panel}</div>
          <div class="group-status"></div>
        </div>""")

    singles_html = ""
    if singles:
        names = "".join(f"<li>{fr.path.name}</li>" for fr in singles)
        singles_html = f"""
        <div class="singles">
          <h3>Not part of any bracket ({len(singles)} files, untouched)</h3>
          <ul>{names}</ul>
        </div>"""

    excluded_html = ""
    if result.excluded_bursts:
        burst_blocks = []
        for burst in result.excluded_bursts:
            decisions["excluded_bursts"].append({
                "burst": burst.index,
                "resolution": burst.resolution,
                "suggested": burst.suggested,
                "spread_ratio": round(burst.spread_ratio, 2),
                "classification": burst.classification,
                "max_content_hash_distance": burst.max_content_hash_distance,
                "frames": [
                    {
                        "path": str(fr.path.name), "action": fr.action,
                        "clip_hi_pct": round(fr.clip_hi_pct, 2),
                        "clip_lo_pct": round(fr.clip_lo_pct, 2),
                        "mean_brightness": round(fr.mean_brightness, 1),
                        "sharpness": round(fr.sharpness, 1),
                    }
                    for fr in burst.frames
                ],
            })
            thumbs_html = ""
            for fr, ev in zip(burst.frames, ev_texts(burst.frames)):
                is_keeper = fr.path.name == burst.suggested
                border = "#2e7d32" if is_keeper else "#888"
                label = "suggested" if is_keeper else "stays"
                thumbs_html += f"""
                <div class="frame">
                  <img src="{fr.thumb_rel}" data-large="{fr.large_rel}" style="border:4px solid {border}">
                  <div class="label" style="color:{border}">{label}</div>
                  <div class="meta"><span class="name">{fr.path.name}</span><br>
                    <span class="settings">{_settings_line(fr, ev)}</span><br>
                    clip-hi {fr.clip_hi_pct:.1f}% &middot; clip-lo {fr.clip_lo_pct:.1f}%<br>
                    brightness {fr.mean_brightness:.0f} &middot; sharpness {fr.sharpness:.0f}
                  </div>
                  <label class="cb-label">
                    <input type="checkbox" class="keep-box" data-path="{fr.path.name}" data-size="{fr.size_bytes}">
                    keep
                  </label>
                </div>"""
            classification_label = {
                "panorama_likely": '<b style="color:#64b5f6">looks like a panorama</b> \u2014 scene content '
                                    'drifts across the set',
                "burst_likely": '<b style="color:#c9a227">looks like a same-framing burst</b> \u2014 scene '
                                'content stays similar across the set',
                "unknown": '<b>could not classify</b> (not enough readable frames)',
            }[burst.classification]
            burst_blocks.append(f"""
            <div class="bracket-set group" data-kind="burst" data-index="{burst.index}" data-suggested="{burst.suggested}">
              <h3>{len(burst.frames)} frames shot close together, not a bracket
                ({burst.spread_ratio:.2f}&times; spread)</h3>
              {lightroom_link(folder, burst.frames)}
              <div class="excluded-note">Grouped by timing, but this isn\u2019t a confident exposure bracket \u2014
                probably a panorama sweep or a same-framing safety burst. A keeper is suggested
                (green border), but <b>nothing moves unless you say so</b>.<br>
                {classification_label} (max scene-content difference in this group:
                {burst.max_content_hash_distance}/64 bits). This classification is
                <b>not reliable yet</b> (it called a known real panorama "burst_likely" on first check)
                -- use it as a hint, not an answer; judge by the thumbnails yourself.</div>
              <div class="group-toggle">
                <button type="button" class="group-all-keep">Keep all</button>
                <button type="button" class="group-keep-suggested">Keep suggested</button>
                <button type="button" class="group-all-move">Move all</button>
              </div>
              <div class="frames">{thumbs_html}</div>
              <div class="group-status"></div>
            </div>""")
        excluded_html = "".join(burst_blocks)

    all_scored_frames = list(singles)
    for bset in sets:
        all_scored_frames.extend(bset.frames)
    for burst in result.excluded_bursts:
        all_scored_frames.extend(burst.frames)
    decisions["frame_cache"] = {
        fr.path.name: {
            "mtime": fr.mtime,
            "size_bytes": fr.size_bytes,
            "clip_hi_pct": round(fr.clip_hi_pct, 2),
            "clip_lo_pct": round(fr.clip_lo_pct, 2),
            "mean_brightness": round(fr.mean_brightness, 1),
            "sharpness": round(fr.sharpness, 1),
            "orientation": fr.orientation,
            "focal_length_mm": fr.focal_length_mm,
            "exposure_time": fr.exposure_time,
            "f_number": fr.f_number,
            "iso": fr.iso,
            "capture_time": fr.capture_time,
            "width": fr.width,
            "height": fr.height,
            "content_hash": fr.content_hash,
            "has_large": bool(fr.large_rel),
            "large_dropped": fr.large_dropped,
            "clip_v": fr.clip_v,
        }
        for fr in all_scored_frames
    }

    n_sets = len(sets)
    def _tab(name, note, body):
        empty = "<p>Nothing in this tab.</p>" if not body else ""
        return f'<div class="tab" data-tab="{name}"><p>{note}</p>{empty}{body}</div>'

    n_excluded_groups = len(result.excluded_bursts)
    tabs_html = (
        '<div class="tabs">'
        f'<button type="button" class="tab-btn" data-tab="brackets">Brackets ({len(rows_html)})</button>'
        f'<button type="button" class="tab-btn" data-tab="your_call">Your call ({len(held_html)})</button>'
        f'<button type="button" class="tab-btn" data-tab="panos">Panos and bursts ({n_excluded_groups})</button>'
        '</div>'
        + _tab("brackets", "The pick is ticked. The rest of each set moves on Apply.",
               "".join(rows_html))
        + _tab("your_call", "Nothing moves until you tick what to keep, or press a button.",
               "".join(held_html))
        + _tab("panos", "Not brackets. Nothing moves until you tick what to keep, or press a button.",
               excluded_html)
    )
    status_note = (
        "Scan and Apply: the Brackets picks are applied right after this report is written, and "
        "changing them here does not bring files back. For the other tabs, mark what you want, "
        "click Save, then Apply Moves."
        if applying_now else
        "Nothing has been moved yet."
    )
    n_hard = result.n_hard
    n_excluded = len(result.excluded_bursts)
    # Guard against a filename ever containing a literal "</script>",
    # which would otherwise prematurely close the embedded JSON block.
    report_script = _script_for(decisions)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Bracket cleanup report</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; background:#111; color:#eee; margin:2em; }}
h1 {{ font-size: 1.4em; }}
.summary {{ background:#1d1d1d; padding:1em; border-radius:8px; margin-bottom:2em; }}
.bracket-set {{ background:#1a1a1a; border-radius:8px; padding:1em; margin-bottom:1.5em; }}
.frames {{ display:flex; flex-wrap:wrap; gap:1em; }}
.frame {{ text-align:center; width:220px; }}
.frame img {{ max-width:210px; border-radius:4px; }}
.label {{ font-weight:bold; margin-top:.3em; }}
.meta {{ font-size:.8em; color:#aaa; margin-top:.2em; }}
.set-body {{ display:flex; gap:1em; align-items:flex-start; }}
.set-body .frames {{ flex:1; }}
.merged-panel {{ background:#13324a; border-radius:8px; padding:.6em; text-align:center; }}
.merged-title {{ font-weight:bold; margin-bottom:.4em; }}
.hard-note {{ background:#4a1313; padding:.5em 1em; border-radius:6px; margin-bottom:.8em; }}
.blur-note {{ background:#4a3413; padding:.5em 1em; border-radius:6px; margin-bottom:.8em; }}
.excluded-note {{ background:#2a2a1a; padding:.5em 1em; border-radius:6px; margin-bottom:.8em; }}
.close-note {{ background:#3a2a1a; padding:.5em 1em; border-radius:6px; margin-bottom:.8em; }}
.content-note {{ background:#2a1a3a; padding:.5em 1em; border-radius:6px; margin-bottom:.8em; }}
.section {{ border-top:4px solid #80cbc4; padding-top:.8em; margin-top:2em; font-size:1.2em; }}
.singles {{ background:#1a1a1a; border-radius:8px; padding:1em; color:#999; }}
.singles ul {{ columns:3; font-size:.85em; }}
.cb-label {{ display:block; margin-top:.4em; font-size:.8em; cursor:pointer; }}
.group-toggle {{ margin-bottom:.8em; }}
.group-toggle button {{ margin-right:.6em; padding:.3em .8em; font-size:.85em; cursor:pointer;
  background:#333; color:#eee; border:1px solid #555; border-radius:5px; }}
.group-toggle button:hover {{ background:#444; }}
.group-status {{ margin-top:.6em; font-size:.9em; color:#9ccc65; }}
.tabs {{ position:sticky; top:0; background:#111; padding:.6em 0; border-bottom:3px solid #80cbc4; z-index:5; }}
.tab-btn {{ margin-right:.6em; padding:.5em 1.2em; font-size:1em; cursor:pointer; background:#222; color:#eee;
  border:1px solid #555; border-radius:6px; }}
.tab-btn.active {{ background:#80cbc4; color:#111; font-weight:bold; }}
#save-edits-btn {{ margin-top:.6em; padding:.5em 1.2em; font-size:1em; cursor:pointer;
  background:#2e7d32; color:#fff; border:none; border-radius:6px; }}
#save-edits-btn:hover {{ background:#388e3c; }}
#live-count {{ margin-top:.4em; color:#9ccc65; }}
</style></head>
<body>
<h1>Bracket cleanup report &mdash; {folder}</h1>
<div class="summary">
  {n_sets} bracket set(s) found &middot; {result.n_keep} frame(s) to keep &middot;
  {result.n_move} frame(s) proposed for the holding folder (~{human_size(result.move_bytes)}) &middot;
  {len(singles)} single (non-bracket) file(s) left untouched
  {f" &middot; <b>{n_hard} set(s) flagged for manual HDR merge</b>" if n_hard else ""}
  {f" &middot; <b>{n_excluded} time-clustered group(s) left alone ({result.n_panorama_likely} likely panorama, {result.n_burst_likely} likely burst)</b>" if n_excluded else ""}
  {f" &middot; <b>{result.n_close_exposure} close-exposure set(s) tie-broken — verify these</b>" if result.n_close_exposure else ""}
  <br><br>
  {status_note} Tick "keep" on the frames you want; the others in that group move.
  With nothing ticked, the whole group stays. Then click Save. Or edit <code>{DECISIONS_JSON_NAME}</code> by
  hand if you prefer; either way, nothing changes on disk until you apply.
  <br><br>
  <label class="cb-label" style="font-size:.95em;">
    <input type="checkbox" id="skip-folder-checkbox">
    Don't process this folder at all (skip every frame here on Apply, even ones marked "move")
  </label>
  <button id="save-edits-btn">Save my overrides as updated {DECISIONS_JSON_NAME}</button>
  <div id="live-count"></div>
  <div id="save-status" style="font-size:.85em;color:#999;margin-top:.3em;"></div>
</div>
{tabs_html}
{singles_html}
</body>
{report_script}
</html>"""

    result.html_path.write_text(html, encoding="utf-8")
    result.json_path.write_text(json.dumps(json_safe(decisions), indent=2), encoding="utf-8")


def write_index(root: Path, scan_results: list) -> Optional[Path]:
    """Write a top-level index page linking to every per-folder report
    found under root, when there's more than one. Returns the index path,
    or None if there was nothing (0 or 1 folder with raw files) to index."""
    # discover_shoot_folders()/scan_folder() both resolve their root before
    # walking, so every r.html_path/r.folder below is already a resolved
    # path -- resolve here too, or a caller that passes an unresolved
    # junction/symlink root (e.g. gui.py's ScanWorker, which keeps the raw
    # folder the user picked) makes os.path.relpath()/Path.relative_to()
    # below raise ValueError the moment the resolved target happens to be
    # on a different drive letter than the unresolved junction mount point.
    root = root.resolve()
    scanned = [r for r in scan_results if r.n_raw > 0]
    if len(scanned) < 2:
        return None
    with_sets = [r for r in scanned if r.bracket_sets or r.excluded_bursts]
    n_left_out = len(scanned) - len(with_sets)
    left_out = f" {n_left_out} folder(s) with nothing to review are not listed." if n_left_out else ""

    rows = []
    for r in sorted(with_sets, key=lambda r: str(r.folder)):
        rel = quote(Path(os.path.relpath(r.html_path, root)).as_posix())
        hard = f' &middot; <b style="color:#e57373">{r.n_hard} hard</b>' if r.n_hard else ""
        excluded = (
            f' &middot; <b style="color:#c9a227">{len(r.excluded_bursts)} pano/burst</b>'
            if r.excluded_bursts else ""
        )
        rows.append(
            f'<tr><td><a href="{rel}">{r.folder.relative_to(root) if r.folder != root else "."}</a></td>'
            f'<td>{len(r.bracket_sets)} set(s)</td><td>{len(r.singles)} single(s)</td>'
            f'<td>{r.n_move} to move{hard}{excluded}</td></tr>'
        )

    html = _index_page(
        root, f"{len(with_sets)} folder(s) with groups to review.{left_out}",
        "<table>\n<tr><th>Folder</th><th>Bracket sets</th><th>Singles</th><th>Proposed moves</th></tr>\n"
        + "".join(rows) + "\n</table>")

    index_path = root / INDEX_HTML_NAME
    index_path.write_text(html, encoding="utf-8")
    return index_path


def _group_done(folder: Path, record: dict, kind: str) -> bool:
    """Whether nothing is left to do for one saved group: what was marked to
    move has gone, or the decision was to keep it all."""
    frames = record.get("frames", [])
    present = {f.get("path"): (folder / f.get("path", "")).exists() for f in frames}
    if kind == "burst" and record.get("resolution") != "archive_best":
        return False    # undecided
    if any(f.get("action") == "move" and present[f.get("path")] for f in frames):
        return False
    # A held set with everything still there and kept has not been looked at.
    return not (kind == "set" and record.get("held") and all(present.values())
                and all(f.get("action") == "keep" for f in frames))


def _settled_frames(folder: Path, previous: dict) -> dict:
    """Frames already dealt with: kept from a group whose other frames were
    moved. Dragging the moved files back undoes this."""
    settled = dict(previous.get("settled") or {})
    for kind, key in (("set", "sets"), ("burst", "excluded_bursts")):
        for record in previous.get(key, []):
            frames = record.get("frames", [])
            gone = [f["path"] for f in frames
                    if f.get("action") == "move" and not (folder / f["path"]).exists()]
            if gone and _group_done(folder, record, kind):
                settled.update({f["path"]: gone for f in frames if f["path"] not in gone})
    return {name: moved for name, moved in settled.items()
            if (folder / name).exists() and not any((folder / m).exists() for m in moved)}


def json_safe(value):
    """value with infinite and not-a-number floats made None: a browser can't
    read them, and one stops the whole report page from working."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def _script_for(decisions: dict) -> str:
    text = json.dumps(json_safe(decisions)).replace("</script", "<\\/script")
    return REPORT_SCRIPT.replace("__DECISIONS_JSON__", text)


_OLD_SCRIPT = re.compile(r'<script type="application/json" id="decisions-data">(.*?)</script>'
                         r'\s*<script>.*?</script>', re.DOTALL)


def _current_script(html: str) -> str:
    """A report from an earlier version, given today's page script."""
    if 'class="group-keep-suggested"' not in html:
        return html    # too old: its controls differ, so a rescan is needed
    try:
        return _OLD_SCRIPT.sub(lambda m: _script_for(json.loads(m.group(1))).strip(), html)
    except ValueError:
        return html


def keep_suggested(folders, undo: bool = False) -> tuple:
    """Tick the suggestion in every "Your call" set that hasn't been touched,
    or with undo, clear the ones ticked this way. Nothing is moved.
    Returns (sets changed, folders changed)."""
    n_sets = n_folders = 0
    for folder in map(Path, folders):
        path = folder / DECISIONS_JSON_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("skip_folder"):
                continue
            changed = 0
            for record in data.get("sets", []):
                frames = record.get("frames", [])
                if not record.get("held") or record.get("repeats") or not all((folder / f["path"]).exists() for f in frames):
                    continue
                pick = record.get("suggested")
                proposal = ["keep" if f["path"] == pick else "move" for f in frames]
                actions = [f.get("action") for f in frames]
                if undo:
                    if not record.pop("bulk", False) or actions != proposal:
                        continue
                    new = ["keep"] * len(frames)
                elif all(a == "keep" for a in actions) and "keep" in proposal:
                    new, record["bulk"] = proposal, True
                else:
                    continue
                for f, action in zip(frames, new):
                    f["action"] = action
                changed += 1
            if changed:
                path.write_text(json.dumps(json_safe(data), indent=2), encoding="utf-8")
                n_sets, n_folders = n_sets + changed, n_folders + 1
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return n_sets, n_folders


_GROUP_TAG = re.compile(r'(<div class="bracket-set group" data-kind="(set|burst)" data-index="(\d+)")'
                        r'(?: style="display:none" data-done="1")?')
_DONE_NOTE = re.compile(r'<p class="done-note">.*?</p>')


def _hide_done_groups(folder: Path, done: set, open_counts: dict) -> None:
    """Edit a folder's report in place so that finished groups don't show.
    Reversible: a group whose files come back shows again."""
    path = folder / REPORT_HTML_NAME
    try:
        old = path.read_text(encoding="utf-8")
    except OSError:
        return
    html = _GROUP_TAG.sub(
        lambda m: m.group(1) + (' style="display:none" data-done="1"'
                                if (m.group(2), int(m.group(3))) in done else ""), old)
    html = _current_script(html)
    for part, count in open_counts.items():
        html = re.sub(rf'(data-tab="{part}">[^<(]*\()\d+(\))', rf'\g<1>{count}\g<2>', html)
    html = _DONE_NOTE.sub("", html)
    if done:
        note = f'<p class="done-note">{len(done)} finished group(s) are hidden.</p>'
        html = html.replace('<div class="tabs">', note + '<div class="tabs">', 1)
    if html != old:
        path.write_text(html, encoding="utf-8")


def refresh_reports(root: Path, folders) -> None:
    """Bring the reports up to date with what has been moved: hide finished
    groups and list only the folders that still have something to do."""
    root = Path(root).resolve()
    rows, finished, empty = [], 0, 0
    for folder in sorted((Path(f) for f in folders), key=str):
        try:
            data = json.loads((folder / DECISIONS_JSON_NAME).read_text(encoding="utf-8"))
            if data.get("skip_folder"):
                continue
            groups = ([("set", s["set"], "your_call" if s.get("held") else "brackets", s)
                       for s in data.get("sets", [])]
                      + [("burst", b["burst"], "panos", b) for b in data.get("excluded_bursts", [])])
            done = {(kind, n) for kind, n, _, rec in groups if _group_done(folder, rec, kind)}
        except (OSError, ValueError, KeyError, TypeError):
            continue    # unreadable: applying or rescanning reports it
        counts = dict.fromkeys(APPLY_PARTS, 0)
        for kind, n, part, _ in groups:
            counts[part] += (kind, n) not in done
        _hide_done_groups(folder, done, counts)
        if any(counts.values()):
            rows.append((folder, counts))
        elif groups:
            finished += 1
        else:
            empty += 1

    index_path = root / INDEX_HTML_NAME
    if not index_path.exists():
        return
    cells = []
    for folder, counts in rows:
        try:
            name = folder.resolve().relative_to(root)
        except ValueError:
            continue
        rel = quote((name / REPORT_HTML_NAME).as_posix())
        cells.append(f'<tr><td><a href="{rel}">{name}</a></td>'
                     + "".join(f"<td>{counts[p] or ''}</td>" for p in APPLY_PARTS) + "</tr>")
    total = len(cells) + finished
    summary = f"{finished} of {total} folder(s) finished."
    if empty:
        summary += f" {empty} folder(s) with nothing to review are not listed."
    table = ('<table><tr><th>Folder</th><th>Brackets</th><th>Your call</th><th>Panos and bursts</th></tr>'
             + "".join(cells) + "</table>") if cells else "<p>Nothing left to do.</p>"
    index_path.write_text(_index_page(root, summary, table), encoding="utf-8")


_INDEX_BUTTONS = """<div id="bulk" hidden>
<p><button type="button" data-undo="0">Keep suggested: all Your call, every folder</button>
<button type="button" data-undo="1">Undo that</button> <span id="bulk-result"></span></p>
<p>This only ticks boxes. Nothing moves until you Apply with Your call ticked.</p></div>
<script>
if (location.protocol.indexOf('http') === 0) document.getElementById('bulk').hidden = false;
document.querySelectorAll('#bulk button').forEach(function (btn) {
  btn.addEventListener('click', function () {
    const out = document.getElementById('bulk-result');
    out.textContent = 'Working...';
    fetch('/__keep_suggested__?undo=' + btn.dataset.undo, {method: 'POST', headers: {'X-Bracket-Cleaner': '1'}})
      .then(function (r) { if (!r.ok) throw new Error(); return r.json(); })
      .then(function (d) { out.textContent = (btn.dataset.undo === '1' ? 'Cleared ' : 'Ticked ')
        + d.sets + ' set(s) in ' + d.folders + ' folder(s).'; })
      .catch(function () { out.textContent = 'That did not work. Open the page with Open Report.'; });
  });
});
</script>"""


def _index_page(root: Path, summary: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Bracket cleanup -- all folders</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; background:#111; color:#eee; margin:2em; }}
table {{ border-collapse: collapse; width: 100%; }}
td, th {{ padding: .5em 1em; text-align: left; border-bottom: 1px solid #333; }}
a {{ color: #80cbc4; }}
tr:nth-child(even) {{ background:#232323; }}
button {{ margin-right:.6em; padding:.5em 1.2em; font-size:1em; cursor:pointer; background:#333; color:#eee;
  border:1px solid #555; border-radius:6px; }}
</style></head>
<body>
<h1>Bracket cleanup &mdash; {root}</h1>
<p>{summary}</p>
{_INDEX_BUTTONS}
{body}
</body></html>"""


# Sidecar-file extensions that travel with a RAW frame when it's moved
# to holding -- matched by same base name, different extension (so
# "XT1A6789.RAF" pulls "XT1A6789.xmp" along with it, not "XT1A6789.acr"
# unless that's also present). .xmp is confirmed (Lightroom Classic /
# Adobe Camera Raw develop settings). The rest are other raw-processor
# sidecar formats that are harmless to check for even if never used --
# a missing file is just skipped. Extend this set for anything else.
SIDECAR_EXTS = {
    ".xmp",   # Lightroom Classic / Adobe Camera Raw develop settings
    ".acr",   # not a format I recognize by this name -- confirm with
              # Neil what writes it, kept here since checking costs
              # nothing when it's absent
    ".dop",   # DxO PhotoLab
    ".pp3",   # RawTherapee
    ".on1",   # ON1 Photo RAW
    ".aae",   # Apple Photos edit sidecar (iPhone-originated images)
    ".thm",   # thumbnail sidecar some cameras write
}


def _move_frame_to_holding(
    src: Path, holding: Path, result: ApplyResult, progress_cb: ProgressCB = None
) -> None:
    """Move one frame and any sidecars that share its base name into
    holding (created on first use), recording what happened onto result.
    Shared by apply_folder's bracket-set loop and its excluded_bursts
    loop, so a real bracket's "move" and an approved excluded-group's
    "move" land in the same place through the same code."""
    if not src.exists():
        if (holding / src.name).exists():
            return  # moved by an earlier apply
        result.errors.append((src, "missing, skipped"))
        return
    targets = [src]
    for ext in SIDECAR_EXTS:
        sidecar = src.with_suffix(ext)
        if sidecar.exists():
            targets.append(sidecar)
    try:
        holding.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        result.errors.append((src, f"cannot create {holding}: {e}"))
        return
    # Never overwrite something already archived under the same name, and
    # never split a frame from its sidecars: any clash skips them all.
    clashes = [t for t in targets if (holding / t.name).exists()]
    if clashes:
        for t in clashes:
            result.errors.append((t, f"{holding / t.name} already exists -- nothing moved"))
        return
    for t in targets:
        dest = holding / t.name
        try:
            shutil.move(str(t), str(dest))
            result.moved += 1
            result.moved_names.append(t.name)
            if progress_cb:
                progress_cb(f"Moved: {t.name} -> {dest}")
        except OSError as e:
            result.errors.append((t, str(e)))


# The report's three tabs, as Apply Moves can choose between them.
APPLY_PARTS = ("brackets", "your_call", "panos")


def _marked_frames(decisions: dict):
    """(tab, frame) for every frame a decisions file marks to move."""
    if decisions.get("skip_folder"):
        return
    for bset in decisions.get("sets", []):
        for fr in bset["frames"]:
            if fr["action"] == "move":
                yield ("your_call" if bset.get("held") else "brackets"), fr
    # Panorama/burst groups move only once approved; "leave_alone" (the
    # default) is skipped whatever its frames' "action" says.
    for burst in decisions.get("excluded_bursts", []):
        if burst.get("resolution") == "archive_best":
            for fr in burst.get("frames", []):
                if fr.get("action") == "move":
                    yield "panos", fr


def count_marked(folders) -> dict:
    """How many files still on disk each tab has marked to move."""
    counts = dict.fromkeys(APPLY_PARTS, 0)
    for folder in folders:
        path = Path(folder) / DECISIONS_JSON_NAME
        try:
            marked = list(_marked_frames(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError):
            continue    # none yet, or unreadable: applying reports that
        for part, fr in marked:
            if (Path(folder) / fr["path"]).exists():
                counts[part] += 1
    return counts


def apply_folder(
    folder: Path,
    holding_name: str = DEFAULT_HOLDING_FOLDER,
    progress_cb: ProgressCB = None,
    archive_pairs=(),
    parts=APPLY_PARTS,
) -> Optional[ApplyResult]:
    """Apply one folder's _bracket_decisions.json. Returns None if that
    folder has no decisions file (nothing to apply there)."""
    decisions_path = folder / DECISIONS_JSON_NAME
    if not decisions_path.exists():
        return None

    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    holding = holding_dir_for(folder, holding_name, archive_pairs)
    result = ApplyResult(folder=folder)

    if decisions.get("skip_folder"):
        # Marked "don't process this folder" in the report -- leave
        # every frame here alone, whatever any individual "action" says.
        result.skipped = True
        if progress_cb:
            progress_cb(f"{folder}: skipped (marked \"don't process this folder\")")
        return result

    if archive_pairs and holding == folder / holding_name and progress_cb:
        progress_cb(f"{folder}: not under any listed photo folder -- using {holding_name} inside it")

    for part, fr in _marked_frames(decisions):
        if part in parts:
            _move_frame_to_holding(folder / fr["path"], holding, result, progress_cb)

    if result.moved:
        result.holding_dir = holding
    return result


def discover_decision_folders(
    root: Path, recurse: bool, holding_name: str = DEFAULT_HOLDING_FOLDER, archive_pairs=()
) -> list:
    """Folders under root that have a _bracket_decisions.json waiting to
    be applied."""
    root = root.resolve()
    if not recurse:
        return [root] if (root / DECISIONS_JSON_NAME).exists() else []
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        _prune_walk(dirpath, dirnames, holding_name, archive_pairs)
        if DECISIONS_JSON_NAME in filenames:
            found.append(Path(dirpath))
    return sorted(found)


def write_apply_log_csv(root: Path, apply_results: list) -> Optional[Path]:
    """Write one combined CSV log of everything moved across every folder
    in this apply run. Returns the log path, or None if nothing moved."""
    entries = []
    for r in apply_results:
        for name in r.moved_names:
            entries.append({
                "folder": str(r.folder),
                "file": name,
                "holding_folder": str(r.holding_dir) if r.holding_dir else "",
            })
    if not entries:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = root / f"_bracket_apply_log_{timestamp}.csv"
    with open(log_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["folder", "file", "holding_folder"])
        writer.writeheader()
        writer.writerows(entries)
    return log_path
