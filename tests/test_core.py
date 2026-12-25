"""
Regression tests for bracket_cleaner.core, run on every push by the
GitHub Actions workflow. These cover the pure logic -- grouping,
keeper-choosing, hard-set detection, recursion discovery, and the apply
step -- without needing real RAW files or rawpy/opencv (score_frame
itself, which does need those, isn't exercised here; Frame objects are
built directly instead).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from bracket_cleaner import core, cli


def make_frame(path, mtime, brightness, clip_hi=0.0, clip_lo=0.0, sharpness=10.0, size_bytes=0,
               orientation="landscape", focal_length_mm=None, content_hash=0, exif=True):
    # By default the camera settings agree with the brightness (gamma 2.2).
    settings = dict(exposure_time=(brightness / 100) ** 2.2 / 100, f_number=4.0, iso=100.0) \
        if exif and brightness > 0 else {}
    return core.Frame(
        **settings,
        path=path, mtime=mtime, mean_brightness=brightness,
        clip_hi_pct=clip_hi, clip_lo_pct=clip_lo, sharpness=sharpness,
        size_bytes=size_bytes, orientation=orientation,
        focal_length_mm=focal_length_mm, content_hash=content_hash,
    )


def test_group_into_sets_splits_on_time_gap():
    frames = [
        make_frame(Path(f"f{i}.raf"), mtime=t, brightness=20)
        for i, t in enumerate([0.0, 1.0, 2.0, 20.0, 21.0])
    ]
    groups = core.group_into_sets(frames, gap_seconds=6.0)
    assert [len(g) for g in groups] == [3, 2]


def test_group_into_sets_splits_back_to_back_brackets_on_brightness_reset():
    # Two 5-frame AEB bursts fired with less than `gap` seconds between
    # them -- only the brightness-ramp reset tells them apart.
    times = list(range(10))
    brightnesses = [4, 8, 15, 29, 50, 4, 8, 15, 27, 45]
    frames = [
        make_frame(Path(f"f{i}.raf"), mtime=float(t), brightness=b)
        for i, (t, b) in enumerate(zip(times, brightnesses))
    ]
    groups = core.group_into_sets(frames, gap_seconds=6.0)
    assert [len(g) for g in groups] == [5, 5]


def test_group_into_sets_splits_on_orientation_change():
    # Five frames, close together in time, brightness ramping smoothly
    # (no brightness-reset split) -- but one frame in the middle was
    # shot with the camera rotated to portrait. It must never land in
    # the same set as the landscape frames on either side of it.
    frames = [
        make_frame(Path("f0.raf"), 0, brightness=20, orientation="landscape"),
        make_frame(Path("f1.raf"), 1, brightness=22, orientation="landscape"),
        make_frame(Path("f2.raf"), 2, brightness=24, orientation="portrait"),
        make_frame(Path("f3.raf"), 3, brightness=26, orientation="landscape"),
        make_frame(Path("f4.raf"), 4, brightness=28, orientation="landscape"),
    ]
    groups = core.group_into_sets(frames, gap_seconds=6.0)
    assert [len(g) for g in groups] == [2, 1, 2]
    assert [fr.path.name for fr in groups[1]] == ["f2.raf"]


def test_choose_keeper_picks_brightest_within_budget():
    frames = [
        make_frame(Path("a.raf"), 0, brightness=10, clip_hi=0.0),
        make_frame(Path("b.raf"), 1, brightness=50, clip_hi=0.5),
        make_frame(Path("c.raf"), 2, brightness=90, clip_hi=3.0),
        make_frame(Path("d.raf"), 3, brightness=140, clip_hi=20.0),  # over budget
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    assert keeper.path.name == "c.raf"


def test_choose_keeper_falls_back_to_least_clipped_when_all_exceed_budget():
    frames = [
        make_frame(Path("a.raf"), 0, brightness=10, clip_hi=6.0),
        make_frame(Path("b.raf"), 1, brightness=50, clip_hi=12.0),
        make_frame(Path("c.raf"), 2, brightness=90, clip_hi=30.0),
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    assert keeper.path.name == "a.raf"


def test_choose_keeper_prefers_sharper_frame_when_near_tied_on_brightness():
    # Two frames land within BRIGHTNESS_TIE_BAND (8 gray levels) of each
    # other, both within budget -- the dimmer one is the sharp one (b.raf,
    # 85 vs a.raf's 90 brightness), e.g. the brighter frame actually had
    # slight camera shake. Before this fix, choose_keeper always took the
    # single brightest frame regardless of focus -- that's exactly the
    # "serious" failure mode this exists to close.
    frames = [
        make_frame(Path("a.raf"), 0, brightness=10, clip_hi=0.0, sharpness=5.0),
        make_frame(Path("b.raf"), 1, brightness=85, clip_hi=1.0, sharpness=40.0),  # sharp, slightly dimmer
        make_frame(Path("c.raf"), 2, brightness=90, clip_hi=1.5, sharpness=8.0),   # brightest, soft
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    assert keeper.path.name == "b.raf"


def test_choose_keeper_does_not_let_sharpness_override_a_real_exposure_difference():
    # c.raf is both the brightest AND far outside the tie band of the
    # others -- a genuine AEB bracket, where the dimmer frames reading
    # "less sharp" is the brightness/Laplacian confound described in
    # choose_keeper's docstring, not a real focus difference. Sharpness
    # must never reach across a real exposure gap like this one.
    frames = [
        make_frame(Path("a.raf"), 0, brightness=10, clip_hi=0.0, sharpness=40.0),  # dim, "sharp" only because dark
        make_frame(Path("b.raf"), 1, brightness=50, clip_hi=0.5, sharpness=20.0),
        make_frame(Path("c.raf"), 2, brightness=90, clip_hi=3.0, sharpness=8.0),   # brightest, correctly chosen
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    assert keeper.path.name == "c.raf"


def test_choose_keeper_tie_band_applies_in_over_budget_fallback_too():
    # All three exceed the clipping budget -- a.raf and b.raf are tied
    # for least-clipped (within CLIP_PCT_TIE_BAND of each other); b.raf
    # is the sharper of the two and must win over the literal minimum.
    frames = [
        make_frame(Path("a.raf"), 0, brightness=10, clip_hi=6.0, sharpness=6.0),
        make_frame(Path("b.raf"), 1, brightness=50, clip_hi=6.3, sharpness=25.0),
        make_frame(Path("c.raf"), 2, brightness=90, clip_hi=30.0, sharpness=50.0),  # not tied, clips far more
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    assert keeper.path.name == "b.raf"


def test_scan_folder_flags_hard_set_needing_manual_merge(tmp_path):
    # A genuinely high-dynamic-range set: the keeper (within budget) sits
    # far below the set's brightest frame -- flagged needs_merge.
    folder = tmp_path / "shoot"
    folder.mkdir()
    raws = []
    for i, name in enumerate(["a.dng", "b.dng", "c.dng", "d.dng", "e.dng"]):
        p = folder / name
        p.write_bytes(b"not a real raw -- score_frame will fail to read it")
        raws.append(p)

    # Can't run rawpy against fake files, so build the ScanResult the way
    # scan_folder would, using synthetic Frame objects instead of calling
    # score_frame -- this isolates the grouping/keeper/hard-set logic.
    frames = [
        make_frame(raws[0], 0, brightness=10, clip_hi=0.1),
        make_frame(raws[1], 1, brightness=30, clip_hi=0.5),
        make_frame(raws[2], 2, brightness=60, clip_hi=1.0),   # keeper: within budget
        make_frame(raws[3], 3, brightness=150, clip_hi=15.0),  # brightest, over budget
        make_frame(raws[4], 4, brightness=200, clip_hi=40.0),
    ]
    bset = core.BracketSet(index=1, frames=frames)
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    for fr in frames:
        fr.action = "keep" if fr is keeper else "move"
    brightest_val = max(fr.mean_brightness for fr in frames)
    bset.needs_merge = brightest_val > 0 and keeper.mean_brightness < core.HDR_RATIO_THRESH * brightest_val

    assert keeper.path.name == "c.dng"
    assert bset.needs_merge is True


def test_scan_folder_low_dr_set_not_flagged_as_hard():
    frames = [
        make_frame(Path(f"f{i}.dng"), i, brightness=b, clip_hi=c)
        for i, (b, c) in enumerate([(4, 0.0), (8, 0.0), (15, 0.0), (29, 0.0), (50, 0.0)])
    ]
    keeper = core.choose_keeper(frames, recoverable_clip_pct=5.0)
    brightest_val = max(fr.mean_brightness for fr in frames)
    needs_merge = brightest_val > 0 and keeper.mean_brightness < core.HDR_RATIO_THRESH * brightest_val
    assert needs_merge is False


def touch(path, content=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_discover_shoot_folders_non_recursive_returns_just_root(tmp_path):
    root = tmp_path / "root"
    touch(root / "a.raf")
    touch(root / "sub" / "b.raf")
    folders = core.discover_shoot_folders(root, recurse=False)
    assert folders == [root.resolve()]


def test_discover_shoot_folders_recursive_finds_subfolders_with_raws(tmp_path):
    root = tmp_path / "root"
    touch(root / "a.raf")
    touch(root / "sub1" / "b.raf")
    touch(root / "sub2" / "not_a_raw.txt")  # no raw file -- shouldn't be included
    touch(root / "sub1" / "deeper" / "c.raf")

    folders = core.discover_shoot_folders(root, recurse=True)
    rels = sorted(str(f.relative_to(root.resolve())) for f in folders)
    assert rels == [".", "sub1", "sub1/deeper"]


def test_discover_shoot_folders_skips_bracket_output_folders(tmp_path):
    root = tmp_path / "root"
    touch(root / "a.raf")
    touch(root / "_BracketCulls" / "old.raf")  # already-culled output -- not a shoot
    touch(root / "_bracket_thumbs" / "a.jpg")

    folders = core.discover_shoot_folders(root, recurse=True)
    assert folders == [root.resolve()]


def test_apply_folder_moves_marked_frames_and_sidecars(tmp_path):
    folder = tmp_path / "shoot"
    keep = touch(folder / "keep.raf", b"keep-data")
    move1 = touch(folder / "move1.raf", b"move1-data")
    move1_xmp = touch(folder / "move1.xmp", b"xmp-data")
    move2 = touch(folder / "move2.raf", b"move2-data")

    decisions = {
        "_comment": "test",
        "sets": [{
            "set": 1,
            "merged_file": None,
            "needs_manual_hdr_merge": False,
            "frames": [
                {"path": "keep.raf", "action": "keep"},
                {"path": "move1.raf", "action": "move"},
                {"path": "move2.raf", "action": "move"},
            ],
        }],
    }
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")

    result = core.apply_folder(folder, holding_name="_Culls")

    assert result.moved == 3  # move1.raf + move1.xmp + move2.raf
    assert keep.exists()
    assert not move1.exists()
    assert not move1_xmp.exists()
    assert not move2.exists()
    holding = folder / "_Culls"
    assert (holding / "move1.raf").exists()
    assert (holding / "move1.xmp").exists()
    assert (holding / "move2.raf").exists()


def test_apply_folder_respects_skip_folder_flag(tmp_path):
    # "Don't process this folder" from the report: nothing moves, no
    # matter what any individual frame's "action" says.
    folder = tmp_path / "shoot"
    move1 = touch(folder / "move1.raf", b"move1-data")

    decisions = {
        "_comment": "test",
        "skip_folder": True,
        "sets": [{
            "set": 1,
            "merged_file": None,
            "needs_manual_hdr_merge": False,
            "frames": [{"path": "move1.raf", "action": "move"}],
        }],
    }
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")

    result = core.apply_folder(folder, holding_name="_Culls")

    assert result.skipped is True
    assert result.moved == 0
    assert move1.exists()
    assert not (folder / "_Culls").exists()


def test_apply_folder_moves_non_xmp_sidecar_too(tmp_path):
    # Generalized sidecar handling: any extension in SIDECAR_EXTS travels
    # with its frame, not just .xmp -- here a DxO PhotoLab .dop sidecar.
    folder = tmp_path / "shoot"
    move1 = touch(folder / "move1.raf", b"move1-data")
    move1_dop = touch(folder / "move1.dop", b"dop-data")

    decisions = {
        "_comment": "test",
        "sets": [{
            "set": 1,
            "merged_file": None,
            "needs_manual_hdr_merge": False,
            "frames": [{"path": "move1.raf", "action": "move"}],
        }],
    }
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")

    result = core.apply_folder(folder, holding_name="_Culls")

    assert result.moved == 2  # move1.raf + move1.dop
    assert not move1.exists()
    assert not move1_dop.exists()
    holding = folder / "_Culls"
    assert (holding / "move1.raf").exists()
    assert (holding / "move1.dop").exists()


def test_apply_folder_returns_none_when_no_decisions_file(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    assert core.apply_folder(folder) is None


def test_discover_decision_folders_recursive(tmp_path):
    root = tmp_path / "root"
    (root / "sub1").mkdir(parents=True)
    (root / "sub2").mkdir(parents=True)
    (root / "sub1" / core.DECISIONS_JSON_NAME).write_text("{}", encoding="utf-8")

    found = core.discover_decision_folders(root, recurse=True)
    assert found == [(root / "sub1").resolve()]


def test_write_apply_log_csv_skips_when_nothing_moved(tmp_path):
    result = core.ApplyResult(folder=tmp_path, moved=0)
    assert core.write_apply_log_csv(tmp_path, [result]) is None


def test_write_apply_log_csv_writes_entries(tmp_path):
    result = core.ApplyResult(folder=tmp_path, moved=1, moved_names=["a.raf"], holding_dir=tmp_path / "_Culls")
    log_path = core.write_apply_log_csv(tmp_path, [result])
    assert log_path is not None
    assert log_path.exists()
    text = log_path.read_text(encoding="utf-8")
    assert "a.raf" in text


def test_real_bracket_spread_clears_min_ratio():
    # Real AEB values from the Thacher test shoot -- every genuine bracket
    # must clear MIN_BRACKET_SPREAD_RATIO or it would wrongly get excluded.
    for brightnesses in (
        [3.9, 7.7, 15.4, 29.0, 50.4],
        [31.2, 60.1, 90.4, 118.3, 146.5],
        [9.1, 20.3, 40.2, 60.5, 88.6],
    ):
        ratio = max(brightnesses) / min(brightnesses)
        assert ratio >= core.MIN_BRACKET_SPREAD_RATIO


def test_panorama_burst_spread_falls_under_min_ratio():
    # Real values from the Elk Lake panorama that exposed this bug:
    # XT1A9508/9509/9510, shot 2-4s apart, locked exposure.
    brightnesses = [66.9, 72.1, 72.5]
    ratio = max(brightnesses) / min(brightnesses)
    assert ratio < core.MIN_BRACKET_SPREAD_RATIO


def test_scan_folder_excludes_panorama_burst_from_bracket_sets(tmp_path, monkeypatch):
    """End-to-end reproduction of the real bug: three RAF frames shot 2-4s
    apart with near-identical brightness (an in-camera panorama sweep, the
    exact Elk Lake case Neil hit) must NOT be turned into a bracket set.
    A keeper is still proposed (one "keep", the rest "move") so Neil can
    approve archiving the group with one click, but resolution defaults
    to "leave_alone" -- n_move (bracket_sets only) must stay 0 either way,
    since nothing here is ever moved just because a scan happened."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["XT1A9508.RAF", "XT1A9509.RAF", "XT1A9510.RAF"]
    mtimes = [1474852356.0, 1474852360.0, 1474852362.0]
    brightnesses = [66.9, 72.1, 72.5]  # real Elk Lake pano values
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b)
        for n, t, b in zip(names, mtimes, brightnesses)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert result.bracket_sets == []
    assert len(result.excluded_bursts) == 1
    burst = result.excluded_bursts[0]
    assert {fr.path.name for fr in burst.frames} == set(names)
    assert burst.resolution == "leave_alone"
    assert sum(1 for fr in burst.frames if fr.action == "keep") == 1
    assert sum(1 for fr in burst.frames if fr.action == "move") == 2
    assert result.n_move == 0


def test_scan_folder_still_treats_real_bracket_as_a_set(tmp_path, monkeypatch):
    """Sanity check alongside the panorama-exclusion test: a genuine
    exposure ramp shot in the same time window still becomes a bracket
    set with one keeper and the rest marked "move"."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = [f"f{i}.raf" for i in range(5)]
    brightnesses = [3.9, 7.7, 15.4, 29.0, 50.4]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, clip_hi=(c))
        for i, (n, b, c) in enumerate(zip(names, brightnesses, [0.0, 0.0, 0.5, 2.0, 15.0]))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0, recoverable_clip_pct=5.0)

    assert result.excluded_bursts == []
    assert len(result.bracket_sets) == 1
    assert result.n_move == 4
    assert result.n_keep == 1


def test_camera_tag_distinguishes_different_cameras():
    # Real filenames from the Thacher Park Set 6 bug: a Nikon body (.NEF,
    # "N71K" code) and a Fuji body (.RAF, "XT1A" code).
    nikon = core.camera_tag(Path("20161025 Thacher Park N71K7504.NEF"))
    fuji = core.camera_tag(Path("20161025 Thacher Park XT1A6873.RAF"))
    assert nikon != fuji
    assert core.camera_tag(Path("...N71K7505.NEF")) == nikon
    assert core.camera_tag(Path("...XT1A6874.RAF")) == fuji


def test_camera_tag_distinguishes_two_bodies_sharing_an_extension():
    # The case the old "run of letters before the digits" regex could
    # never catch: two different Fuji bodies, both .RAF, both with a
    # digit embedded in the body code itself (XT20A vs XT30B) -- a
    # pure-letter-class guess can't isolate either code from the frame
    # number that follows it, but Neil's real camera-prefix list can.
    a = core.camera_tag(Path("XT20A1234.RAF"))
    b = core.camera_tag(Path("XT30B5678.RAF"))
    assert a != b
    assert core.camera_tag(Path("XT20A9999.RAF")) == a


def test_scan_folder_never_merges_frames_from_different_cameras(tmp_path, monkeypatch):
    """Reproduces the real bug: Thacher Park 2016-10-25, Set 6. Two Nikon
    frames and two Fuji frames happened to fire within --gap of each other
    and their brightness happened to ramp (26.1 -> 22.2 -> 95.2 -> 141.0,
    5.4x spread -- well above MIN_BRACKET_SPREAD_RATIO), so the old
    grouping wrongly treated all four as one bracket and picked the Fuji
    frame as keeper, queuing a second Fuji frame AND both Nikon frames for
    the holding folder. No bracket set may ever mix two camera_tag values."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = [
        "20161025 Thacher Park N71K7504.NEF",
        "20161025 Thacher Park N71K7505.NEF",
        "20161025 Thacher Park XT1A6873.RAF",
        "20161025 Thacher Park XT1A6874.RAF",
    ]
    mtimes = [0.0, 1.0, 2.0, 3.0]
    brightnesses = [26.1, 22.2, 95.2, 141.0]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b)
        for n, t, b in zip(names, mtimes, brightnesses)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    for bset in result.bracket_sets:
        assert len({core.camera_tag(fr.path) for fr in bset.frames}) == 1
    for burst in result.excluded_bursts:
        assert len({core.camera_tag(fr.path) for fr in burst.frames}) == 1
    # Neither camera's pair clears the exposure-spread bar on its own
    # (1.18x and 1.48x), so with tiebreak off nothing is moved at all --
    # the safe outcome, versus the original bug's 3 files queued for
    # the holding folder.
    assert result.n_move == 0


def test_scan_folder_never_merges_portrait_frame_into_landscape_set(tmp_path, monkeypatch):
    """Reproduces the real case Neil flagged: a multi-frame panorama sweep
    where one frame was shot rotated to portrait (a vertical slice of a
    library aisle) between otherwise-landscape frames. Even though the
    frames are close in time and their brightness happens to ramp enough
    to clear MIN_BRACKET_SPREAD_RATIO, the portrait frame must never be
    merged into the same bracket set (or excluded burst) as the
    landscape frames on either side of it."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = [f"XS10.1242{i}.RAF" for i in range(5)]
    mtimes = [0.0, 2.0, 4.0, 6.0, 8.0]
    brightnesses = [40.0, 60.0, 90.0, 60.0, 40.0]  # ramps enough to clear the spread bar
    orientations = ["landscape", "landscape", "portrait", "landscape", "landscape"]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b, orientation=o)
        for n, t, b, o in zip(names, mtimes, brightnesses, orientations)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    groups = result.bracket_sets + [
        type("G", (), {"frames": b.frames})() for b in result.excluded_bursts
    ]
    for g in groups:
        assert len({fr.orientation for fr in g.frames}) == 1
    # The portrait frame is on its own -- a single, never bracketed with
    # anything (a lone frame is left alone no matter its orientation).
    assert [fr.path.name for fr in result.singles] == ["XS10.12422.RAF"]


def test_tiebreak_close_groups_off_by_default_leaves_burst_untouched(tmp_path, monkeypatch):
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["a.raf", "b.raf", "c.raf"]
    brightnesses = [47.0, 76.0, 113.0]  # 2.4x spread, the Thacher Set 11 case
    for n in names:
        touch(folder / n)
    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, exif=False)
        for i, (n, b) in enumerate(zip(names, brightnesses))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert result.bracket_sets == []
    assert len(result.excluded_bursts) == 1
    assert result.n_move == 0


def test_tiebreak_close_groups_on_picks_a_keeper(tmp_path, monkeypatch):
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["a.raf", "b.raf", "c.raf"]
    brightnesses = [47.0, 76.0, 113.0]
    for n in names:
        touch(folder / n)
    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, exif=False)
        for i, (n, b) in enumerate(zip(names, brightnesses))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0, tiebreak_close_groups=True)

    assert result.excluded_bursts == []
    assert len(result.bracket_sets) == 1
    bset = result.bracket_sets[0]
    assert bset.close_exposure is True
    assert bset.held and bset.suggested    # doubtful, so it waits under Your call
    assert result.n_move == 0


def test_is_merge_output_detects_chained_hdr_pano_suffix():
    # Neil's real naming for a multi-stop HDR panorama: several triple
    # brackets stitched into one output, named after the first frame.
    assert core.is_merge_output(Path("20161025 Thacher Park XT1A6789-HDR-Pano.dng"))
    assert core.is_merge_output(Path("name.6253-HDR.dng"))
    assert not core.is_merge_output(Path("20161025 Thacher Park XT1A6789.RAF"))


def test_find_raw_files_recognizes_tif_and_jpg_merge_markers(tmp_path):
    # Neil: HDR-Pano outputs are "as a dng, tif, or jpeg" -- only .dng is
    # a RAW_EXTS format, so .tif/.jpg markers need their own path.
    folder = tmp_path
    touch(folder / "a.raf")
    touch(folder / "a-HDR-Pano.tif")
    touch(folder / "b-HDR-Pano.jpg")
    touch(folder / "unrelated-export.jpg")  # no merge suffix -- ignored
    raws, merges = core.find_raw_files(folder)
    assert [p.name for p in raws] == ["a.raf"]
    assert {p.name for p in merges} == {"a-HDR-Pano.tif", "b-HDR-Pano.jpg"}


def test_frame_number_matches_exactly_not_as_substring():
    # frame "67" must never match inside "XT1A6789" -- the old substring
    # check (`num in fr.path.name`) could have.
    assert core.frame_number(Path("XT1A6789-HDR-Pano.dng")) == "6789"
    assert core.frame_number(Path("XT1A6789.RAF")) == "6789"
    assert core.frame_number(Path("XT1A67.RAF")) == "67"
    assert core.frame_number(Path("XT1A67.RAF")) != core.frame_number(Path("XT1A6789.RAF"))


def test_scan_folder_notes_hdr_pano_merge_for_fused_naming(tmp_path, monkeypatch):
    """A real exposure bracket (3 frames, genuine ramp) whose first frame
    already has a matching -HDR-Pano merge output sitting in the folder
    (Neil's multi-stop panorama case) still gets its own keeper picked
    independently -- the merge is only noted for reference."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    touch(folder / "20161025 Thacher Park XT1A6789-HDR-Pano.dng")
    names = [
        "20161025 Thacher Park XT1A6789.RAF",
        "20161025 Thacher Park XT1A6790.RAF",
        "20161025 Thacher Park XT1A6791.RAF",
    ]
    brightnesses = [20.0, 45.0, 90.0]
    for n in names:
        touch(folder / n)
    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b)
        for i, (n, b) in enumerate(zip(names, brightnesses))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert len(result.bracket_sets) == 1
    bset = result.bracket_sets[0]
    assert bset.merged_file is not None
    assert bset.merged_file.name == "20161025 Thacher Park XT1A6789-HDR-Pano.dng"
    assert result.n_move == 2
    assert result.n_keep == 1


def test_human_size_formats_at_appropriate_unit():
    assert core.human_size(500) == "500 B"
    assert core.human_size(9_500) == "10 KB"
    assert core.human_size(2_500_000) == "2.5 MB"
    assert core.human_size(2_500_000_000) == "2.50 GB"


def test_scan_result_move_bytes_sums_only_moved_frames(tmp_path, monkeypatch):
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = [f"f{i}.raf" for i in range(3)]
    brightnesses = [3.9, 15.4, 50.4]
    sizes = [30_000_000, 31_000_000, 32_000_000]
    for n in names:
        touch(folder / n)
    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, size_bytes=sz)
        for i, (n, b, sz) in enumerate(zip(names, brightnesses, sizes))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert len(result.bracket_sets) == 1
    # keeper is the brightest (50.4) frame, size 32_000_000 -- the other
    # two (30M + 31M) are marked "move"
    assert result.n_keep == 1
    assert result.move_bytes == 30_000_000 + 31_000_000


def test_build_report_includes_checkboxes_and_round_trippable_decisions(tmp_path, monkeypatch):
    """The report's per-frame checkboxes default to the tool's own pick
    (ticked by the page's script from the embedded decisions), carry the right
    data-size, and the embedded decisions JSON is exactly what's on
    disk -- so a browser-side edit of the checkboxes starts from the
    same data apply_folder() will eventually read."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["f0.raf", "f1.raf", "f2.raf"]
    brightnesses = [3.9, 15.4, 50.4]
    sizes = [10_000_000, 11_000_000, 12_000_000]
    for n in names:
        touch(folder / n)
    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, size_bytes=sz)
        for i, (n, b, sz) in enumerate(zip(names, brightnesses, sizes))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    html = result.html_path.read_text(encoding="utf-8")
    assert html.count('type="checkbox" class="keep-box"') == 3
    assert 'data-path="f0.raf" data-size="10000000"' in html
    assert 'data-suggested="f2.raf"' in html
    assert 'id="save-edits-btn"' in html
    assert 'id="decisions-data"' in html

    decisions_on_disk = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert decisions_on_disk["approx_move_bytes"] == 10_000_000 + 11_000_000

    # The JSON embedded in the page for the "Save my overrides" button
    # must match what's actually on disk, or a save from the report
    # would silently diverge from the file apply_folder() reads.
    marker_start = html.index('id="decisions-data">') + len('id="decisions-data">')
    marker_end = html.index("</script>", marker_start)
    embedded = json.loads(html[marker_start:marker_end])
    assert embedded == decisions_on_disk


def test_scan_folder_short_circuits_on_skip_folder(tmp_path):
    """A folder already marked "don't process this folder" must be left
    completely alone on rescan -- no raw files read, no thumbs written,
    the existing report/decisions file bytes untouched."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    touch(folder / "f0.raf")  # present, but should never actually get read

    decisions_path = folder / core.DECISIONS_JSON_NAME
    decisions_bytes = json.dumps({"skip_folder": True, "sets": []}).encode("utf-8")
    decisions_path.write_bytes(decisions_bytes)

    report_path = folder / core.REPORT_HTML_NAME
    report_bytes = b"<html>placeholder, never regenerated</html>"
    report_path.write_bytes(report_bytes)

    thumbs_dir = folder / core.THUMBS_DIR_NAME
    thumbs_dir.mkdir()
    (thumbs_dir / "f0.thumb").write_bytes(b"placeholder thumb")

    result = core.scan_folder(folder, gap_seconds=6.0)

    assert result.skipped is True
    assert result.n_raw == 0
    assert result.bracket_sets == []
    assert decisions_path.read_bytes() == decisions_bytes
    assert report_path.read_bytes() == report_bytes
    assert (thumbs_dir / "f0.thumb").exists()


def test_scan_folder_preserves_hand_picked_overrides_and_scores_new_files(tmp_path, monkeypatch):
    """Re-running scan_folder on a folder that already has a decisions
    file must: (1) keep every already-reviewed frame's hand-picked
    action exactly as last edited, even though the automatic pick would
    differ, and (2) still freshly score and group any file that's new
    since that last scan, with no prior record to carry forward."""
    folder = tmp_path / "shoot"
    folder.mkdir()

    # First bracket set: f0/f1, 1s apart. Default keeper (brightest,
    # within clip budget) is f1.
    for n in ("f0.raf", "f1.raf", "e1.raf"):
        touch(folder / n)
    frames_by_name = {
        "f0.raf": make_frame(folder / "f0.raf", mtime=0.0, brightness=10),
        "f1.raf": make_frame(folder / "f1.raf", mtime=1.0, brightness=50),
        "e1.raf": make_frame(folder / "e1.raf", mtime=2.0, brightness=25),
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    first = core.scan_folder(folder, gap_seconds=6.0)
    assert len(first.bracket_sets) == 1
    first_frames = {fr.path.name: fr.action for fr in first.bracket_sets[0].frames}
    assert first_frames == {"f0.raf": "move", "f1.raf": "keep", "e1.raf": "move"}

    # Hand-edit the decisions file (as the report's checkboxes, or a
    # text editor, would): flip the pick the other way.
    decisions = json.loads(first.json_path.read_text(encoding="utf-8"))
    for fr in decisions["sets"][0]["frames"]:
        fr["action"] = "keep" if fr["path"] == "f0.raf" else "move"
    first.json_path.write_text(json.dumps(decisions), encoding="utf-8")

    # Now add a second, independent bracket set -- new files that were
    # never part of the last scan -- well outside the gap window.
    for n in ("f2.raf", "f3.raf", "e3.raf"):
        touch(folder / n)
    frames_by_name["f2.raf"] = make_frame(folder / "f2.raf", mtime=20.0, brightness=10)
    frames_by_name["f3.raf"] = make_frame(folder / "f3.raf", mtime=21.0, brightness=50)
    frames_by_name["e3.raf"] = make_frame(folder / "e3.raf", mtime=22.0, brightness=25)

    second = core.scan_folder(folder, gap_seconds=6.0)
    assert len(second.bracket_sets) == 2

    by_name = {
        fr.path.name: fr.action for bset in second.bracket_sets for fr in bset.frames
    }
    # Hand-picked override from the first scan survives...
    assert by_name["f0.raf"] == "keep"
    assert by_name["f1.raf"] == "move"
    # ...while the brand-new set gets its ordinary, freshly computed pick.
    assert by_name["f2.raf"] == "move"
    assert by_name["f3.raf"] == "keep"


def test_carry_forward_overrides_ignores_files_with_no_prior_record():
    previous = {"sets": [{"frames": [{"path": "a.raf", "action": "keep"}]}]}
    fr_a = make_frame(Path("a.raf"), 0, brightness=10)
    fr_a.action = "move"  # freshly computed default differs from the prior record
    fr_b = make_frame(Path("b.raf"), 1, brightness=20)
    fr_b.action = "move"  # no prior record at all -- must be left alone
    bset = core.BracketSet(index=1, frames=[fr_a, fr_b])
    result = core.ScanResult(folder=Path("."), bracket_sets=[bset])

    n = core.carry_forward_overrides(result, previous)

    assert n == 1
    assert fr_a.action == "keep"
    assert fr_b.action == "move"


def test_cleanup_folder_removes_artifacts_but_not_raws_or_holding(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    touch(folder / "f0.raf")
    (folder / core.REPORT_HTML_NAME).write_text("x", encoding="utf-8")
    (folder / core.DECISIONS_JSON_NAME).write_text("{}", encoding="utf-8")
    thumbs_dir = folder / core.THUMBS_DIR_NAME
    thumbs_dir.mkdir()
    (thumbs_dir / "f0.thumb").write_bytes(b"x")
    holding = folder / core.DEFAULT_HOLDING_FOLDER
    holding.mkdir()
    (holding / "culled.raf").write_bytes(b"x")

    removed = core.cleanup_folder(folder)

    assert set(p.name for p in removed) == {
        core.REPORT_HTML_NAME, core.DECISIONS_JSON_NAME, core.THUMBS_DIR_NAME,
    }
    assert not (folder / core.REPORT_HTML_NAME).exists()
    assert not (folder / core.DECISIONS_JSON_NAME).exists()
    assert not thumbs_dir.exists()
    assert (folder / "f0.raf").exists()
    assert (holding / "culled.raf").exists()


def test_cleanup_folder_is_a_no_op_when_nothing_to_remove(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    touch(folder / "f0.raf")
    assert core.cleanup_folder(folder) == []


def test_discover_cleanup_folders_recursive(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    a = root / "a"
    a.mkdir()
    (a / core.DECISIONS_JSON_NAME).write_text("{}", encoding="utf-8")
    b = root / "b"
    b.mkdir()
    touch(b / "f0.raf")  # RAW file present, but no bracket-cleaner artifacts yet

    found = core.discover_cleanup_folders(root, recurse=True)

    assert found == [a]


def test_discover_shoot_folders_excludes_custom_holding_folder_name(tmp_path):
    # A custom --holding-folder name doesn't start with "_bracket", so it
    # was NOT excluded before this fix -- a tree re-scan would have
    # wrongly treated already-culled photos sitting in it as a fresh shoot.
    root = tmp_path / "root"
    touch(root / "a.raf")
    touch(root / "MyCulls" / "already_culled.raf")

    folders = core.discover_shoot_folders(root, recurse=True, holding_name="MyCulls")
    assert folders == [root.resolve()]

    # Sanity check: without the holding_name passed, the old blind spot
    # is still there for a non-default name (documents the bug this fixes).
    folders_blind = core.discover_shoot_folders(root, recurse=True, holding_name="_BracketCulls")
    assert root.resolve() / "MyCulls" in folders_blind


def test_discover_cleanup_folders_excludes_custom_holding_folder_name(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / core.DECISIONS_JSON_NAME).write_text("{}", encoding="utf-8")
    holding = root / "MyCulls"
    holding.mkdir()
    (holding / core.DECISIONS_JSON_NAME).write_text("{}", encoding="utf-8")

    found = core.discover_cleanup_folders(root, recurse=True, holding_name="MyCulls")
    assert found == [root.resolve()]


def test_group_into_sets_splits_on_focal_length_change():
    # Same timing/brightness/orientation, but focal length jumps mid-run
    # -- a real AEB bracket is never shot mid-zoom, so this must split.
    frames = [
        make_frame(Path("f0.raf"), 0, brightness=20, focal_length_mm=50.0),
        make_frame(Path("f1.raf"), 1, brightness=22, focal_length_mm=50.0),
        make_frame(Path("f2.raf"), 2, brightness=24, focal_length_mm=85.0),
        make_frame(Path("f3.raf"), 3, brightness=26, focal_length_mm=85.0),
    ]
    groups = core.group_into_sets(frames, gap_seconds=6.0)
    assert [len(g) for g in groups] == [2, 2]


def test_group_into_sets_never_splits_on_unknown_focal_length():
    # Unreadable/missing focal length (None) on either side must never be
    # treated as "changed" -- that would risk splitting real brackets shot
    # on a camera/format this can't read focal length from at all.
    frames = [
        make_frame(Path("f0.raf"), 0, brightness=20, focal_length_mm=None),
        make_frame(Path("f1.raf"), 1, brightness=22, focal_length_mm=50.0),
        make_frame(Path("f2.raf"), 2, brightness=24, focal_length_mm=None),
    ]
    groups = core.group_into_sets(frames, gap_seconds=6.0)
    assert [len(g) for g in groups] == [3]


def test_read_focal_length_mm_returns_none_on_unreadable_file(tmp_path):
    p = tmp_path / "not_a_raw.raf"
    p.write_bytes(b"garbage, not a real image or exif block")
    assert core.read_focal_length_mm(p) is None


def test_find_exiftool_prefers_bundled_path_when_frozen(tmp_path, monkeypatch):
    bundled_dir = tmp_path / "exiftool_bin"
    bundled_dir.mkdir()
    bundled_exe = bundled_dir / "exiftool.exe"
    bundled_exe.write_bytes(b"not a real binary, just needs to exist")
    monkeypatch.setattr(core.sys, "frozen", True, raising=False)
    monkeypatch.setattr(core.sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(core.shutil, "which", lambda name: "/usr/bin/should-not-be-used")
    assert core._find_exiftool() == str(bundled_exe)


def test_find_exiftool_falls_back_to_path_when_not_frozen(monkeypatch):
    monkeypatch.setattr(core.sys, "frozen", False, raising=False)
    monkeypatch.setattr(core.shutil, "which", lambda name: "/usr/bin/exiftool" if name == "exiftool" else None)
    assert core._find_exiftool() == "/usr/bin/exiftool"


def test_find_exiftool_returns_none_when_nowhere_found(monkeypatch):
    monkeypatch.setattr(core.sys, "frozen", False, raising=False)
    monkeypatch.setattr(core.shutil, "which", lambda name: None)
    assert core._find_exiftool() is None


def test_read_focal_lengths_batch_empty_when_exiftool_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_find_exiftool", lambda: None)
    p = tmp_path / "f.raf"
    p.write_bytes(b"irrelevant")
    assert core.read_focal_lengths_batch([p]) == {}


def test_read_focal_lengths_batch_empty_list_short_circuits_without_calling_exiftool(monkeypatch):
    # No exiftool lookup or subprocess call at all when there's nothing to read.
    monkeypatch.setattr(core, "_find_exiftool", lambda: (_ for _ in ()).throw(AssertionError("should not be called")))
    assert core.read_focal_lengths_batch([]) == {}


def test_read_focal_lengths_batch_survives_malformed_exiftool_output(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_find_exiftool", lambda: "exiftool")

    class FakeProc:
        stdout = "not valid json{{{"

    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: FakeProc())
    p = tmp_path / "f.raf"
    p.write_bytes(b"irrelevant")
    assert core.read_focal_lengths_batch([p]) == {}


def test_read_focal_lengths_batch_parses_fake_exiftool_json(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_find_exiftool", lambda: "exiftool")
    p1 = tmp_path / "a.raf"
    p2 = tmp_path / "b.raf"
    for p in (p1, p2):
        p.write_bytes(b"irrelevant")

    class FakeProc:
        stdout = json.dumps([
            {"SourceFile": str(p1), "FocalLength": 50},
            {"SourceFile": str(p2)},  # no FocalLength tag at all for this one
        ])

    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: FakeProc())
    result = core.read_focal_lengths_batch([p1, p2])
    assert result == {"a.raf": 50.0, "b.raf": None}


def test_read_focal_lengths_batch_against_real_exiftool_binary(tmp_path):
    """Integration test against the real exiftool binary (skipped if it
    isn't installed) -- confirms the actual subprocess/argfile/-j/-n
    plumbing works against real exiftool output, not just mocks. Built
    from a plain JPEG with a hand-crafted EXIF FocalLength tag rather
    than a real RAW file, since no camera RAW file is available in this
    test environment; see the real-RAF verification that led to this
    fix for confirmation against Neil's actual Fuji files."""
    import shutil as _shutil
    if _shutil.which("exiftool") is None:
        import pytest
        pytest.skip("exiftool not installed in this environment")

    from PIL import Image
    img_path = tmp_path / "test.jpg"
    img = Image.new("RGB", (8, 8))
    exif = img.getexif()
    exif[37386] = 85.0  # 0x920A FocalLength
    img.save(img_path, exif=exif.tobytes())

    result = core.read_focal_lengths_batch([img_path])
    assert result.get("test.jpg") == 85.0


def test_content_hash_of_identical_arrays_has_zero_hamming_distance():
    arr = np.linspace(0, 255, 64).reshape(8, 8).astype(np.uint8)
    h1 = core.content_hash_of(arr)
    h2 = core.content_hash_of(arr)
    assert core.hamming_distance(h1, h2) == 0


def test_content_hash_of_differs_for_very_different_images():
    checkerboard = ((np.indices((8, 8)).sum(axis=0) % 2) * 255).astype(np.uint8)
    inverse = (255 - checkerboard).astype(np.uint8)
    h1 = core.content_hash_of(checkerboard)
    h2 = core.content_hash_of(inverse)
    assert core.hamming_distance(h1, h2) == 64  # every bit flips


def test_scan_folder_reuses_cached_scores_for_unchanged_files_on_rescan(tmp_path, monkeypatch):
    from PIL import Image

    folder = tmp_path / "shoot"
    folder.mkdir()
    p = touch(folder / "f0.raf")

    call_count = {"n": 0}

    def fake_score_frame(path, focal_length_mm=None):
        call_count["n"] += 1
        st = path.stat()
        fr = make_frame(path, mtime=st.st_mtime, brightness=20, size_bytes=st.st_size)
        return fr, Image.new("RGB", (10, 10))

    monkeypatch.setattr(core, "score_frame", fake_score_frame)

    core.scan_folder(folder, gap_seconds=6.0)
    assert call_count["n"] == 1

    # Rescan without touching the file -- cached score should be reused,
    # score_frame must NOT be called again for it.
    core.scan_folder(folder, gap_seconds=6.0)
    assert call_count["n"] == 1


def test_scan_folder_rescans_file_whose_mtime_changed(tmp_path, monkeypatch):
    import os
    import time

    folder = tmp_path / "shoot"
    folder.mkdir()
    p = touch(folder / "f0.raf")

    call_count = {"n": 0}

    def fake_score_frame(path, focal_length_mm=None):
        call_count["n"] += 1
        st = path.stat()
        from PIL import Image
        fr = make_frame(path, mtime=st.st_mtime, brightness=20, size_bytes=st.st_size)
        return fr, Image.new("RGB", (10, 10))

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    core.scan_folder(folder, gap_seconds=6.0)
    assert call_count["n"] == 1

    # Touch the file forward in time -- must be treated as changed, not cached.
    new_time = time.time() + 5
    os.utime(p, (new_time, new_time))
    core.scan_folder(folder, gap_seconds=6.0)
    assert call_count["n"] == 2


def test_build_report_includes_group_toggle_buttons(tmp_path, monkeypatch):
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = [f"f{i}.raf" for i in range(5)]
    brightnesses = [3.9, 7.7, 15.4, 29.0, 50.4]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=float(i), brightness=b)
        for i, (n, b) in enumerate(zip(names, brightnesses))
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    html = result.html_path.read_text(encoding="utf-8")
    for name in ("group-all-keep", "group-keep-suggested", "group-all-move"):
        assert f'class="{name}"' in html


def test_write_index_links_each_folders_report(tmp_path):
    root = tmp_path / "root"
    sub_a = root / "a"
    sub_b = root / "b"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    (sub_a / core.REPORT_HTML_NAME).write_text("a", encoding="utf-8")
    (sub_b / core.REPORT_HTML_NAME).write_text("b", encoding="utf-8")

    results = [
        core.ScanResult(folder=sub_a, n_raw=2, html_path=sub_a / core.REPORT_HTML_NAME,
                        bracket_sets=[core.BracketSet(index=1, frames=[])]),
        core.ScanResult(folder=sub_b, n_raw=3, html_path=sub_b / core.REPORT_HTML_NAME,
                        bracket_sets=[core.BracketSet(index=1, frames=[])]),
    ]
    index_path = core.write_index(root, results)

    assert index_path == root / core.INDEX_HTML_NAME
    html = index_path.read_text(encoding="utf-8")
    assert 'href="a/' + core.REPORT_HTML_NAME in html
    assert 'href="b/' + core.REPORT_HTML_NAME in html


def test_write_index_resolves_an_unresolved_junction_like_root(tmp_path):
    # Regression: scan_folder()/discover_shoot_folders() both resolve
    # their root before walking, so a ScanResult's folder/html_path are
    # always under the *resolved* tree. gui.py's ScanWorker, though,
    # calls write_index(self.folder, ...) with the raw, unresolved
    # folder the user picked in the GUI -- if that's a junction/symlink,
    # root and the resolved html_path can even land on different drive
    # letters, and os.path.relpath()/Path.relative_to() raised an
    # uncaught ValueError ("path is on mount 'E:', start on mount
    # 'C:'") the moment that happened on Neil's real C: drive.
    real_dir = tmp_path / "real_target"
    sub = real_dir / "sub"
    sub.mkdir(parents=True)
    (sub / core.REPORT_HTML_NAME).write_text("x", encoding="utf-8")
    other_sub = real_dir / "other"
    other_sub.mkdir(parents=True)
    (other_sub / core.REPORT_HTML_NAME).write_text("y", encoding="utf-8")

    junction = tmp_path / "junction_point"
    junction.symlink_to(real_dir, target_is_directory=True)

    results = [
        core.ScanResult(folder=sub, n_raw=1, html_path=sub / core.REPORT_HTML_NAME),
        core.ScanResult(folder=other_sub, n_raw=1, html_path=other_sub / core.REPORT_HTML_NAME),
    ]
    # Must not raise, even though `junction` (unresolved) is never an
    # ancestor of `sub`/`other_sub` (which are already resolved).
    index_path = core.write_index(junction, results)
    assert index_path == junction.resolve() / core.INDEX_HTML_NAME
    assert index_path.exists()


def test_classify_close_exposure_group_flat_hashes_is_burst_likely():
    # Same framing held the whole time (a safety burst/double-press) --
    # every frame's content_hash is identical, so the max pairwise
    # distance is 0, well under the threshold.
    frames = [
        make_frame(Path(f"f{i}.raf"), mtime=float(i), brightness=70.0, content_hash=0x0F0F0F0F0F0F0F0F)
        for i in range(4)
    ]
    classification, max_dist = core.classify_close_exposure_group(frames)
    assert classification == "burst_likely"
    assert max_dist == 0


def test_classify_close_exposure_group_drifting_hashes_is_panorama_likely():
    # Composition drifts steadily as the camera pans -- each frame's
    # content_hash differs more from the first frame's than the last,
    # with the first/last pair (not neighbors) the most different of all.
    # Real Elk Lake-style case: exposure barely varies (see
    # test_panorama_burst_spread_falls_under_min_ratio), but scene content
    # does not hold still the way a real burst's does.
    hashes = [0x0000000000000000, 0x00000000000000FF, 0x000000000000FFFF, 0x0000000000FFFFFF]
    frames = [
        make_frame(Path(f"f{i}.raf"), mtime=float(i), brightness=70.0, content_hash=h)
        for i, h in enumerate(hashes)
    ]
    classification, max_dist = core.classify_close_exposure_group(frames)
    assert classification == "panorama_likely"
    assert max_dist == core.hamming_distance(hashes[0], hashes[-1])


def test_classify_close_exposure_group_respects_custom_threshold():
    frames = [
        make_frame(Path("f0.raf"), 0, brightness=70.0, content_hash=0x0),
        make_frame(Path("f1.raf"), 1, brightness=70.0, content_hash=0xFF),  # 8 bits different
    ]
    assert core.classify_close_exposure_group(frames, threshold=20)[0] == "burst_likely"
    assert core.classify_close_exposure_group(frames, threshold=4)[0] == "panorama_likely"


def test_classify_close_exposure_group_returns_unknown_for_fewer_than_two_frames():
    frames = [make_frame(Path("f0.raf"), 0, brightness=70.0, content_hash=0x0)]
    assert core.classify_close_exposure_group(frames) == ("unknown", 0)
    assert core.classify_close_exposure_group([]) == ("unknown", 0)


def test_scan_folder_classifies_excluded_panorama_burst(tmp_path, monkeypatch):
    """Extends test_scan_folder_excludes_panorama_burst_from_bracket_sets:
    same Elk Lake-shaped exposure data, but now with content_hash values
    that drift across the set like a real pano sweep -- the excluded
    group must come back labeled panorama_likely, not just "excluded"."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["XT1A9508.RAF", "XT1A9509.RAF", "XT1A9510.RAF"]
    mtimes = [1474852356.0, 1474852360.0, 1474852362.0]
    brightnesses = [66.9, 72.1, 72.5]
    # 0, 12, 28 bits set -- max pairwise distance (first vs. last) is 28,
    # comfortably over the default 20-bit threshold.
    hashes = [0x0000000000000000, 0x0000000000000FFF, 0x000000000FFFFFFF]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b, content_hash=h)
        for n, t, b, h in zip(names, mtimes, brightnesses, hashes)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert len(result.excluded_bursts) == 1
    burst = result.excluded_bursts[0]
    assert burst.classification == "panorama_likely"
    assert burst.max_content_hash_distance == core.hamming_distance(hashes[0], hashes[-1])
    assert result.n_panorama_likely == 1
    assert result.n_burst_likely == 0
    # A keeper is proposed, but resolution defaults to leave_alone --
    # nothing here was actually moved.
    assert burst.resolution == "leave_alone"
    assert sum(1 for fr in burst.frames if fr.action == "keep") == 1
    assert result.n_move == 0


def test_scan_folder_classifies_excluded_burst_as_burst_likely(tmp_path, monkeypatch):
    """Same shape, but content_hash holds steady (a real safety burst,
    not a pano) -- must come back burst_likely."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    names = ["XT1A9508.RAF", "XT1A9509.RAF", "XT1A9510.RAF"]
    mtimes = [1474852356.0, 1474852360.0, 1474852362.0]
    brightnesses = [66.9, 72.1, 72.5]
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b, content_hash=0x1234)
        for n, t, b in zip(names, mtimes, brightnesses)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    burst = result.excluded_bursts[0]
    assert burst.classification == "burst_likely"
    assert result.n_burst_likely == 1
    assert result.n_panorama_likely == 0


def test_apply_folder_leaves_excluded_burst_alone_by_default(tmp_path):
    """A fresh scan's excluded_bursts always default to resolution
    "leave_alone" -- apply must not move anything in them, even though
    each frame already carries a proposed "action"."""
    folder = tmp_path / "shoot"
    keep = touch(folder / "p1.raf", b"p1-data")
    move1 = touch(folder / "p2.raf", b"p2-data")
    move2 = touch(folder / "p3.raf", b"p3-data")

    decisions = {
        "_comment": "test",
        "sets": [],
        "excluded_bursts": [{
            "burst": 1,
            "resolution": "leave_alone",
            "spread_ratio": 1.05,
            "classification": "panorama_likely",
            "max_content_hash_distance": 28,
            "frames": [
                {"path": "p1.raf", "action": "keep"},
                {"path": "p2.raf", "action": "move"},
                {"path": "p3.raf", "action": "move"},
            ],
        }],
    }
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")

    result = core.apply_folder(folder, holding_name="_Culls")

    assert result.moved == 0
    assert keep.exists() and move1.exists() and move2.exists()
    assert not (folder / "_Culls").exists()


def test_apply_folder_moves_excluded_burst_when_resolution_is_archive_best(tmp_path):
    """Flipping resolution to "archive_best" (Neil's explicit yes) makes
    apply treat the group exactly like a bracket set: move every frame
    whose proposed "action" is "move", keep the rest."""
    folder = tmp_path / "shoot"
    keep = touch(folder / "p1.raf", b"p1-data")
    move1 = touch(folder / "p2.raf", b"p2-data")
    move2 = touch(folder / "p3.raf", b"p3-data")

    decisions = {
        "_comment": "test",
        "sets": [],
        "excluded_bursts": [{
            "burst": 1,
            "resolution": "archive_best",
            "spread_ratio": 1.05,
            "classification": "burst_likely",
            "max_content_hash_distance": 2,
            "frames": [
                {"path": "p1.raf", "action": "keep"},
                {"path": "p2.raf", "action": "move"},
                {"path": "p3.raf", "action": "move"},
            ],
        }],
    }
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")

    result = core.apply_folder(folder, holding_name="_Culls")

    assert result.moved == 2
    assert keep.exists()
    assert not move1.exists() and not move2.exists()
    holding = folder / "_Culls"
    assert (holding / "p2.raf").exists() and (holding / "p3.raf").exists()


def test_carry_forward_excluded_resolutions_preserves_archive_best_choice():
    previous = {
        "excluded_bursts": [{
            "burst": 1, "resolution": "archive_best",
            "frames": [{"path": "a.raf"}, {"path": "b.raf"}, {"path": "c.raf"}],
        }],
    }
    burst = core.ExcludedBurst(
        frames=[
            make_frame(Path("a.raf"), 0, brightness=70.0),
            make_frame(Path("b.raf"), 1, brightness=70.0),
            make_frame(Path("c.raf"), 2, brightness=70.0),
        ],
        index=1,  # renumbered the same way by this fresh scan
    )
    result = core.ScanResult(folder=Path("."), excluded_bursts=[burst])

    n = core.carry_forward_excluded_resolutions(result, previous)

    assert n == 1
    assert burst.resolution == "archive_best"


def test_carry_forward_excluded_resolutions_ignores_changed_group_membership():
    # A different set of files under the same index -- e.g. a file was
    # added or removed from this folder since the last scan -- must NOT
    # inherit the old resolution; it's really a different group.
    previous = {
        "excluded_bursts": [{
            "burst": 1, "resolution": "archive_best",
            "frames": [{"path": "a.raf"}, {"path": "b.raf"}],
        }],
    }
    burst = core.ExcludedBurst(
        frames=[
            make_frame(Path("a.raf"), 0, brightness=70.0),
            make_frame(Path("b.raf"), 1, brightness=70.0),
            make_frame(Path("new.raf"), 2, brightness=70.0),
        ],
        index=1,
    )
    result = core.ScanResult(folder=Path("."), excluded_bursts=[burst])

    n = core.carry_forward_excluded_resolutions(result, previous)

    assert n == 0
    assert burst.resolution == "leave_alone"


def test_scan_folder_treats_bracketed_panorama_positions_as_independent_bracket_sets(tmp_path, monkeypatch):
    """Neil's "bracketed panorama" case: two pan positions, each fired as
    its own 3-frame exposure bracket, back to back with no real time gap.
    Each position must become its own bracket set with its own keeper --
    exactly the "reduce to one frame per sweep portion" he described --
    with nothing landing in excluded_bursts. This already works today via
    group_into_sets' brightness-reset split; this test just locks it in."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    # Position 1: AEB ramp 4 -> 8 -> 29 (real-shaped values, see
    # test_real_bracket_spread_clears_min_ratio), then position 2 resets
    # back down to its own 4 -> 8 -> 29 ramp, fired right after.
    names = [f"pos{p}_{i}.raf" for p in (1, 2) for i in range(3)]
    brightnesses = [3.9, 7.7, 29.0] * 2
    mtimes = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # all within one --gap window
    for n in names:
        touch(folder / n)

    frames_by_name = {
        n: make_frame(folder / n, mtime=t, brightness=b)
        for n, t, b in zip(names, mtimes, brightnesses)
    }

    def fake_score_frame(path, focal_length_mm=None):
        return frames_by_name[path.name]

    monkeypatch.setattr(core, "score_frame", fake_score_frame)
    result = core.scan_folder(folder, gap_seconds=6.0)

    assert result.excluded_bursts == []
    assert len(result.bracket_sets) == 2
    for bset in result.bracket_sets:
        assert len(bset.frames) == 3
        assert sum(1 for fr in bset.frames if fr.action == "keep") == 1
        assert sum(1 for fr in bset.frames if fr.action == "move") == 2


def _bracket_decisions(folder):
    decisions = {"sets": [{"set": 1, "frames": [
        {"path": "keep.raf", "action": "keep"},
        {"path": "move.raf", "action": "move"},
    ]}]}
    touch(folder / "keep.raf")
    touch(folder / "move.raf", b"new")
    touch(folder / "move.xmp", b"xmp")
    (folder / core.DECISIONS_JSON_NAME).write_text(json.dumps(decisions), encoding="utf-8")


def test_parse_archive_pairs_defaults_to_sibling_archive(tmp_path):
    photos = tmp_path / "Photos"
    pairs = core.parse_archive_pairs([str(photos), ""])
    assert pairs == [(photos.resolve(), photos.resolve().parent / "PhotosRetired")]


def test_parse_archive_pairs_rejects_unsafe_lists(tmp_path):
    photos = tmp_path / "Photos"
    for lines in (
        [f"{photos} = {photos / 'Archive'}"],
        [f"{photos} = {photos}"],
        [str(photos), str(photos)],
        ["Photos = Elsewhere"],
        [f"{photos} = "],
        [f"{photos} = {tmp_path / 'a'}", f"{tmp_path / 'other'} = {photos / 'x'}"],
    ):
        with pytest.raises(ValueError):
            core.parse_archive_pairs(lines)


def test_apply_folder_mirrors_path_under_archive_root_for_its_drive(tmp_path):
    e_photos, f_photos = tmp_path / "e" / "Photos", tmp_path / "f" / "Photos"
    pairs = core.parse_archive_pairs([str(e_photos), str(f_photos)])
    shoot = f_photos / "2016" / "Elk Lake"
    _bracket_decisions(shoot)

    result = core.apply_folder(shoot, archive_pairs=pairs)

    dest = tmp_path / "f" / "PhotosRetired" / "2016" / "Elk Lake"
    assert result.moved == 2 and result.holding_dir == dest.resolve()
    assert (dest / "move.raf").exists() and (dest / "move.xmp").exists()
    assert (shoot / "keep.raf").exists() and not (shoot / core.DEFAULT_HOLDING_FOLDER).exists()


def test_apply_folder_through_a_link_uses_the_real_drive(tmp_path):
    photos = tmp_path / "e" / "Photos"
    shoot = photos / "2016" / "shoot"
    _bracket_decisions(shoot)
    virtual = tmp_path / "__Photos"
    try:
        virtual.symlink_to(photos, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")

    core.apply_folder(virtual / "2016" / "shoot", archive_pairs=core.parse_archive_pairs([str(photos)]))

    assert (tmp_path / "e" / "PhotosRetired" / "2016" / "shoot" / "move.raf").exists()


def test_apply_folder_never_overwrites_an_archived_file(tmp_path):
    photos = tmp_path / "Photos"
    shoot = photos / "shoot"
    _bracket_decisions(shoot)
    old = touch(tmp_path / "PhotosRetired" / "shoot" / "move.xmp", b"old")

    result = core.apply_folder(shoot, archive_pairs=core.parse_archive_pairs([str(photos)]))

    assert result.moved == 0 and result.errors
    assert old.read_bytes() == b"old"
    assert (shoot / "move.raf").exists() and (shoot / "move.xmp").exists()


def test_apply_folder_outside_listed_roots_uses_holding_folder(tmp_path):
    shoot = tmp_path / "elsewhere"
    _bracket_decisions(shoot)

    core.apply_folder(shoot, archive_pairs=core.parse_archive_pairs([str(tmp_path / "Photos")]))

    assert (shoot / core.DEFAULT_HOLDING_FOLDER / "move.raf").exists()


def test_recursive_discovery_skips_archive_roots(tmp_path):
    touch(tmp_path / "Photos" / "a.raf")
    touch(tmp_path / "PhotosRetired" / "b.raf")
    touch(tmp_path / "PhotosRetired" / core.DECISIONS_JSON_NAME, b"{}")
    pairs = core.parse_archive_pairs([str(tmp_path / "Photos")])

    assert core.discover_shoot_folders(tmp_path, True, archive_pairs=pairs) == [(tmp_path / "Photos").resolve()]
    assert core.discover_decision_folders(tmp_path, True, archive_pairs=pairs) == []


def _scan_hdr_like(folder, monkeypatch, **kwargs):
    names = ["a.raf", "b.raf", "c.raf"]
    for n in names:
        if not (folder / n).exists():
            touch(folder / n)
    frames = {
        n: make_frame(folder / n, mtime=float(i), brightness=b, clip_hi=c)
        for i, (n, b, c) in enumerate(zip(names, [4.0, 30.0, 120.0], [0.0, 1.0, 40.0]))
    }
    monkeypatch.setattr(core, "score_frame", lambda p, focal_length_mm=None: frames[p.name])
    return core.scan_folder(folder, gap_seconds=6.0, **kwargs)


def test_hold_doubtful_keeps_hdr_like_set_and_does_not_stick(tmp_path, monkeypatch):
    result = _scan_hdr_like(tmp_path, monkeypatch, hold_doubtful=True)
    assert result.bracket_sets[0].held and result.n_move == 0
    html = result.html_path.read_text(encoding="utf-8")
    assert "Your call (1)" in html and "Brackets (0)" in html
    assert core.apply_folder(tmp_path).moved == 0
    # An untouched hold is not a decision: it is still waiting after a rescan.
    again = _scan_hdr_like(tmp_path, monkeypatch)
    assert again.bracket_sets[0].held and again.n_move == 0


def test_hold_doubtful_respects_an_earlier_review(tmp_path, monkeypatch):
    first = _scan_hdr_like(tmp_path, monkeypatch)
    saved = json.loads(first.json_path.read_text(encoding="utf-8"))
    for fr in saved["sets"][0]["frames"]:
        fr["action"] = "keep" if fr["path"] == saved["sets"][0]["suggested"] else "move"
    first.json_path.write_text(json.dumps(saved), encoding="utf-8")
    result = _scan_hdr_like(tmp_path, monkeypatch, hold_doubtful=True)
    assert not result.bracket_sets[0].held and result.n_move == 2


def test_second_apply_is_quiet_about_already_moved_files(tmp_path):
    _bracket_decisions(tmp_path)
    assert core.apply_folder(tmp_path).moved == 2
    again = core.apply_folder(tmp_path)
    assert again.moved == 0 and not again.errors


def test_report_lists_your_call_in_its_own_tab(tmp_path, monkeypatch):
    names = [f"{g}{i}.raf" for g in ("b", "p") for i in range(3)]
    values = dict(zip(names, [(0, 4.0), (1, 8.0), (2, 29.0), (100, 70.0), (101, 71.0), (102, 72.0)]))
    for n in names:
        touch(tmp_path / n)
    monkeypatch.setattr(core, "score_frame", lambda p, focal_length_mm=None: make_frame(
        tmp_path / p.name, mtime=float(values[p.name][0]), brightness=values[p.name][1]))
    html = core.scan_folder(tmp_path, gap_seconds=6.0).html_path.read_text(encoding="utf-8")
    for label in ("Brackets (1)", "Your call (0)", "Panos and bursts (1)"):
        assert label in html


def test_thumbnails_are_not_saved_with_an_image_extension(tmp_path, monkeypatch):
    from PIL import Image

    touch(tmp_path / "a.raf")
    old = touch(tmp_path / core.THUMBS_DIR_NAME / "a.jpg")
    monkeypatch.setattr(core, "score_frame", lambda p, focal_length_mm=None: (
        make_frame(p, mtime=0.0, brightness=50.0), Image.new("RGB", (8, 8))))

    core.scan_folder(tmp_path)

    thumbs = list((tmp_path / core.THUMBS_DIR_NAME).iterdir())
    assert [t.name for t in thumbs] == ["a.thumb"] and not old.exists()
    assert thumbs[0].read_bytes().startswith(b"\xff\xd8")


# --- exposure-settings bracket detection ---------------------------------

def shot(i, brightness, stops, mtime=None, f_number=4.0, base=1 / 250):
    fr = make_frame(Path(f"e{i}.raf"), float(i if mtime is None else mtime), brightness)
    fr.exposure_time, fr.f_number, fr.iso = base * 2 ** stops, f_number, 200.0
    return fr


def shots(pairs):
    return [shot(i, b, s) for i, (b, s) in enumerate(pairs)]


def test_three_quarter_stop_bracket_is_a_bracket_despite_low_brightness_ratio():
    frames = shots([(110, 0), (85, -0.75), (138, 0.75)])
    assert core.brightness_spread_ratio(frames) < core.MIN_BRACKET_SPREAD_RATIO
    assert core.is_exposure_bracket(frames)


def test_auto_exposure_panorama_is_not_a_bracket():
    # Settings swing two stops; brightness stays level or goes the other way.
    assert not core.is_exposure_bracket(shots([(118, 0), (124, -1), (116, -2)]))
    assert not core.is_exposure_bracket(shots([(110, 0), (111, 1), (112, 2)]))


def test_same_settings_is_not_a_bracket_even_if_brightness_varies():
    assert not core.is_exposure_bracket(shots([(40, 0), (110, 0), (150, 0)]))


def test_one_third_stop_jitter_is_not_a_bracket():
    assert not core.is_exposure_bracket(shots([(100, 0), (108, 0.33)]))


def test_manual_lens_without_aperture_uses_shutter_and_iso():
    frames = [shot(i, b, s, f_number=None) for i, (b, s) in enumerate([(70, -1), (105, 0), (150, 1)])]
    assert core.is_exposure_bracket(frames)


def test_without_camera_settings_nothing_is_a_bracket():
    wide = [make_frame(Path(f"w{i}.raf"), i, b, exif=False) for i, b in enumerate([20, 60, 120])]
    assert not core.is_exposure_bracket(wide)


@pytest.mark.parametrize("order", [(0, -0.75, 0.75), (-0.75, 0, 0.75), (0, -2, 2)])
def test_back_to_back_brackets_split_one_per_sweep_position(order):
    frames = [shot(i, 100 * 2 ** (s / 2.2), s) for i, s in enumerate(order * 3)]
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [3, 3, 3]


def test_back_to_back_brackets_split_when_light_drifts():
    pairs = [-1, 0, 1, -0.6, 0.4, 1.4]
    frames = [shot(i, 100 * 2 ** (s / 2.2), s) for i, s in enumerate(pairs)]
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [3, 3]


def test_auto_exposure_panorama_stays_one_group():
    frames = shots([(118, 0), (124, -1.5), (116, 0), (121, -1.5)])
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [4]


def test_scan_folder_uses_exif_and_fills_in_old_cache(tmp_path, monkeypatch):
    folder = tmp_path / "shoot"
    names = ["a.raf", "b.raf", "c.raf"]
    for n in names:
        touch(folder / n)
    levels = dict(zip(names, [(85, -0.75), (110, 0), (138, 0.75)]))

    def fake_score(p, focal_length_mm=None):
        st = p.stat()
        fr = core.Frame(path=p, mtime=st.st_mtime, size_bytes=st.st_size,
                        mean_brightness=levels[p.name][0], sharpness=10.0)
        return fr, core.Image.new("RGB", (8, 8))

    monkeypatch.setattr(core, "score_frame", fake_score)
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {})
    first = core.scan_folder(folder, gap_seconds=600)
    assert first.bracket_sets == [] and len(first.excluded_bursts) == 1

    # Rescan from cache: the exposure settings are read and now decide.
    monkeypatch.setattr(core, "score_frame", lambda *a, **k: pytest.fail("cache miss"))
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {
        p.name: {"focal_length_mm": None, "exposure_time": 0.004 * 2 ** levels[p.name][1],
                 "f_number": 4.0, "iso": 200.0} for p in paths})
    second = core.scan_folder(folder, gap_seconds=600)
    assert len(second.bracket_sets) == 1 and second.excluded_bursts == []
    assert not second.bracket_sets[0].close_exposure


def test_regrouped_set_never_loses_its_keeper_to_old_picks(tmp_path):
    frames = [make_frame(Path(f"r{i}.raf"), i, b) for i, b in enumerate([20, 60, 120])]
    for fr, a in zip(frames, ["move", "move", "keep"]):
        fr.action = a
    result = core.ScanResult(folder=tmp_path, bracket_sets=[core.BracketSet(index=1, frames=frames)])
    # Last time these were part of a six-frame set whose keeper was elsewhere.
    old = [{"path": f"r{i}.raf", "action": "move"} for i in range(5)] + [{"path": "r5.raf", "action": "keep"}]
    assert core.carry_forward_overrides(result, {"sets": [{"frames": old}]}) == 0
    assert [fr.action for fr in frames] == ["move", "move", "keep"]
    # The same three frames all marked "move" last time was a real choice.
    core.carry_forward_overrides(result, {"sets": [{"frames": old[:3]}]})
    assert [fr.action for fr in frames] == ["move", "move", "move"]


def test_matching_settings_pick_on_sharpness_not_brightness():
    # Real numbers from Blatnick Park RX01852-1855.
    frames = shots([(56, 0), (74, 0), (60, 0), (65, 0)])
    for fr, sharp in zip(frames, [139, 169, 190, 173]):
        fr.sharpness = sharp
    assert core.choose_keeper(frames, recoverable_clip_pct=5.0) is frames[2]


def test_carry_forward_keeps_your_frame_choice_in_an_approved_group():
    frames = [make_frame(Path(f"g{i}.raf"), i, 50) for i in range(3)]
    for fr, a in zip(frames, ["keep", "move", "move"]):
        fr.action = a
    burst = core.ExcludedBurst(frames=frames, index=1)
    result = core.ScanResult(folder=Path("."), excluded_bursts=[burst])
    mine = [{"path": "g0.raf", "action": "move"}, {"path": "g1.raf", "action": "keep"},
            {"path": "g2.raf", "action": "keep"}]

    # Left alone: the saved actions are only old proposals.
    core.carry_forward_excluded_resolutions(
        result, {"excluded_bursts": [{"resolution": "leave_alone", "frames": mine}]})
    assert [fr.action for fr in frames] == ["keep", "move", "move"]

    core.carry_forward_excluded_resolutions(
        result, {"excluded_bursts": [{"resolution": "archive_best", "frames": mine}]})
    assert [fr.action for fr in frames] == ["move", "keep", "keep"]
    assert burst.resolution == "archive_best"


def test_report_gives_each_burst_frame_its_own_box_and_numbers(tmp_path):
    frames = [make_frame(tmp_path / f"g{i}.raf", i, 50, sharpness=100 + i) for i in range(2)]
    frames[0].action, frames[1].action = "move", "keep"
    result = core.ScanResult(folder=tmp_path, excluded_bursts=[core.ExcludedBurst(frames=frames, index=1)])
    result.html_path = tmp_path / core.REPORT_HTML_NAME
    result.json_path = tmp_path / core.DECISIONS_JSON_NAME
    core.build_report(result)
    html = result.html_path.read_text(encoding="utf-8")
    assert html.count('type="checkbox" class="keep-box"') == 2
    assert "sharpness 101" in html and "clip-lo" in html


def test_exiftool_runs_without_opening_a_console_window(tmp_path, monkeypatch):
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return type("P", (), {"stdout": "[]"})()

    monkeypatch.setattr(core, "_find_exiftool", lambda: "exiftool")
    monkeypatch.setattr(core.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(core.subprocess, "run", fake_run)
    core.read_exif_batch([touch(tmp_path / "a.raf")])
    assert seen["creationflags"] == 0x08000000


def test_grouping_uses_capture_time_not_file_date():
    # Processed together (same file date) but taken minutes apart.
    frames = [make_frame(Path(f"p{i}.dng"), 1000.0 + i, 100) for i in range(3)]
    for fr, taken in zip(frames, [0.0, 300.0, 600.0]):
        fr.capture_time = taken
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [1, 1, 1]
    # Taken together but copied at different times.
    for i, fr in enumerate(frames):
        fr.mtime, fr.capture_time = i * 500.0, 50.0 + i
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [3]


def test_parse_capture_time():
    a = core.parse_capture_time("2006:01:01 14:30:05")
    assert core.parse_capture_time("2006:01:01 14:30:07", "50") - a == pytest.approx(2.5)
    assert core.parse_capture_time(None) is None
    assert core.parse_capture_time("0000:00:00 00:00:00") is None


def test_a_bracket_needs_three_different_settings():
    assert not core.is_exposure_bracket(shots([(60, -1), (140, 1)]))
    assert not core.is_exposure_bracket(shots([(60, -1), (60, -1), (140, 1)]))
    assert not core.is_exposure_bracket(shots([(80, -0.33), (100, 0), (125, 0.33)]))


def test_dng_is_not_scanned_but_merged_dng_is_noted(tmp_path):
    touch(tmp_path / "a.raf")
    touch(tmp_path / "b.dng")
    touch(tmp_path / "a-HDR.dng")
    raws, merges = core.find_raw_files(tmp_path)
    assert [p.name for p in raws] == ["a.raf"]
    assert [p.name for p in merges] == ["a-HDR.dng"]


def test_different_dimensions_are_never_grouped():
    frames = [make_frame(Path(f"d{i}.raf"), i, 100) for i in range(4)]
    for fr, size in zip(frames, [(6000, 4000)] * 2 + [(4000, 3000)] * 2):
        fr.width, fr.height = size
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [2, 2]


def test_score_frame_takes_orientation_from_the_picture_not_the_flag(tmp_path, monkeypatch):
    buf = core.io.BytesIO()
    core.Image.new("RGB", (40, 60)).save(buf, format="JPEG")   # already upright

    class FakeRaw:
        sizes = type("S", (), {"flip": 0, "width": 6000, "height": 4000})()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            fmt = type("F", (), {"name": "JPEG"})()
            return type("T", (), {"format": fmt, "data": buf.getvalue()})()

    monkeypatch.setattr(core.rawpy, "imread", lambda p: FakeRaw())
    fr, _ = core.score_frame(touch(tmp_path / "a.raf"))
    assert (fr.orientation, fr.width, fr.height) == ("portrait", 4000, 6000)


def _slow(times, start=0.0):
    frames = [make_frame(Path(f"s{i}.raf"), start + i, 100) for i in range(len(times))]
    for fr, t in zip(frames, times):
        fr.exposure_time = t
    return frames


def test_slow_series_is_judged_on_the_longest_shutter_speed():
    assert not core.is_slow_series(_slow([1 / 15, 0.25, 1 / 60]), 0.25)
    assert core.is_slow_series(_slow([0.25, 1.0, 1 / 15]), 0.51)
    assert core.is_slow_series(_slow([0.4, 1.5, 0.1]), 0.25)
    assert not core.is_slow_series(_slow([0.4, 1.5, 0.1]), 0)


def test_long_exposures_with_noise_reduction_stay_together():
    frames = _slow([2.5, 10.0, 0.625])
    for fr, t in zip(frames, [0.0, 3.0, 23.0]):
        fr.mtime = t
    assert [len(g) for g in core.group_into_sets(frames, gap_seconds=6.0)] == [3]


def test_scan_leaves_slow_series_alone(tmp_path, monkeypatch):
    frames = {}
    for i, (name, t) in enumerate(zip(["a.raf", "b.raf", "c.raf"], [0.5, 2.0, 0.125])):
        fr = make_frame(touch(tmp_path / name), mtime=i, brightness=[100, 190, 50][i])
        fr.exposure_time = t
        frames[name] = fr
    monkeypatch.setattr(core, "score_frame", lambda p, **k: frames[p.name])
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {})
    off = core.scan_folder(tmp_path, skip_slower_than=0)
    on = core.scan_folder(tmp_path)
    assert len(off.bracket_sets) == 1 and off.n_slow_series == 0
    assert not on.bracket_sets and not on.excluded_bursts and on.n_slow_series == 1
    assert all(fr.action == "keep" for fr in on.singles)


def test_old_canon_crw_files_are_found(tmp_path):
    touch(tmp_path / "a.CRW")
    assert [p.name for p in core.find_raw_files(tmp_path)[0]] == ["a.CRW"]


def test_settings_text():
    fr = make_frame(Path("a.raf"), 0, 100)
    fr.exposure_time, fr.f_number, fr.iso = 0.0125, 5.0, 200.0
    assert core.settings_text(fr) == "1/80 s &middot; f/5 &middot; ISO 200"
    fr.exposure_time, fr.f_number = 2.5, None
    assert core.settings_text(fr) == "2.5 s &middot; ISO 200"


def test_long_exposure_modes_and_blurred_pick_is_held(tmp_path, monkeypatch):
    frames = {}
    specs = [("a.raf", 0.0125, 100, 300.0), ("b.raf", 0.05, 190, 100.0), ("c.raf", 0.003125, 50, 500.0)]
    for i, (name, t, bright, sharp) in enumerate(specs):
        fr = make_frame(touch(tmp_path / name), mtime=i, brightness=bright)
        fr.exposure_time, fr.sharpness = t, sharp
        frames[name] = fr
    monkeypatch.setattr(core, "score_frame", lambda p, **k: frames[p.name])
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {})
    only = core.scan_folder(tmp_path, long_exposures="only")
    assert not only.bracket_sets and only.n_fast_series == 1
    plain = core.scan_folder(tmp_path)
    (bset,) = plain.bracket_sets
    assert bset.held and bset.suggested == "b.raf"
    assert all(fr.action == "keep" for fr in bset.frames)
    assert "may be blurred" in plain.html_path.read_text(encoding="utf-8")


def test_rescan_keeps_the_large_preview(tmp_path, monkeypatch):
    touch(tmp_path / "a.raf")
    touch(tmp_path / "b.raf")    # a pair, so both can be enlarged
    calls = []

    def fake(p, **k):
        calls.append(p)
        fr = make_frame(p, mtime=p.stat().st_mtime, brightness=100)
        fr.size_bytes = p.stat().st_size
        fr.width, fr.height, fr.preview = 60, 40, core.Image.new("RGB", (60, 40))
        return fr, core.Image.new("RGB", (6, 4))

    monkeypatch.setattr(core, "score_frame", fake)
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {})
    core.scan_folder(tmp_path)
    large = tmp_path / core.THUMBS_DIR_NAME / "a.large.thumb"
    assert large.exists()
    core.scan_folder(tmp_path)
    assert len(calls) == 2
    large.unlink()
    core.scan_folder(tmp_path)
    assert len(calls) == 3 and large.exists()


def test_apply_and_count_by_tab(tmp_path):
    def rows(*names):
        for n in names:
            touch(tmp_path / n)
        return [{"path": n, "action": "move"} for n in names]

    (tmp_path / core.DECISIONS_JSON_NAME).write_text(json.dumps({
        "sets": [{"set": 1, "held": False, "frames": rows("a.raf")},
                 {"set": 2, "held": True, "frames": rows("b.raf", "c.raf")}],
        "excluded_bursts": [{"burst": 1, "resolution": "archive_best", "frames": rows("d.raf")},
                            {"burst": 2, "resolution": "leave_alone", "frames": rows("e.raf")}],
    }), encoding="utf-8")
    assert core.count_marked([tmp_path]) == {"brackets": 1, "your_call": 2, "panos": 1}
    assert core.apply_folder(tmp_path, parts=("your_call",)).moved == 2
    assert (tmp_path / "a.raf").exists() and (tmp_path / "d.raf").exists()
    assert core.count_marked([tmp_path]) == {"brackets": 1, "your_call": 0, "panos": 1}
    assert core.apply_folder(tmp_path).moved == 2
    assert (tmp_path / "e.raf").exists()


@pytest.mark.parametrize("evs", [(0, 0.26, 0.74), (0, 0.6, 0.92)])
def test_pano_exposure_drift_is_not_a_bracket(evs):
    # Neil's London panos: three settings, but not three half-stop steps.
    assert not core.is_exposure_bracket(shots([(100 * 2 ** (e / 3), e) for e in evs]))


def test_half_stop_steps_count_despite_shutter_rounding():
    frames = shots([(80, -0.47), (100, 0), (125, 0.47)])
    assert core.is_exposure_bracket(frames)
    assert not core.is_exposure_bracket(frames, min_step=1.0)
    assert core.is_exposure_bracket(shots([(60, -1), (100, 0), (150, 1)]), min_step=1.0)


def test_existing_merged_file_gets_its_own_panel(tmp_path, monkeypatch):
    from PIL import Image
    names = ["a_XT1A0001.raf", "a_XT1A0002.raf", "a_XT1A0003.raf"]
    for name in names:
        touch(tmp_path / name)
    Image.new("RGB", (900, 600), "gray").save(tmp_path / "a_XT1A0001-HDR.tif")
    frames = {n: f for n, f in zip(names, shots([(60, -1), (100, 0), (150, 1)]))}
    for i, (n, f) in enumerate(frames.items()):
        f.path, f.mtime = tmp_path / n, float(i)
    monkeypatch.setattr(core, "score_frame", lambda p, **kw: frames[p.name])

    result = core.scan_folder(tmp_path, gap_seconds=6.0)

    bset = result.bracket_sets[0]
    assert [v[0] for v in bset.merged_views] == ["a_XT1A0001-HDR.tif"]
    assert (tmp_path / bset.merged_views[0][1]).exists()
    assert (tmp_path / bset.merged_views[0][2]).exists()
    html = result.html_path.read_text(encoding="utf-8")
    assert 'class="merged-panel"' in html and "Already merged" in html
    assert 'data-path="a_XT1A0001-HDR.tif"' not in html    # no keep box


def test_unreadable_merged_dng_still_listed(tmp_path):
    (tmp_path / "x-HDR.dng").write_bytes(b"not a dng")
    assert core._merged_thumbs(tmp_path / "x-HDR.dng", tmp_path) == ("", "")


def test_history_keeps_newest_first_and_both_dates():
    from bracket_cleaner import history
    h = history.record([], "A", "scanned", "2026-12-20")
    h = history.record(h, "B", "scanned", "2026-12-21")
    h = history.record(h, "A", "applied", "2026-12-22")
    assert [e["path"] for e in h] == ["A", "B"]
    assert history.describe(h[0]) == "scanned 2026-12-20, applied 2026-12-22"
    assert [e["path"] for e in history.remove(h, "A")] == ["B"]


def test_quoted_exif_numbers_are_still_read(tmp_path, monkeypatch):
    # exiftool quotes numbers with more than 16 decimals, e.g. 1/108 s.
    out = json.dumps([{"SourceFile": "a.crw", "ExposureTime": "0.00929068058595875",
                       "FNumber": 8, "ISO": 100, "FocalLength": "undef"}])
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": out})())
    values = core._run_exiftool("exiftool", [tmp_path / "a.crw"])["a.crw"]
    assert values["exposure_time"] == pytest.approx(1 / 107.6, rel=0.01)
    assert values["f_number"] == 8 and values["focal_length_mm"] is None


def test_large_preview_is_kept_only_for_grouped_frames(tmp_path, monkeypatch):
    touch(tmp_path / "a.raf")
    times = {"a.raf": 0, "b.raf": 1}

    def fake(p, **k):
        fr = make_frame(p, mtime=times[p.name], brightness=100)
        fr.size_bytes, fr.mtime = p.stat().st_size, p.stat().st_mtime
        fr.width, fr.height, fr.preview = 60, 40, core.Image.new("RGB", (60, 40))
        return fr, core.Image.new("RGB", (6, 4))

    monkeypatch.setattr(core, "score_frame", fake)
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: {})
    large = tmp_path / core.THUMBS_DIR_NAME / "a.large.thumb"
    core.scan_folder(tmp_path)
    assert not large.exists()    # a single frame can't be enlarged
    touch(tmp_path / "b.raf")    # now it has a neighbour
    core.scan_folder(tmp_path)
    assert large.exists()


def test_ev_texts_are_stops_from_the_middle_frame():
    def frame(t):
        fr = make_frame(core.Path("x.raf"), mtime=0, brightness=100)
        fr.exposure_time, fr.f_number, fr.iso = t, 8.0, 100.0
        return fr

    assert core.ev_texts([frame(1 / 125), frame(1 / 250), frame(1 / 60)]) == ["EV 0", "EV \u22121", "EV +1"]
    halves = [frame(1 / 100), frame(1 / 100 / 2 ** 0.5), frame(1 / 100 * 2 ** 1.5)]
    assert core.ev_texts(halves) == ["EV 0", "EV \u22121/2", "EV +1 1/2"]
    assert core.ev_texts([frame(None), frame(1 / 60)]) == ["", ""]


def test_index_leaves_out_folders_with_nothing_to_review(tmp_path):
    results = []
    for name, sets in (("has #1", 1), ("none", 0)):
        d = tmp_path / name
        d.mkdir()
        results.append(core.ScanResult(
            folder=d, n_raw=3, html_path=d / core.REPORT_HTML_NAME,
            bracket_sets=[core.BracketSet(index=1, frames=[])] * sets))
    html = core.write_index(tmp_path, results).read_text(encoding="utf-8")
    assert 'href="has%20%231/' in html
    assert "none/" not in html and "1 folder(s) with nothing to review" in html


def test_one_bad_folder_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        touch(tmp_path / name / "x.raf")
    seen = []

    def fake_scan(folder, *a, **k):
        seen.append(folder.name)
        if folder.name == "a":
            raise PermissionError("locked")
        return core.ScanResult(folder=folder)

    monkeypatch.setattr(core, "scan_folder", fake_scan)
    cli.main([str(tmp_path), "--recurse"])
    out = capsys.readouterr()
    assert seen == ["a", "b"] and "1 folder(s) FAILED" in out.out


def _sweeps(folder, monkeypatch, clips, start=(0, 10, 20)):
    """Bracketed sweeps of three frames each; clips gives each frame's clip %."""
    frames, settings = {}, {}
    for i, sweep in enumerate(clips):
        for j, (t, bright) in enumerate(zip((1 / 500, 1 / 160, 1 / 50), (40, 80, 130))):
            name = f"s{i}_{j}.raf"
            touch(folder / name)
            frames[name] = make_frame(folder / name, mtime=start[i] + j, brightness=bright, clip_hi=sweep[j])
            settings[name] = {"exposure_time": t, "f_number": 11.0, "iso": 160.0,
                              "capture_time": float(start[i] + j), "focal_length_mm": 23.0}

    def fake(p, focal_length_mm=None):
        fr = make_frame(p, mtime=frames[p.name].mtime, brightness=frames[p.name].mean_brightness,
                        clip_hi=frames[p.name].clip_hi_pct)
        return fr

    monkeypatch.setattr(core, "score_frame", fake)
    monkeypatch.setattr(core, "read_exif_batch", lambda paths: settings)


def _picks(result):
    return [s.suggested[-5] for s in result.bracket_sets]


def test_panorama_run_keeps_one_exposure(tmp_path, monkeypatch):
    # The first sweep alone would keep the bright frame; the others can't.
    _sweeps(tmp_path, monkeypatch, [(0, 0, 0.5), (0, 0, 11), (0, 0, 19)])
    result = core.scan_folder(tmp_path)
    assert _picks(result) == ["1", "1", "1"]
    assert all("EV 0" in s.run_note for s in result.bracket_sets)
    assert "look like one panorama run" in result.html_path.read_text(encoding="utf-8")


def test_sets_far_apart_are_picked_separately(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(0, 0, 0.5), (0, 0, 11)], start=(0, 300))
    result = core.scan_folder(tmp_path)
    assert _picks(result) == ["2", "1"]
    assert not any(s.run_note for s in result.bracket_sets)


def test_pick_over_the_clip_limit_is_held(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(3, 8, 20)], start=(0,))
    bset = core.scan_folder(tmp_path).bracket_sets[0]
    assert bset.over_limit and bset.held and all(f.action == "keep" for f in bset.frames)


def test_rescan_repicks_untouched_sets_but_keeps_changes(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(0, 0, 3), (0, 0, 3)], start=(0, 300))
    first = core.scan_folder(tmp_path, recoverable_clip_pct=5.0)
    assert _picks(first) == ["2", "2"]
    data = json.loads(first.json_path.read_text(encoding="utf-8"))
    for f in data["sets"][1]["frames"]:    # a hand-made choice in set 2
        f["action"] = "keep" if f["path"] == "s1_0.raf" else "move"
    first.json_path.write_text(json.dumps(data), encoding="utf-8")

    second = core.scan_folder(tmp_path, recoverable_clip_pct=1.0)
    kept = [[f.path.name for f in s.frames if f.action == "keep"] for s in second.bracket_sets]
    assert kept == [["s0_1.raf"], ["s1_0.raf"]]


def test_one_clipped_channel_counts():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[:5, :, 2] = 255    # blue only: overall brightness stays low
    gray = np.full((10, 10), 30, dtype=np.uint8)
    assert core.clipped_highlights_pct(rgb, gray) == 50.0


def test_report_links_each_group_to_lightroom(tmp_path, monkeypatch):
    folder = tmp_path / "Point Reyes & more"
    folder.mkdir()
    _sweeps(folder, monkeypatch, [(0, 0, 0)], start=(0,))
    html = core.scan_folder(folder).html_path.read_text(encoding="utf-8")
    assert "lightroom://com.nrs.showinlrc/show?d=" in html
    assert "Point%20Reyes%20%26%20more&amp;n=s0_0.raf&amp;n=s0_1.raf&amp;n=s0_2.raf" in html


def test_reports_hide_what_has_been_moved(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder, clips in ((a, (0, 0, 0)), (b, (3, 8, 20))):    # b's set is held
        folder.mkdir()
        _sweeps(folder, monkeypatch, [clips], start=(0,))
        result = core.scan_folder(folder)
    # A report from before 1.17.0 used the old selector.
    page = a / core.REPORT_HTML_NAME
    page.write_text(page.read_text(encoding="utf-8").replace(".group:not([data-done])", ".group"),
                    encoding="utf-8")
    results = []
    for folder, clips in ((a, (0, 0, 0)), (b, (3, 8, 20))):
        _sweeps(folder, monkeypatch, [clips], start=(0,))
        results.append(core.scan_folder(folder))
    core.write_index(tmp_path, results)

    core.refresh_reports(tmp_path, [a, b])    # nothing moved yet
    index = tmp_path / core.INDEX_HTML_NAME
    assert 'href="a/' in index.read_text(encoding="utf-8")
    assert 'data-done="1"' not in page.read_text(encoding="utf-8")

    moved = core.apply_folder(a, core.DEFAULT_HOLDING_FOLDER)
    assert moved.moved == 2
    core.refresh_reports(tmp_path, [a, b])
    html = page.read_text(encoding="utf-8")
    assert 'data-done="1"' in html and "Brackets (0)" in html and ".group:not([data-done])" in html
    text = index.read_text(encoding="utf-8")
    assert 'href="a/' not in text and 'href="b/' in text and "1 of 2 folder(s) finished" in text

    for f in (a / core.DEFAULT_HOLDING_FOLDER).iterdir():    # undo by dragging back
        f.rename(a / f.name)
    core.refresh_reports(tmp_path, [a, b])
    html = page.read_text(encoding="utf-8")
    assert 'data-done="1"' not in html and "Brackets (1)" in html and "done-note" not in html
    assert 'href="a/' in index.read_text(encoding="utf-8")


def test_frames_kept_from_moved_sets_are_not_grouped_again(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(0, 0, 0)] * 4, start=(0, 3, 6, 9))
    core.scan_folder(tmp_path)
    assert core.apply_folder(tmp_path, core.DEFAULT_HOLDING_FOLDER).moved == 8
    for _ in range(2):    # still remembered on the scan after next
        again = core.scan_folder(tmp_path)
        assert not again.bracket_sets and not again.excluded_bursts
        assert len(again.settled) == 4


def test_repeated_exposures_are_split_from_the_next_bracket(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(0, 0, 0)] * 4, start=(0, 3, 6, 9))
    for i in range(3):
        for j in (0, 2):
            (tmp_path / f"s{i}_{j}.raf").unlink()
    result = core.scan_folder(tmp_path)
    assert [sorted(f.path.name for f in s.frames) for s in result.bracket_sets] == [
        ["s3_0.raf", "s3_1.raf", "s3_2.raf"]]


def test_set_with_a_repeated_exposure_is_held(tmp_path):
    frames = [make_frame(tmp_path / f"{n}.raf", mtime=n, brightness=b) for n, b in enumerate((40, 80, 80))]
    for fr, t in zip(frames, (1 / 500, 1 / 160, 1 / 160)):
        fr.exposure_time, fr.f_number, fr.iso = t, 11.0, 160.0
    bset = core.BracketSet(index=1, frames=frames, close_exposure=False, spread_ratio=2.0)
    core._set_pick(bset, frames[0], 1.0)
    assert "share an exposure" in core.hold_reason(bset)


def test_infinite_numbers_never_reach_the_page():
    assert core.json_safe({"a": [float("inf"), float("nan"), 1.5]}) == {"a": [None, None, 1.5]}


def test_keep_suggested_ticks_untouched_sets_and_can_be_undone(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(20, 20, 20)], start=(0,))    # over the limit: held
    result = core.scan_folder(tmp_path)
    assert result.bracket_sets[0].held

    def actions():
        data = json.loads(result.json_path.read_text(encoding="utf-8"))
        return [f["action"] for f in data["sets"][0]["frames"]]

    assert core.keep_suggested([tmp_path]) == (1, 1)
    assert sorted(actions()) == ["keep", "move", "move"]
    assert core.keep_suggested([tmp_path]) == (0, 0)
    assert core.keep_suggested([tmp_path], undo=True) == (1, 1)
    assert actions() == ["keep"] * 3


def test_old_report_gets_the_current_script(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(0, 0, 0)], start=(0,))
    result = core.scan_folder(tmp_path)
    html = result.html_path.read_text(encoding="utf-8")
    old = html.replace("keep-all-suggested", "gone")
    assert "keep-all-suggested" in core._current_script(old)


def test_keep_suggested_leaves_sets_with_repeated_exposures(tmp_path, monkeypatch):
    _sweeps(tmp_path, monkeypatch, [(20, 20, 20)], start=(0,))
    result = core.scan_folder(tmp_path)
    data = json.loads(result.json_path.read_text(encoding="utf-8"))
    data["sets"][0]["repeats"] = True
    result.json_path.write_text(json.dumps(data), encoding="utf-8")
    assert core.keep_suggested([tmp_path]) == (0, 0)
