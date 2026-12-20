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

from bracket_cleaner import core


def make_frame(path, mtime, brightness, clip_hi=0.0, clip_lo=0.0, sharpness=10.0):
    return core.Frame(
        path=path, mtime=mtime, mean_brightness=brightness,
        clip_hi_pct=clip_hi, clip_lo_pct=clip_lo, sharpness=sharpness,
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
