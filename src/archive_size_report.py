"""
archive_size_report.py -- "How big does the archive drive need to be?"

A read-only companion to bracket-cleaner. It never writes a report,
decisions file, or thumbnail into any of your shoot folders, and it never
moves or deletes anything -- it only *measures* what today's bracket-cleaner
policy would move, across an entire tree, so you can size a drive before
committing one.

It reuses bracket_cleaner.core's exact detection logic (grouping, keeper
choice, pano/burst exclusion) so the estimate matches what the real tool
would actually do -- this is not a reimplementation with its own rules that
could quietly drift from bracket-cleaner's behavior.

WHAT IT COUNTS
--------------
For every bracket set bracket-cleaner would detect with its DEFAULT
settings (tiebreak_close_groups=False, same --gap/--recoverable-clip you'd
use normally): every frame *except* the chosen keeper counts as an archive
candidate, and its file size is added to the total.

WHAT IT DOES NOT COUNT (today)
-------------------------------
- Time-clustered groups whose exposure barely varies (spread_ratio under
  core.MIN_BRACKET_SPREAD_RATIO) -- these are left alone by bracket-cleaner
  by default because they're probably a panorama sweep or same-exposure
  burst, not a real bracket. They're reported separately (count + bytes)
  so you can see how big that category is, but they are NOT added to the
  archive total, because nothing moves them today.
- Edit-lineage TIFF/PSD generations (a separate, not-yet-built problem).
- The "HDR source" and "panorama source" categories' eventual special
  retention rule (design doc: keep the merged output, archive the sources)
  -- that distinction doesn't exist in bracket-cleaner yet, so any set
  bracket-cleaner currently flags "needs_merge" (HDR-like) is counted the
  same as an ordinary bracket here: every non-keeper frame, in full. Those
  sets are also broken out separately below so you can see how much of the
  total they represent.
- The design doc's future "keep only the frame(s) adjacent to the pick"
  trimming -- this reports what bracket-cleaner would move TODAY (the
  entire non-keeper remainder of each set), which is an upper bound on
  what a trimmed policy would eventually need.

So: treat this number as "what the archive drive needs under the policy
that actually ships today," not a final answer for every future piece of
the design. It is still the right number to size a drive against right
now, since that's the policy about to run.

HOW LONG THIS TAKES
--------------------
Same per-file cost as a normal bracket-cleaner scan (it reads each RAW's
embedded preview via rawpy and scores it) but run across your WHOLE
library instead of one shoot folder. Across ~500,000 images this is a
multi-hour job even with the thread pool bracket-cleaner itself uses.
Run it once, let it run in the background (overnight is fine -- nothing
it does is destructive, and it can simply be re-run later for an updated
number), and use --out / the GUI's "Save report" to keep the result.
Consider running it against a single year's folder first as a quick gut
check of the per-image average before committing to a run across
everything.

USAGE
-----
    python archive_size_report.py "L:\\__Photos\\_Gallery - Captures"
    python archive_size_report.py "L:\\...\\2024" --out archive_report.txt
    python archive_size_report.py          # no args -> opens the GUI

Requires bracket-cleaner's own dependencies to already be importable
(rawpy, opencv-python-headless, numpy, pillow) -- the same environment
bracket-cleaner itself runs in. If `from bracket_cleaner import core`
fails, run `pip install -e .` from the bracket-cleaner repo root first
(or place this file in that repo's root, next to `src/`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

# --- import bracket_cleaner.core, falling back to a sibling src/ dir ----
try:
    from bracket_cleaner import core
except ImportError:
    _here = Path(__file__).resolve().parent
    _src = _here / "src"
    if _src.is_dir():
        sys.path.insert(0, str(_src))
        from bracket_cleaner import core
    else:
        print(
            "Could not import bracket_cleaner.core.\n"
            "Run this from (or alongside) your bracket-cleaner repo, with its "
            "dependencies installed -- e.g. `pip install -e .` from the repo root.",
            file=sys.stderr,
        )
        raise


ProgressCB = Optional[Callable[[str], None]]


@dataclass
class FolderTally:
    folder: Path
    n_raw: int = 0
    raw_bytes: int = 0
    n_move: int = 0
    move_bytes: int = 0
    n_hdr_like_move: int = 0
    hdr_like_move_bytes: int = 0
    n_excluded: int = 0
    excluded_bytes: int = 0
    error: str = ""


@dataclass
class ReportTotals:
    folders: list = field(default_factory=list)   # list[FolderTally]
    started: float = 0.0
    finished: float = 0.0

    @property
    def n_raw(self):
        return sum(f.n_raw for f in self.folders)

    @property
    def raw_bytes(self):
        return sum(f.raw_bytes for f in self.folders)

    @property
    def n_move(self):
        return sum(f.n_move for f in self.folders)

    @property
    def move_bytes(self):
        return sum(f.move_bytes for f in self.folders)

    @property
    def n_hdr_like_move(self):
        return sum(f.n_hdr_like_move for f in self.folders)

    @property
    def hdr_like_move_bytes(self):
        return sum(f.hdr_like_move_bytes for f in self.folders)

    @property
    def n_excluded(self):
        return sum(f.n_excluded for f in self.folders)

    @property
    def excluded_bytes(self):
        return sum(f.excluded_bytes for f in self.folders)

    @property
    def n_errors(self):
        return sum(1 for f in self.folders if f.error)


def _score_one_no_write(path: Path, focal_length_mm: Optional[float]):
    """Like core.score_frame, but we never care about the thumbnail image
    it also returns -- this never writes anything to disk, unlike
    core.scan_folder's own _score_one, which saves a thumbnail JPEG into
    each folder. That's the whole point of this script: zero footprint on
    your real library."""
    result = core.score_frame(path, focal_length_mm=focal_length_mm)
    return result[0] if isinstance(result, tuple) else result


def tally_folder(
    folder: Path,
    gap_seconds: float = core.DEFAULT_GAP_SECONDS,
    recoverable_clip_pct: float = core.DEFAULT_RECOVERABLE_CLIP_PCT,
) -> FolderTally:
    """Score and group one folder's RAW frames (not its subfolders -- the
    caller walks those separately, same as bracket-cleaner itself) and
    tally what today's default policy would move, without writing
    anything. Mirrors core.scan_folder's grouping/keeper logic exactly;
    see module docstring for what is and isn't counted."""
    t = FolderTally(folder=folder)
    try:
        raws, _merges = core.find_raw_files(folder)
        t.n_raw = len(raws)
        if not raws:
            return t
        t.raw_bytes = sum(p.stat().st_size for p in raws)

        focal_map = core.read_focal_lengths_batch(raws)
        max_workers = min(8, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            scored = list(
                ex.map(lambda p: _score_one_no_write(p, focal_map.get(p.name)), raws)
            )

        groups = core.group_into_sets(scored, gap_seconds, split_on_content_hash=False)
        for g in groups:
            if len(g) < 2:
                continue  # a single frame is never an archive candidate

            brightest = max(fr.mean_brightness for fr in g)
            darkest = min(fr.mean_brightness for fr in g)
            spread_ratio = brightest / darkest if darkest > 0 else float("inf")

            if spread_ratio < core.MIN_BRACKET_SPREAD_RATIO:
                # Left alone by bracket-cleaner today (probable pano/burst)
                t.n_excluded += len(g)
                t.excluded_bytes += sum(fr.size_bytes for fr in g)
                continue

            keeper = core.choose_keeper(g, recoverable_clip_pct)
            movers = [fr for fr in g if fr is not keeper]
            t.n_move += len(movers)
            t.move_bytes += sum(fr.size_bytes for fr in movers)

            needs_merge = brightest > 0 and keeper.mean_brightness < core.HDR_RATIO_THRESH * brightest
            if needs_merge:
                t.n_hdr_like_move += len(movers)
                t.hdr_like_move_bytes += sum(fr.size_bytes for fr in movers)

    except Exception as e:  # never let one bad folder kill an hours-long run
        t.error = f"{type(e).__name__}: {e}"
    return t


def run_report(
    root: Path,
    recurse: bool = True,
    gap_seconds: float = core.DEFAULT_GAP_SECONDS,
    recoverable_clip_pct: float = core.DEFAULT_RECOVERABLE_CLIP_PCT,
    progress_cb: ProgressCB = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> ReportTotals:
    """Walk every shoot folder under root (same discovery bracket-cleaner
    itself uses) and tally the archive estimate. should_stop, if given, is
    polled between folders so a GUI can offer a real cancel on a run that
    may take hours."""
    totals = ReportTotals(started=time.time())
    folders = core.discover_shoot_folders(root, recurse)
    if progress_cb:
        progress_cb(f"Found {len(folders)} folder(s) with RAW files under {root}")

    for i, folder in enumerate(folders, start=1):
        if should_stop and should_stop():
            if progress_cb:
                progress_cb(f"Stopped after {i - 1}/{len(folders)} folder(s).")
            break
        t = tally_folder(folder, gap_seconds, recoverable_clip_pct)
        totals.folders.append(t)
        if t.error and progress_cb:
            progress_cb(f"  ! {folder}: {t.error}")
        if progress_cb and (i % 10 == 0 or i == len(folders)):
            progress_cb(
                f"[{i}/{len(folders)}] running total: "
                f"{totals.n_move} file(s), {core.human_size(totals.move_bytes)} to archive"
            )
    totals.finished = time.time()
    return totals


def format_report(totals: ReportTotals, root: Path) -> str:
    elapsed = totals.finished - totals.started
    lines = [
        f"Archive size estimate -- {root}",
        f"Scanned {len(totals.folders)} shoot folder(s) in {elapsed/60:.1f} min.",
        "",
        f"Total RAW frames seen:        {totals.n_raw:>10,}   ({core.human_size(totals.raw_bytes)})",
        f"Archive candidates (today):   {totals.n_move:>10,}   ({core.human_size(totals.move_bytes)})",
        f"  of which HDR-like sets:     {totals.n_hdr_like_move:>10,}   ({core.human_size(totals.hdr_like_move_bytes)})",
        f"Left alone (pano/burst-like): {totals.n_excluded:>10,}   ({core.human_size(totals.excluded_bytes)})  -- NOT in the total above",
    ]
    if totals.n_errors:
        lines.append(f"\n{totals.n_errors} folder(s) had an error (see log); their bytes are not included above.")
    lines += [
        "",
        "Notes:",
        "- The 'archive candidates' total is what bracket-cleaner's current, shipped",
        "  policy would move -- every non-keeper frame in a real exposure bracket.",
        "- It is an upper bound on the eventual 'keep only the frame(s) adjacent to",
        "  the pick' trimmed policy, and it does NOT include edit-lineage TIFF/PSD",
        "  files or true pano/HDR source groups (those are still left alone today).",
        "",
        "Per-folder breakdown (top 20 by archive bytes):",
    ]
    top = sorted(totals.folders, key=lambda f: f.move_bytes, reverse=True)[:20]
    for f in top:
        if f.n_move:
            lines.append(f"  {core.human_size(f.move_bytes):>10}  ({f.n_move:>4} files)  {f.folder}")
    return "\n".join(lines)


def write_csv(totals: ReportTotals, path: Path) -> None:
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "folder", "n_raw", "raw_bytes", "n_move", "move_bytes",
            "n_hdr_like_move", "hdr_like_move_bytes", "n_excluded",
            "excluded_bytes", "error",
        ])
        for f in totals.folders:
            w.writerow([
                str(f.folder), f.n_raw, f.raw_bytes, f.n_move, f.move_bytes,
                f.n_hdr_like_move, f.hdr_like_move_bytes, f.n_excluded,
                f.excluded_bytes, f.error,
            ])


# ---------------------------------------------------------------- CLI ---

def cli_main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="archive_size_report",
        description="Measure how much today's bracket-cleaner policy would move, "
                     "without writing or moving anything, to size an archive drive.",
    )
    ap.add_argument("folder", type=Path, help="Root folder to scan (e.g. your whole Captures tree)")
    ap.add_argument("--no-recurse", action="store_true", help="Only scan this folder, not subfolders")
    ap.add_argument("--gap", type=float, default=core.DEFAULT_GAP_SECONDS)
    ap.add_argument("--recoverable-clip", type=float, default=core.DEFAULT_RECOVERABLE_CLIP_PCT)
    ap.add_argument("--out", type=Path, help="Write the text report to this file")
    ap.add_argument("--csv", type=Path, help="Also write a per-folder CSV to this path")
    args = ap.parse_args(argv)

    root = args.folder.resolve()
    if not root.is_dir():
        print(f"Not a folder: {root}", file=sys.stderr)
        return 1

    totals = run_report(
        root, recurse=not args.no_recurse,
        gap_seconds=args.gap, recoverable_clip_pct=args.recoverable_clip,
        progress_cb=print,
    )
    report = format_report(totals, root)
    print("\n" + report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"\nSaved report to {args.out}")
    if args.csv:
        write_csv(totals, args.csv)
        print(f"Saved per-folder CSV to {args.csv}")
    return 0


# ---------------------------------------------------------------- GUI ---

def gui_main() -> int:
    from PyQt6.QtCore import Qt, QThread, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QPlainTextEdit, QFileDialog, QCheckBox, QMessageBox,
    )

    CONFIG_PATH = Path.home() / ".bracket_cleaner" / "archive_report_config.json"

    def load_last_folder() -> str:
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("last_folder", "")
        except (OSError, json.JSONDecodeError):
            return ""

    def save_last_folder(folder: str) -> None:
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(json.dumps({"last_folder": folder}), encoding="utf-8")
        except OSError:
            pass

    class Worker(QThread):
        progress = pyqtSignal(str)
        done = pyqtSignal(object)   # ReportTotals
        failed = pyqtSignal(str)

        def __init__(self, root: Path, recurse: bool):
            super().__init__()
            self.root = root
            self.recurse = recurse
            self._stop = False

        def stop(self):
            self._stop = True

        def run(self):
            try:
                totals = run_report(
                    self.root, recurse=self.recurse,
                    progress_cb=self.progress.emit,
                    should_stop=lambda: self._stop,
                )
                self.done.emit(totals)
            except Exception:
                self.failed.emit(traceback.format_exc())

    class MainWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Bracket Cleaner -- Archive Size Report")
            self.resize(820, 560)
            self.worker: Optional[Worker] = None
            self.totals: Optional[ReportTotals] = None
            self.root: Optional[Path] = None

            layout = QVBoxLayout(self)

            row = QHBoxLayout()
            row.addWidget(QLabel("Folder to scan:"))
            self.folder_edit = QLineEdit(load_last_folder())
            row.addWidget(self.folder_edit)
            browse_btn = QPushButton("Browse...")
            browse_btn.clicked.connect(self.browse)
            row.addWidget(browse_btn)
            layout.addLayout(row)

            self.recurse_cb = QCheckBox("Include every subfolder (recommended for a whole library)")
            self.recurse_cb.setChecked(True)
            layout.addWidget(self.recurse_cb)

            btn_row = QHBoxLayout()
            self.scan_btn = QPushButton("Start Scan")
            self.scan_btn.clicked.connect(self.start_scan)
            btn_row.addWidget(self.scan_btn)
            self.stop_btn = QPushButton("Stop")
            self.stop_btn.setEnabled(False)
            self.stop_btn.clicked.connect(self.stop_scan)
            btn_row.addWidget(self.stop_btn)
            self.save_btn = QPushButton("Save Report...")
            self.save_btn.setEnabled(False)
            self.save_btn.clicked.connect(self.save_report)
            btn_row.addWidget(self.save_btn)
            layout.addLayout(btn_row)

            layout.addWidget(QLabel(
                "This only reads your photos and reports sizes -- nothing is ever "
                "moved, written, or deleted."
            ))

            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setStyleSheet("font-family: Consolas, monospace;")
            layout.addWidget(self.log)

        def browse(self):
            d = QFileDialog.getExistingDirectory(self, "Choose folder to scan", self.folder_edit.text() or str(Path.home()))
            if d:
                self.folder_edit.setText(d)

        def start_scan(self):
            text = self.folder_edit.text().strip()
            if not text:
                QMessageBox.warning(self, "No folder", "Choose a folder to scan first.")
                return
            root = Path(text)
            if not root.is_dir():
                QMessageBox.warning(self, "Not a folder", f"{root} is not a folder.")
                return
            save_last_folder(text)
            self.root = root
            self.log.clear()
            self.log.appendPlainText(
                f"Scanning {root} (this can take a long time across a large library -- "
                "safe to leave running; nothing is written or moved).\n"
            )
            self.scan_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.save_btn.setEnabled(False)
            self.worker = Worker(root, self.recurse_cb.isChecked())
            self.worker.progress.connect(self.log.appendPlainText)
            self.worker.done.connect(self.on_done)
            self.worker.failed.connect(self.on_failed)
            self.worker.start()

        def stop_scan(self):
            if self.worker:
                self.worker.stop()
                self.stop_btn.setEnabled(False)

        def on_done(self, totals: ReportTotals):
            self.totals = totals
            self.scan_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.save_btn.setEnabled(True)
            self.log.appendPlainText("\n" + format_report(totals, self.root))

        def on_failed(self, tb: str):
            self.scan_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.log.appendPlainText(f"\nScan failed:\n{tb}")

        def save_report(self):
            if not self.totals:
                return
            path, _ = QFileDialog.getSaveFileName(self, "Save report", "archive_report.txt", "Text files (*.txt)")
            if not path:
                return
            Path(path).write_text(format_report(self.totals, self.root), encoding="utf-8")
            csv_path = Path(path).with_suffix(".csv")
            write_csv(self.totals, csv_path)
            QMessageBox.information(self, "Saved", f"Saved:\n{path}\n{csv_path}")

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(cli_main())
    else:
        sys.exit(gui_main())
