"""
gui.py -- desktop app for Bracket Cleaner (PyQt6).

Thin wrapper around core.py: lets you pick a folder (optionally recursing
into subfolders), scan it to build a reviewable HTML report, open that
report, and then apply the moves -- all with the work done on a
background thread so the window stays responsive.
"""

from __future__ import annotations

import importlib.resources
import subprocess
import sys
import traceback
import webbrowser
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QStyledItemDelegate, QTextEdit, QVBoxLayout, QWidget,
)

from . import __version__, config, core, history, server as review_server


def _app_icon() -> QIcon:
    # importlib.resources (not a plain relative path) so this finds the
    # bundled icon both running from source and inside the PyInstaller
    # exe, where "assets/" is unpacked under a temp _MEIPASS folder -- see
    # build.yml's --add-data for how it gets bundled there.
    icon_path = importlib.resources.files("bracket_cleaner") / "assets" / "icon.ico"
    with importlib.resources.as_file(icon_path) as p:
        return QIcon(str(p))


class ScanWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(list, object, int)   # list[core.ScanResult], index_path or None, skipped_count
    failed = pyqtSignal(str)

    def __init__(self, folder: Path, recurse: bool, gap: float, recoverable_clip: float,
                 holding_folder: str = core.DEFAULT_HOLDING_FOLDER,
                 tiebreak_close_groups: bool = False,
                 min_step: float = core.DEFAULT_MIN_STEP, archive_pairs=(),
                 apply_after: bool = False,
                 skip_slower_than: float = core.DEFAULT_SKIP_SLOWER_THAN,
                 long_exposures: str = "skip"):
        super().__init__()
        self.skip_slower_than = skip_slower_than
        self.long_exposures = long_exposures
        self.apply_after = apply_after
        self.apply_results = []
        self.failures = []    # (folder, message)
        self.log_path = None
        self.archive_pairs = archive_pairs
        self.folder = folder
        self.recurse = recurse
        self.gap = gap
        self.recoverable_clip = recoverable_clip
        self.holding_folder = holding_folder
        self.tiebreak_close_groups = tiebreak_close_groups
        self.min_step = min_step

    def run(self):
        try:
            shoot_folders = core.discover_shoot_folders(
                self.folder, self.recurse, self.holding_folder, self.archive_pairs)
            if not shoot_folders:
                self.progress.emit("No RAW capture files found.")
                self.finished.emit([], None, 0)
                return
            results = []
            skipped_count = 0
            for number, f in enumerate(shoot_folders, 1):
                if len(shoot_folders) > 1:
                    self.progress.emit(f"Folder {number} of {len(shoot_folders)}")
                try:
                    r = core.scan_folder(
                        f, self.gap, self.recoverable_clip, progress_cb=self.progress.emit,
                        tiebreak_close_groups=self.tiebreak_close_groups,
                        min_step=self.min_step,
                        hold_doubtful=self.apply_after,
                        skip_slower_than=self.skip_slower_than,
                        long_exposures=self.long_exposures,
                    )
                except Exception as e:
                    self.failures.append((f, f"{type(e).__name__}: {e}"))
                    self.progress.emit(f"FAILED, continuing: {f}: {type(e).__name__}: {e}")
                    continue
                if r.skipped:
                    skipped_count += 1
                elif r.n_raw:
                    results.append(r)
            index_path = core.write_index(self.folder, results) if results else None
            # Move only after every folder has scanned cleanly.
            if self.apply_after and results:
                for r in results:
                    try:
                        applied = core.apply_folder(
                            r.folder, self.holding_folder, progress_cb=self.progress.emit,
                            archive_pairs=self.archive_pairs, parts=("brackets",))
                    except Exception as e:
                        self.failures.append((r.folder, f"{type(e).__name__}: {e}"))
                        continue
                    if applied is not None:
                        self.apply_results.append(applied)
                self.log_path = core.write_apply_log_csv(self.folder, self.apply_results)
            self.finished.emit(results, index_path, skipped_count)
        except Exception:
            self.failed.emit(traceback.format_exc())


class CleanupWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(int, int)   # folders cleaned, items removed
    failed = pyqtSignal(str)

    def __init__(self, folder: Path, recurse: bool, holding_folder: str = core.DEFAULT_HOLDING_FOLDER, archive_pairs=()):
        super().__init__()
        self.archive_pairs = archive_pairs
        self.folder = folder
        self.recurse = recurse
        self.holding_folder = holding_folder

    def run(self):
        try:
            cleanup_folders = core.discover_cleanup_folders(
                self.folder, self.recurse, self.holding_folder, self.archive_pairs)
            index_path = self.folder / core.INDEX_HTML_NAME
            has_index = self.recurse and index_path.exists()
            if not cleanup_folders and not has_index:
                self.progress.emit("Nothing to clean up -- no report, decisions file, or thumbs folder found.")
                self.finished.emit(0, 0)
                return

            total_removed = 0
            for f in cleanup_folders:
                for p in core.cleanup_folder(f):
                    total_removed += 1
                    self.progress.emit(f"Removed: {p}")
            if has_index:
                index_path.unlink()
                total_removed += 1
                self.progress.emit(f"Removed: {index_path}")
            self.finished.emit(len(cleanup_folders), total_removed)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ApplyWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(list, object)   # list[core.ApplyResult], log_path or None
    failed = pyqtSignal(str)

    def __init__(self, folder: Path, recurse: bool, holding_folder: str, archive_pairs=(),
                 parts=core.APPLY_PARTS):
        super().__init__()
        self.parts = parts
        self.archive_pairs = archive_pairs
        self.folder = folder
        self.recurse = recurse
        self.holding_folder = holding_folder

    def run(self):
        try:
            decision_folders = core.discover_decision_folders(
                self.folder, self.recurse, self.holding_folder, self.archive_pairs)
            if not decision_folders:
                self.progress.emit("Nothing to apply -- scan first.")
                self.finished.emit([], None)
                return
            results = []
            for f in decision_folders:
                try:
                    r = core.apply_folder(f, self.holding_folder, progress_cb=self.progress.emit,
                                          archive_pairs=self.archive_pairs, parts=self.parts)
                except Exception as e:
                    self.progress.emit(f"FAILED, continuing: {f}: {type(e).__name__}: {e}")
                    continue
                if r is not None:
                    results.append(r)
            log_path = core.write_apply_log_csv(self.folder, results)
            try:
                core.refresh_reports(self.folder, decision_folders)
            except OSError as e:
                self.progress.emit(f"Could not update the reports: {e}")
            self.finished.emit(results, log_path)
        except Exception:
            self.failed.emit(traceback.format_exc())


PART_LABELS = {"brackets": "Brackets", "your_call": "Your call", "panos": "Panos and bursts"}


class HistoryDelegate(QStyledItemDelegate):
    """Shows each folder's last scanned and applied dates in the drop-down,
    without putting them into the folder box."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        note = index.data(Qt.ItemDataRole.UserRole)
        if note:
            option.text = f"{option.text}    ({note})"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Bracket Cleaner v{__version__}")
        self.setWindowIcon(_app_icon())
        self.resize(680, 680)

        title_row = QHBoxLayout()
        title_label = QLabel("Bracket Cleaner")
        title_label.setStyleSheet("font-weight: bold; font-size: 14pt;")
        version_label = QPushButton(f"v{__version__}")
        version_label.setFlat(True)
        version_label.setCursor(Qt.CursorShape.PointingHandCursor)
        version_label.clicked.connect(self.show_about)
        title_row.addWidget(title_label)
        title_row.addStretch()
        title_row.addWidget(version_label)

        blurb = QLabel(
            "Finds exposure-bracket sets (AEB bursts) in a folder of RAW photos, "
            "picks the best-exposed frame from each, and writes a contact-sheet "
            "report for you to review. Nothing moves until you click Apply Moves, "
            "and the rest go to a holding folder -- never deleted outright."
        )
        blurb.setWordWrap(True)

        last = config.load_config()

        self.history = list(last.get("history", []))
        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.source_combo.setCompleter(None)
        self.source_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source_combo.setItemDelegate(HistoryDelegate(self.source_combo))
        self.source_edit = self.source_combo.lineEdit()
        self.source_edit.setPlaceholderText("Folder to scan...")
        self._fill_history(last.get("source", ""))
        source_browse = QPushButton("Browse...")
        source_browse.clicked.connect(self.browse_source)
        source_row = QHBoxLayout()
        forget_btn = QPushButton("Remove from list")
        forget_btn.setToolTip("Drops this folder from the drop-down. Nothing on disk is touched.")
        forget_btn.clicked.connect(self.forget_folder)
        source_row.addWidget(self.source_combo, 1)
        source_row.addWidget(source_browse)
        source_row.addWidget(forget_btn)

        self.recurse_cb = QCheckBox("Include subfolders (each treated as its own shoot)")
        self.recurse_cb.setChecked(bool(last.get("recurse", False)))

        self.tiebreak_cb = QCheckBox(
            "Pick a keeper for close-exposure groups too (risks culling real panorama frames)"
        )
        self.tiebreak_cb.setChecked(bool(last.get("tiebreak_close_groups", False)))
        self.tiebreak_cb.setToolTip(
            "Off (default): a time-clustered group that isn't a bracket is left alone -- "
            "it's often a panorama sweep or same-exposure burst, not a real bracket.\n"
            "On: picks a 'best' frame from those groups too and moves the rest, same as a real "
            "bracket. Useful when you can see by eye that one frame is clearly the keeper, but if "
            "the group actually is a panorama this will wrongly move its other frames to holding -- "
            "always check the report's flagged 'close-exposure' sets before applying."
        )

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Bracket gap (sec):"))
        self.gap_spin = QDoubleSpinBox()
        self.gap_spin.setRange(1.0, 60.0)
        self.gap_spin.setValue(float(last.get("gap", core.DEFAULT_GAP_SECONDS)))
        settings_row.addWidget(self.gap_spin)
        settings_row.addSpacing(20)
        settings_row.addWidget(QLabel("Clip limit (%):"))
        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(0.0, 100.0)
        self.clip_spin.setValue(float(last.get("clip_limit", core.DEFAULT_RECOVERABLE_CLIP_PCT)))
        settings_row.addWidget(self.clip_spin)
        settings_row.addSpacing(20)
        settings_row.addWidget(QLabel("Min. step (stops):"))
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.3, 3.0)
        self.step_spin.setSingleStep(0.25)
        self.step_spin.setValue(float(last.get("min_step", core.DEFAULT_MIN_STEP)))
        self.step_spin.setToolTip("A bracket needs three exposures at least about this far apart.")
        settings_row.addWidget(self.step_spin)
        settings_row.addSpacing(20)
        settings_row.addWidget(QLabel("Holding folder:"))
        self.holding_edit = QLineEdit(last.get("holding_folder", core.DEFAULT_HOLDING_FOLDER))
        settings_row.addWidget(self.holding_edit)
        settings_row.addStretch()

        archive_label = QLabel("Archive folders (one per line: photo folder = archive folder):")
        self.archive_edit = QPlainTextEdit("\n".join(last.get("archive_pairs", [])))
        self.archive_edit.setPlaceholderText("E:\\Photos = E:\\PhotosRetired")
        self.archive_edit.setFixedHeight(80)
        self.archive_edit.setToolTip(
            "Culls from under a listed photo folder move to the same relative path under its archive "
            "folder. Anything not listed goes to the holding folder inside each shoot."
        )
        add_archive_btn = QPushButton("Add photo folder...")
        add_archive_btn.clicked.connect(self.add_archive_pair)
        archive_header = QHBoxLayout()
        archive_header.addWidget(archive_label)
        archive_header.addStretch()
        archive_header.addWidget(add_archive_btn)

        self.scan_btn = QPushButton("Scan (build report)")
        self.scan_btn.clicked.connect(lambda: self.start_scan(apply_after=False))
        self.scan_apply_btn = QPushButton("Scan and Apply")
        self.scan_apply_btn.setToolTip(
            "Writes the report, then moves the picks without waiting for review. Panorama/burst "
            "groups and doubtful sets are left in place."
        )
        self.scan_apply_btn.clicked.connect(lambda: self.start_scan(apply_after=True))
        self.open_report_btn = QPushButton("Open Report")
        self.open_report_btn.setEnabled(False)
        self.open_report_btn.clicked.connect(self.open_report)
        self.apply_btn = QPushButton("Apply Moves")
        self.apply_btn.clicked.connect(self.start_apply)
        self.part_boxes = {}
        parts_row = QHBoxLayout()
        parts_row.addStretch()
        parts_row.addWidget(QLabel("Apply Moves to:"))
        for part in core.APPLY_PARTS:
            box = QCheckBox(PART_LABELS[part])
            self.part_boxes[part] = box
            parts_row.addWidget(box)
        parts_row.addWidget(self.apply_btn)

        # Only shown after an apply run that moved files or hit errors --
        # lets you jump straight to the CSV log. Opened with Notepad
        # specifically rather than the file's own default handler, since
        # Windows usually associates .csv with Excel, not a text editor.
        self.open_log_btn = QPushButton("Open Log")
        self.open_log_btn.setVisible(False)
        self.open_log_btn.clicked.connect(self.open_log_in_editor)
        self._last_log_path: Path | None = None

        self.cleanup_btn = QPushButton("Clean Up Review Files...")
        self.cleanup_btn.setToolTip(
            "Removes this tool's own generated files (report, decisions file, thumbs folder) "
            "from the folder(s) once you're completely done -- so Lightroom Classic doesn't "
            "pick up the thumbnail JPEGs as real images. Never touches RAW files, sidecars, "
            "or the holding folder."
        )
        self.cleanup_btn.clicked.connect(self.start_cleanup)

        run_row = QHBoxLayout()
        run_row.addWidget(self.scan_btn)
        run_row.addWidget(self.scan_apply_btn)
        run_row.addWidget(self.open_report_btn)
        run_row.addWidget(self.open_log_btn)
        run_row.addWidget(self.cleanup_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate while running
        self.progress_bar.setVisible(False)

        saved_limit = float(last.get("skip_slower_than", core.DEFAULT_SKIP_SLOWER_THAN))
        self.long_combo = QComboBox()
        for label, mode in (("Skip", "skip"), ("Include", "include"), ("Only", "only")):
            self.long_combo.addItem(label, mode)
        # 1.10.0 turned the check off with a limit of 0; that is "Include" now.
        saved_mode = last.get("long_exposures", "skip" if saved_limit > 0 else "include")
        self.long_combo.setCurrentIndex(max(0, self.long_combo.findData(saved_mode)))
        self.long_combo.setToolTip(
            "Series with long shutter speeds (usually moving water). Skip leaves them alone and "
            "unlisted. Only reviews just those. Apply one pass before running the other: a new "
            "scan replaces the folder's earlier report."
        )
        self.slow_spin = QDoubleSpinBox()
        self.slow_spin.setRange(0.01, 60.0)
        self.slow_spin.setSingleStep(0.05)
        self.slow_spin.setDecimals(2)
        self.slow_spin.setSuffix(" s")
        self.slow_spin.setValue(saved_limit if saved_limit > 0 else core.DEFAULT_SKIP_SLOWER_THAN)
        self.slow_spin.setToolTip("A series is a long exposure if any frame in it has a shutter speed slower than this.")
        slow_row = QHBoxLayout()
        slow_row.addWidget(QLabel("Long exposures:"))
        slow_row.addWidget(self.long_combo)
        slow_row.addWidget(QLabel("any shutter speed slower than:"))
        slow_row.addWidget(self.slow_spin)
        slow_row.addStretch()

        self.log = QTextEdit()
        self.log.setReadOnly(True)

        layout = QVBoxLayout()
        layout.addLayout(title_row)
        layout.addWidget(blurb)
        layout.addWidget(QLabel("Folder to scan:"))
        layout.addLayout(source_row)
        layout.addWidget(self.recurse_cb)
        layout.addWidget(self.tiebreak_cb)
        layout.addLayout(settings_row)
        layout.addLayout(slow_row)
        layout.addLayout(archive_header)
        layout.addWidget(self.archive_edit)
        layout.addLayout(run_row)
        layout.addLayout(parts_row)
        layout.addWidget(self.progress_bar)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.thread: QThread | None = None
        self.worker = None
        self._index_path: Path | None = None
        self._single_report_path: Path | None = None
        self._scan_root: Path | None = None
        self._server = None
        self._server_port: int | None = None
        self._server_root: Path | None = None
        self.source_edit.textChanged.connect(self._find_report)
        self._find_report()

    def _fill_history(self, current: str):
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for i, entry in enumerate(self.history):
            self.source_combo.addItem(entry["path"])
            self.source_combo.setItemData(i, history.describe(entry), Qt.ItemDataRole.UserRole)
        self.source_combo.setCurrentIndex(-1)
        self.source_combo.blockSignals(False)
        self.source_edit.setText(current)

    def _remember(self, folder: Path, action: str):
        self.history = history.record(self.history, str(folder), action)
        config.save_config(history=self.history)
        self._fill_history(self.source_edit.text())

    def forget_folder(self):
        current = self.source_edit.text().strip()
        self.history = history.remove(self.history, current)
        config.save_config(history=self.history)
        self._fill_history("")

    def _find_report(self):
        """Lets Open Report work for a folder scanned in an earlier session."""
        text = self.source_edit.text().strip()
        folder = Path(text) if text else None
        self._index_path = self._single_report_path = None
        if folder and folder.is_dir():
            root = folder.resolve()
            self._scan_root = root
            index, report = root / core.INDEX_HTML_NAME, root / core.REPORT_HTML_NAME
            if index.exists() and (self.recurse_cb.isChecked() or not report.exists()):
                self._index_path = index
            elif report.exists():
                self._single_report_path = report
        self.open_report_btn.setEnabled(bool(self._index_path or self._single_report_path))

    def show_about(self):
        QMessageBox.information(
            self, "About Bracket Cleaner",
            f"Bracket Cleaner v{__version__}\n\n"
            "Detects exposure-bracket sets, picks the best-exposed frame from "
            "each, and writes a contact-sheet report to review before anything "
            "is moved. Non-keepers go to a holding folder; nothing is deleted."
        )

    def browse_source(self):
        # Default to one level up from whatever's currently in the field
        # (handy when working through a group of sibling folders one at a
        # time), falling back to the last folder actually scanned, instead
        # of always starting at the program's own home folder.
        start_dir = ""
        current = self.source_edit.text().strip()
        if current:
            p = Path(current)
            if p.is_dir():
                start_dir = str(p.parent) if p.parent.is_dir() else str(p)
        if not start_dir:
            saved = config.load_config().get("source", "")
            if saved:
                sp = Path(saved)
                if sp.is_dir():
                    start_dir = str(sp.parent) if sp.parent.is_dir() else str(sp)
        folder = QFileDialog.getExistingDirectory(self, "Choose folder to scan", start_dir)
        if folder:
            self.source_edit.setText(folder)

    def add_archive_pair(self):
        chosen = QFileDialog.getExistingDirectory(self, "Choose a photo folder (one per drive)")
        if not chosen:
            return
        photo = Path(chosen)
        try:
            line = f"{photo} = {core.default_archive_root(photo)}"
        except ValueError:
            line = f"{photo} = "
        self.archive_edit.appendPlainText(line)

    def _archive_pairs(self):
        """The parsed archive list, saved as typed; None (after a warning)
        if a line is wrong, so nothing runs with a half-understood list."""
        lines = [t for t in self.archive_edit.toPlainText().splitlines() if t.strip()]
        try:
            pairs = core.parse_archive_pairs(lines)
        except ValueError as e:
            QMessageBox.warning(self, "Bracket Cleaner", str(e))
            return None
        config.save_config(archive_pairs=lines)
        return pairs

    def _current_settings(self):
        folder = Path(self.source_edit.text().strip())
        recurse = self.recurse_cb.isChecked()
        gap = self.gap_spin.value()
        clip = self.clip_spin.value()
        holding = self.holding_edit.text().strip() or core.DEFAULT_HOLDING_FOLDER
        tiebreak = self.tiebreak_cb.isChecked()
        return folder, recurse, gap, clip, holding, tiebreak

    def _save_settings(self, folder, recurse, gap, clip, holding, tiebreak):
        config.save_config(
            source=str(folder), recurse=recurse, gap=gap,
            skip_slower_than=self.slow_spin.value(),
            long_exposures=self.long_combo.currentData(),
            clip_limit=clip, holding_folder=holding,
            tiebreak_close_groups=tiebreak,
            min_step=self.step_spin.value(),
        )

    def _start_busy(self):
        self.log.clear()
        self.scan_btn.setEnabled(False)
        self.scan_apply_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)
        self.open_report_btn.setEnabled(False)
        self.cleanup_btn.setEnabled(False)
        self.progress_bar.setVisible(True)

    def _end_busy(self):
        self.scan_btn.setEnabled(True)
        self.scan_apply_btn.setEnabled(True)
        self.cleanup_btn.setEnabled(True)
        self.apply_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def start_scan(self, apply_after: bool = False):
        folder, recurse, gap, clip, holding, tiebreak = self._current_settings()
        if not self.source_edit.text().strip() or not folder.is_dir():
            QMessageBox.warning(self, "Bracket Cleaner", "Choose a valid folder first.")
            return
        pairs = self._archive_pairs()
        if pairs is None:
            return
        self._save_settings(folder, recurse, gap, clip, holding, tiebreak)
        # Resolve here the same way core.py resolves it internally (discover_shoot_folders
        # / scan_folder both call root.resolve()). If `folder` is a junction/symlink, every
        # html_path/index_path the scan produces is rooted at the resolved real target, not
        # the junction path -- storing the raw, unresolved folder here made open_report()'s
        # path.relative_to(self._scan_root) raise an uncaught ValueError (junction not an
        # ancestor of the resolved path), which crashed the app with no visible traceback.
        self._scan_root = folder.resolve()
        self._scan_folder_text = str(folder)
        self._start_busy()

        self.thread = QThread()
        self.worker = ScanWorker(folder, recurse, gap, clip, holding, tiebreak, self.step_spin.value(),
                                 archive_pairs=pairs,
                                 apply_after=apply_after,
                                 skip_slower_than=self.slow_spin.value(),
                                 long_exposures=self.long_combo.currentData())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_scan_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def on_scan_finished(self, results: list, index_path, skipped_count: int = 0):
        self._end_busy()
        scanned = getattr(self, "_scan_folder_text", "")
        if results and scanned:
            self._remember(Path(scanned), "scanned")
            if getattr(getattr(self, "worker", None), "apply_after", False):
                self._remember(Path(scanned), "applied")
        self._index_path = index_path
        self._single_report_path = results[0].html_path if len(results) == 1 else None
        self.open_report_btn.setEnabled(bool(results))

        failures = getattr(getattr(self, "worker", None), "failures", [])
        if failures:
            self.log.append(f"\n{len(failures)} folder(s) FAILED:")
            for f, msg in failures:
                self.log.append(f"  {f}: {msg}")
        if not results:
            if failures:
                return
            if skipped_count:
                self.log.append(f"{skipped_count} folder(s) skipped (marked \"don't process this folder\").")
            else:
                self.log.append("No RAW capture files found.")
            return

        n_sets = sum(len(r.bracket_sets) for r in results)
        n_singles = sum(len(r.singles) for r in results)
        n_hard = sum(r.n_hard for r in results)
        n_excluded = sum(len(r.excluded_bursts) for r in results)
        n_close = sum(r.n_close_exposure for r in results)
        self.log.append("")
        self.log.append(f"Scanned {len(results)} folder(s) with RAW files.")
        if skipped_count:
            self.log.append(f"{skipped_count} folder(s) skipped (marked \"don't process this folder\").")
        self.log.append(f"{n_sets} bracket set(s), {n_singles} single file(s) left alone.")
        if n_hard:
            self.log.append(f"{n_hard} set(s) flagged for manual HDR merge -- see the report.")
        if n_excluded:
            n_pano = sum(r.n_panorama_likely for r in results)
            n_burst = sum(r.n_burst_likely for r in results)
            self.log.append(
                f"{n_excluded} time-clustered group(s) left alone "
                f"({n_pano} likely panorama, {n_burst} likely burst, unverified) -- see the report."
            )
        if n_close:
            self.log.append(
                f"{n_close} close-exposure set(s) tie-broken -- verify these in the report before applying."
            )
        worker = getattr(self, "worker", None)
        if not getattr(worker, "apply_after", False):
            self.log.append("\nReview the report, then click Apply Moves when you're happy with the picks.")
            return
        applied = worker.apply_results
        errors = [e for r in applied for e in r.errors]
        self.log.append(f"\nMoved {sum(r.moved for r in applied)} file(s).")
        n_held = sum(1 for r in results for s in r.bracket_sets if s.held)
        if n_held:
            self.log.append(f"{n_held} doubtful set(s) left in place -- see Your call in the report.")
        for p, msg in errors:
            self.log.append(f"  error: {p}: {msg}")
        if worker.log_path:
            self._last_log_path = worker.log_path
            self.open_log_btn.setVisible(True)

    def open_report(self):
        path = self._index_path or self._single_report_path
        if not (path and path.exists()):
            return
        root = self._scan_root
        if root is not None and root.is_dir():
            try:    # picks up moves made earlier, or dragged back
                core.refresh_reports(root, core.discover_decision_folders(
                    root, path.name == core.INDEX_HTML_NAME, self.holding_edit.text().strip(),
                    self._archive_pairs() or ()))
            except (OSError, ValueError) as e:
                self.log.append(f"Could not update the report: {e}")
        if root is None or not root.is_dir():
            # Shouldn't normally happen (root is set right before any
            # scan that could produce a report) -- fall back to a plain
            # file:// open rather than guessing at a server root.
            webbrowser.open(path.as_uri())
            return

        if self._server is not None and self._server_root != root:
            self._server.shutdown()
            self._server = None

        if self._server is None:
            try:
                self._server, self._server_port = review_server.start_server(root)
                self._server_root = root
            except OSError as e:
                self.log.append(f"Couldn't start the local review server ({e}) -- "
                                 "opening the report as a plain file instead.")
                webbrowser.open(path.as_uri())
                return

        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            # Belt-and-suspenders: path should always be under root once both
            # are resolved consistently, but if some other edge case (a
            # network-mapped drive letter, a case mismatch, etc.) ever slips
            # through, fall back to a plain file:// open instead of letting
            # an unhandled exception from a button-click slot take the whole
            # app down with no visible error.
            webbrowser.open(path.as_uri())
            return
        webbrowser.open(f"http://127.0.0.1:{self._server_port}/{rel}")

    def closeEvent(self, event):
        if self._server is not None:
            self._server.shutdown()
            self._server = None
        super().closeEvent(event)

    def start_apply(self):
        folder, recurse, gap, clip, holding, tiebreak = self._current_settings()
        if not self.source_edit.text().strip() or not folder.is_dir():
            QMessageBox.warning(self, "Bracket Cleaner", "Choose a valid folder first.")
            return

        pairs = self._archive_pairs()
        if pairs is None:
            return
        where = f"the holding folder (\"{holding}\") inside each shoot"
        if pairs:
            listed = "\n".join(f"{p} -> {a}" for p, a in pairs)
            where = f"these archive folders:\n\n{listed}\n\n(anything not listed goes to {where})\n\n"

        parts = tuple(p for p, box in self.part_boxes.items() if box.isChecked())
        if not parts:
            QMessageBox.information(self, "Apply Moves", "Tick which tabs to apply first.")
            return
        counts = core.count_marked(core.discover_decision_folders(folder, recurse, holding, pairs))
        if not any(counts[p] for p in parts):
            QMessageBox.information(self, "Apply Moves", "Nothing is marked to move in the ticked tabs. "
                                    "Scan first, or save your picks in the report.")
            return
        listed_counts = "\n".join(f"{PART_LABELS[p]}: {counts[p]} file(s)" for p in parts)
        reply = QMessageBox.question(
            self, "Apply Moves", f"Move these files into {where.rstrip()}?\n\n{listed_counts}")
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._apply_folder_text = str(folder)

        self._save_settings(folder, recurse, gap, clip, holding, tiebreak)
        self._start_busy()

        self.thread = QThread()
        self.worker = ApplyWorker(folder, recurse, holding, archive_pairs=pairs, parts=parts)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_apply_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def on_apply_finished(self, results: list, log_path):
        self._end_busy()

        total_moved = sum(r.moved for r in results)
        total_errors = sum(len(r.errors) for r in results)
        total_skipped = sum(1 for r in results if r.skipped)
        for box in self.part_boxes.values():
            box.setChecked(False)
        if results and getattr(self, "_apply_folder_text", ""):
            self._remember(Path(self._apply_folder_text), "applied")

        if log_path:
            self._last_log_path = log_path
            self.open_log_btn.setVisible(True)
        else:
            self.open_log_btn.setVisible(False)

        self.log.append("")
        if not results:
            self.log.append("Nothing to apply -- scan first.")
            return
        self.log.append(f"Applied {len(results)} folder(s).")
        self.log.append(f"Moved {total_moved} file(s) total.")
        if total_skipped:
            self.log.append(f"{total_skipped} folder(s) skipped (marked \"don't process\").")
        if total_errors:
            self.log.append(f"\n{total_errors} error(s):")
            for r in results:
                for p, msg in r.errors:
                    self.log.append(f"  {p}: {msg}")

        QMessageBox.information(
            self, "Done",
            f"Moved {total_moved} file(s) across {len(results)} folder(s)."
            + (f"\n\n{total_skipped} folder(s) skipped (marked \"don't process\")." if total_skipped else "")
            + (f"\n\n{total_errors} error(s) -- see the log." if total_errors else "")
            + (f"\n\nLog: {log_path}" if log_path else "")
        )

    def start_cleanup(self):
        folder, recurse, gap, clip, holding, tiebreak = self._current_settings()
        if not self.source_edit.text().strip() or not folder.is_dir():
            QMessageBox.warning(self, "Bracket Cleaner", "Choose a valid folder first.")
            return

        pairs = self._archive_pairs()
        if pairs is None:
            return
        cleanup_folders = core.discover_cleanup_folders(folder, recurse, holding, pairs)
        index_path = folder / core.INDEX_HTML_NAME
        has_index = recurse and index_path.exists()
        if not cleanup_folders and not has_index:
            QMessageBox.information(
                self, "Clean Up Review Files",
                "Nothing to clean up -- no report, decisions file, or thumbs folder found.",
            )
            return

        reply = QMessageBox.question(
            self, "Clean Up Review Files",
            f"This removes the report, decisions file, and thumbs folder from "
            f"{len(cleanup_folders)} folder(s)"
            + (", plus the top-level index page," if has_index else "")
            + " under:\n\n" + str(folder) +
            "\n\nYour RAW files, sidecars, and holding folder(s) are never touched. Continue?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._save_settings(folder, recurse, gap, clip, holding, tiebreak)
        self._start_busy()

        self.thread = QThread()
        self.worker = CleanupWorker(folder, recurse, holding, archive_pairs=pairs)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_cleanup_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def on_cleanup_finished(self, n_folders: int, n_removed: int):
        self._end_busy()
        self.log.append("")
        if not n_removed:
            self.log.append("Nothing to clean up.")
            return
        self.log.append(f"Cleaned up {n_folders} folder(s), {n_removed} item(s) removed.")
        QMessageBox.information(
            self, "Done", f"Cleaned up {n_folders} folder(s), {n_removed} item(s) removed."
        )

    def on_progress(self, message: str):
        self.log.append(message)

    def open_log_in_editor(self):
        if not self._last_log_path:
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(["notepad.exe", str(self._last_log_path)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "TextEdit", str(self._last_log_path)])
            else:
                subprocess.Popen(["xdg-open", str(self._last_log_path)])
        except OSError as e:
            QMessageBox.warning(self, "Bracket Cleaner", f"Couldn't open the log file:\n{e}")

    def on_failed(self, trace: str):
        self._end_busy()
        self.log.append("\nSomething went wrong:\n" + trace)
        QMessageBox.critical(self, "Bracket Cleaner", "Something went wrong -- see the log for details.")


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(_app_icon())
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
