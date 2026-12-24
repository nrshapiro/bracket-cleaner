"""
test_gui.py -- regression tests for gui.py's MainWindow, run headless
(QT_QPA_PLATFORM=offscreen).

Covers the junction/symlink bug: scanning a folder that is itself a
symlink (stand-in here for a Windows directory junction -- pathlib's
.resolve() follows both the same way) must not crash open_report().
core.py resolves the scan root internally (discover_shoot_folders /
scan_folder both call root.resolve()), so every html_path/index_path
it hands back is rooted at the *resolved* target. gui.py must track
_scan_root the same way, or path.relative_to(self._scan_root) raises
an uncaught ValueError from inside a button-click slot -- which took
the whole app down with no visible traceback.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

PyQt6 = pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from bracket_cleaner import gui


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    # Keep the real config file out of this: MainWindow.__init__ loads
    # the last-used folder/settings on startup.
    monkeypatch.setattr(gui.config, "load_config", lambda: {})
    monkeypatch.setattr(gui.config, "save_config", lambda **kwargs: None)
    # Don't actually launch a browser from a headless test run.
    monkeypatch.setattr(gui.webbrowser, "open", lambda url: True)
    w = gui.MainWindow()
    yield w
    # If a scan thread is still running (shouldn't be, for these tests'
    # empty folders, but be defensive), let it finish before closing --
    # destroying a live QThread is itself a crash, not something we
    # want masking the thing under test.
    thread = getattr(w, "thread", None)
    if thread is not None and thread.isRunning():
        thread.quit()
        for _ in range(100):
            if thread.wait(50):
                break
            qapp.processEvents()
    if w._server is not None:
        w._server.shutdown()
    w.close()


def test_start_scan_resolves_a_junction_like_root(window, qapp, tmp_path):
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    junction = tmp_path / "junction_point"
    junction.symlink_to(real_dir, target_is_directory=True)

    window.source_edit.setText(str(junction))
    window.start_scan()

    # _scan_root is set synchronously, before the background scan
    # thread is even started -- it must match what core.py resolves
    # internally, or path.relative_to(self._scan_root) in
    # open_report() will raise.
    assert window._scan_root == real_dir.resolve()

    # Let the (near-instant, empty-folder) scan finish before the
    # fixture tears the window down.
    for _ in range(100):
        if window.thread.wait(50):
            break
        qapp.processEvents()


def test_open_report_does_not_crash_when_root_is_a_junction(window, tmp_path):
    real_dir = tmp_path / "real_target2"
    real_dir.mkdir()
    junction = tmp_path / "junction_point2"
    junction.symlink_to(real_dir, target_is_directory=True)

    report = real_dir / "_bracket_report.html"
    report.write_text("<html></html>", encoding="utf-8")

    # Simulate what start_scan() + a finished scan leave behind: the
    # scan root resolved (as core.py resolves it), and a report path
    # that -- because it came from the resolved root -- lives under
    # the real target, not the junction path the user picked.
    window._scan_root = junction.resolve()
    window._single_report_path = report
    window._index_path = None
    window.open_report_btn.setEnabled(True)

    # Before the fix, this raised an uncaught ValueError from
    # path.relative_to(root) -- the exact crash Neil hit scanning a
    # junction on his C: drive.
    window.open_report()

    if window._server is not None:
        window._server.shutdown()


def test_open_report_falls_back_gracefully_on_a_genuine_path_mismatch(window, tmp_path):
    # Belt-and-suspenders path: even if _scan_root and the report path
    # are mismatched for some other reason entirely, open_report()
    # must not raise -- it should fall back to a plain file:// open.
    root = tmp_path / "root3"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere3"
    elsewhere.mkdir()
    report = elsewhere / "_bracket_report.html"
    report.write_text("<html></html>", encoding="utf-8")

    window._scan_root = root
    window._single_report_path = report
    window._index_path = None
    window.open_report_btn.setEnabled(True)

    window.open_report()  # must not raise

    if window._server is not None:
        window._server.shutdown()


def test_archive_list_is_parsed_and_passed_on(window, tmp_path):
    window.archive_edit.setPlainText(str(tmp_path / "Photos"))
    assert window._archive_pairs() == [((tmp_path / "Photos").resolve(), tmp_path.resolve() / "PhotosRetired")]


def test_bad_archive_line_stops_before_anything_runs(window, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    window.source_edit.setText(str(tmp_path))
    window.archive_edit.setPlainText("not a full path")
    window.start_scan()
    assert warnings and window.scan_btn.isEnabled()


def test_scan_worker_applies_after_scanning_when_asked(qapp, tmp_path, monkeypatch):
    calls = []

    def fake_scan(folder, *args, **kwargs):
        calls.append(("scan", kwargs["hold_doubtful"]))
        return gui.core.ScanResult(folder=folder, n_raw=1)

    monkeypatch.setattr(gui.core, "scan_folder", fake_scan)
    monkeypatch.setattr(gui.core, "apply_folder", lambda folder, *a, **k: calls.append(("apply",)))
    monkeypatch.setattr(gui.core, "write_apply_log_csv", lambda *a: None)
    gui.ScanWorker(tmp_path, False, 6.0, 5.0, apply_after=True).run()
    assert calls == [("scan", True), ("apply",)]


def test_apply_boxes_start_unticked_and_nothing_applies(window, tmp_path, monkeypatch):
    assert [b.isChecked() for b in window.part_boxes.values()] == [False, False, False]
    told = []
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *a: told.append(a[2]))
    window.source_edit.setText(str(tmp_path))
    window.start_apply()
    assert told and "Tick which tabs" in told[0]


def test_history_dropdown_remembers_and_forgets(window, tmp_path):
    window.source_edit.setText(str(tmp_path))
    window._remember(tmp_path, "scanned")
    assert window.source_combo.itemText(0) == str(tmp_path)
    assert window.source_edit.text() == str(tmp_path)
    window.forget_folder()
    assert window.source_combo.count() == 0 and window.source_edit.text() == ""


def test_open_report_enabled_for_an_earlier_scan(window, tmp_path):
    (tmp_path / gui.core.REPORT_HTML_NAME).write_text("x")
    window.source_edit.setText(str(tmp_path))
    assert window.open_report_btn.isEnabled()


def test_empty_folder_box_does_not_apply_to_the_current_directory(window, monkeypatch):
    warned = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    window.part_boxes["brackets"].setChecked(True)
    window.start_apply()
    assert warned
