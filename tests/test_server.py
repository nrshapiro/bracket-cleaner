"""
Tests for bracket_cleaner.server -- the local review server that lets
the report's checkboxes save straight back to the right
_bracket_decisions.json with no browser save dialog.
"""

import json

import pytest
from urllib.request import urlopen, Request
from urllib.error import HTTPError

from bracket_cleaner import server as review_server


@pytest.fixture
def running_server(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    (folder / "_bracket_report.html").write_text("<html>hi</html>", encoding="utf-8")
    (folder / "_bracket_decisions.json").write_text(
        json.dumps({"sets": [], "skip_folder": False}), encoding="utf-8"
    )
    srv, port = review_server.start_server(tmp_path)
    try:
        yield tmp_path, folder, port
    finally:
        srv.shutdown()


def test_serves_static_report_file(running_server):
    _, folder, port = running_server
    with urlopen(f"http://127.0.0.1:{port}/shoot/_bracket_report.html") as r:
        assert b"hi" in r.read()


def test_get_decisions_returns_current_disk_content(running_server):
    _, folder, port = running_server
    with urlopen(f"http://127.0.0.1:{port}/__decisions__?rel=shoot") as r:
        data = json.loads(r.read())
    assert data == {"sets": [], "skip_folder": False}


def test_save_writes_straight_to_the_right_file(running_server):
    _, folder, port = running_server
    new_decisions = {"sets": [], "skip_folder": True}
    req = Request(
        f"http://127.0.0.1:{port}/__save__?rel=shoot",
        data=json.dumps(new_decisions).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req) as r:
        resp = json.loads(r.read())
    assert resp["ok"] is True
    assert resp["path"] == str(folder / "_bracket_decisions.json")

    on_disk = json.loads((folder / "_bracket_decisions.json").read_text(encoding="utf-8"))
    assert on_disk == new_decisions


def test_save_rejects_path_escaping_the_server_root(running_server):
    _, folder, port = running_server
    req = Request(
        f"http://127.0.0.1:{port}/__save__?rel=../../etc",
        data=json.dumps({"sets": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as exc_info:
        urlopen(req)
    assert exc_info.value.code == 400


def test_save_refuses_to_create_a_new_decisions_file(running_server, tmp_path):
    # /__save__ only ever overwrites an existing decisions file -- it
    # must never materialize one in an arbitrary folder from a stray
    # or crafted request.
    _, folder, port = running_server
    (tmp_path / "no_decisions_here").mkdir()
    req = Request(
        f"http://127.0.0.1:{port}/__save__?rel=no_decisions_here",
        data=json.dumps({"sets": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as exc_info:
        urlopen(req)
    assert exc_info.value.code == 400
    assert not (tmp_path / "no_decisions_here" / "_bracket_decisions.json").exists()


def test_thumbnails_are_served_as_jpeg(tmp_path):
    import urllib.request

    from bracket_cleaner import server

    (tmp_path / "a.thumb").write_bytes(b"\xff\xd8")
    httpd, port = server.start_server(tmp_path)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/a.thumb") as r:
            assert r.headers["Content-Type"] == "image/jpeg"
    finally:
        httpd.shutdown()
