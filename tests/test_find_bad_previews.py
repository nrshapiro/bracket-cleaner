import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import find_bad_previews as fbp


def test_messages_are_attributed_to_the_file_announced_before_them():
    lines = [
        "@@FILE\ta.raf\n", "@@FILE\tb.raf\n", "Premature end of JPEG file\r\n",
        "@@FILE\tc.raf\n", "@@ERROR\tLibRawError: bad\n", "@@DONE\n",
    ]
    assert list(fbp.read_messages(lines)) == [
        ("b.raf", "Premature end of JPEG file"), ("c.raf", "LibRawError: bad"),
    ]


def test_early_end_names_the_last_file():
    rows = list(fbp.read_messages(["@@FILE\ta.raf\n"]))
    assert rows[0][0] == "a.raf" and "stopped" in rows[0][1]


def test_end_to_end_reports_an_unreadable_raw(tmp_path):
    bad = tmp_path / "shoot" / "bad.raf"
    bad.parent.mkdir()
    bad.write_bytes(b"not a raw file")
    out = tmp_path / "out.csv"

    assert fbp.main([str(tmp_path), "--out", str(out)]) == 0

    with open(out, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2 and Path(rows[1][0]).name == "bad.raf" and "LibRaw" in rows[1][1]
