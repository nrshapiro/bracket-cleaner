"""
find_bad_previews.py -- name the RAW files behind "Corrupt JPEG data" and
"Premature end of JPEG file" warnings.

    py find_bad_previews.py "E:\\Photos" ["F:\\Photos" ...] [--out bad_previews.csv]

Read-only on the photos. The warnings are printed by native library code
that doesn't know the file name, so the reading is done in a child process
that announces each file before touching it; whatever the child prints
next belongs to that file.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
from pathlib import Path

FILE_MARK = "@@FILE\t"
ERROR_MARK = "@@ERROR\t"
DONE_MARK = "@@DONE"


def _emit(text: str) -> None:
    # Unbuffered, so it can't arrive out of order with native stderr output.
    os.write(1, (text + "\n").encode("utf-8", errors="replace"))


def worker(roots: list) -> None:
    import rawpy
    from PIL import Image

    from bracket_cleaner import core

    for root in roots:
        for folder in core.discover_shoot_folders(Path(root), True):
            for path in core.find_raw_files(folder)[0]:
                _emit(FILE_MARK + str(path))
                try:
                    with rawpy.imread(str(path)) as raw:
                        thumb = raw.extract_thumb()
                    if thumb.format.name == "JPEG":
                        Image.open(io.BytesIO(thumb.data)).convert("RGB")
                except Exception as e:
                    _emit(f"{ERROR_MARK}{type(e).__name__}: {e}")
    _emit(DONE_MARK)


def read_messages(lines, on_file=lambda n: None):
    """Yield (file, message) from the child's combined output. Returns True
    if the child reached the end, False if it stopped part-way; in that case
    the last file it announced is reported too."""
    current, count, done = "", 0, False
    for line in lines:
        line = line.rstrip("\r\n")
        if line.startswith(FILE_MARK):
            current = line[len(FILE_MARK):]
            count += 1
            on_file(count)
        elif line == DONE_MARK:
            done = True
        elif line.startswith(ERROR_MARK):
            yield current, line[len(ERROR_MARK):]
        elif line.strip():
            yield current, line.strip()
    if not done:
        yield current, "reading stopped here (the child process ended early)"
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Name the RAW files that trigger JPEG warnings.")
    ap.add_argument("folders", nargs="+", help="Photo folders to check, subfolders included")
    ap.add_argument("--out", default="bad_previews.csv", help="CSV to write (default bad_previews.csv)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    missing = [f for f in args.folders if not Path(f).is_dir()]
    if missing:
        print(f"Not a folder: {', '.join(missing)}", file=sys.stderr)
        return 1
    if args.worker:
        worker(args.folders)
        return 0

    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker", *args.folders],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    flagged = set()

    def progress(n):
        if n % 500 == 0:
            print(f"{n} files checked, {len(flagged)} with messages", flush=True)

    # utf-8-sig so Excel shows non-ASCII folder names correctly.
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "message"])
        for path, message in read_messages(child.stdout, progress):
            writer.writerow([path, message])
            f.flush()
            flagged.add(path)
    child.wait()
    print(f"Done: {len(flagged)} file(s) with messages. Saved to {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
