"""
cli.py -- command-line entry point for Bracket Cleaner.

    bracket-cleaner "L:\\Photos\\2024-06-16 Thacher"                 # scan, write report
    bracket-cleaner "L:\\Photos\\2024-06-16 Thacher" --recurse        # scan every subfolder too
    bracket-cleaner "L:\\Photos\\2024-06-16 Thacher" --apply          # move per the decisions file
    bracket-cleaner "L:\\Photos\\2024-06-16 Thacher" --cleanup        # remove report/decisions/thumbs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, config, core, server as review_server


def main(argv=None) -> int:
    print(f"Bracket Cleaner v{__version__}")

    ap = argparse.ArgumentParser(
        prog="bracket-cleaner",
        description=(
            "Detect exposure-bracket sets in a folder of RAW photos, pick the "
            "best-exposed frame from each, and write a reviewable HTML report "
            "before anything is ever moved."
        ),
    )
    ap.add_argument("folder", type=Path, help="Folder to scan")
    ap.add_argument(
        "--recurse", action="store_true",
        help="Also scan every subfolder, each treated as its own independent shoot "
             "(bracket sets are never grouped across folders)",
    )
    ap.add_argument(
        "--apply", action="store_true",
        help="Move every frame marked \"move\" per the _bracket_decisions.json file(s) "
             "already sitting in the folder(s) -- run without --apply first to generate them",
    )
    ap.add_argument(
        "--gap", type=float, default=core.DEFAULT_GAP_SECONDS,
        help=f"Max seconds between frames in the same bracket set (default {core.DEFAULT_GAP_SECONDS})",
    )
    ap.add_argument(
        "--skip-slower-than", type=float, default=core.DEFAULT_SKIP_SLOWER_THAN, metavar="SECONDS",
        help="Leave alone any series with any shutter speed longer than this "
             f"(default {core.DEFAULT_SKIP_SLOWER_THAN}; 0 turns the check off)",
    )
    ap.add_argument(
        "--long-exposures", choices=core.LONG_EXPOSURE_MODES, default="skip",
        help="What to do with series slower than --skip-slower-than: skip them (default), "
             "include them, or look at them only",
    )
    ap.add_argument(
        "--recoverable-clip", type=float, default=core.DEFAULT_RECOVERABLE_CLIP_PCT,
        help="Clip-highlight pct budget: picks the brightest frame in a set whose clipped-highlight "
             f"area stays within this budget, an ETTR-style pick (default {core.DEFAULT_RECOVERABLE_CLIP_PCT})",
    )
    ap.add_argument(
        "--holding-folder", default=core.DEFAULT_HOLDING_FOLDER,
        help=f"Name of the holding folder, created inside each scanned folder (default {core.DEFAULT_HOLDING_FOLDER})",
    )
    ap.add_argument(
        "--archive-root", action="append", metavar="PHOTOS=ARCHIVE",
        help="Move culls from under PHOTOS to the same relative path under ARCHIVE, instead of a "
             "holding folder inside each shoot. Repeat once per drive. Without \"=ARCHIVE\" the "
             "archive is PHOTOS plus \"Archive\". Default: the list saved by the desktop app",
    )
    ap.add_argument(
        "--no-archive", action="store_true",
        help="Ignore the saved archive list and use the holding folder inside each shoot",
    )
    ap.add_argument(
        "--serve", action="store_true",
        help="After scanning, start a local review server and print its URL instead of just "
             "writing the report to disk. Lets the report's \"Save my overrides\" checkboxes "
             "write straight back to the right _bracket_decisions.json with no save dialog. "
             "Keeps running (Ctrl+C or Enter to stop) until you're done reviewing.",
    )
    ap.add_argument(
        "--cleanup", action="store_true",
        help="Remove this tool's own generated files (the report, decisions file, and "
             "thumbnail folder) from the folder(s) instead of scanning or applying -- run "
             "this once you're completely done reviewing/applying a folder tree, so "
             "Lightroom Classic doesn't pick up the thumbnail JPEGs as real images. Never "
             "touches your RAW files, sidecars, or the holding folder.",
    )
    ap.add_argument(
        "--yes", action="store_true",
        help="Don't ask for confirmation before --cleanup removes anything",
    )
    ap.add_argument(
        "--tiebreak-close-groups", action="store_true",
        help="Also pick a keeper for time-clustered groups that aren't brackets, instead of "
             "leaving them alone. Those groups are often a panorama sweep or same-exposure burst, not "
             "a real bracket -- turning this on risks moving real panorama source frames to holding, "
             "so review the report's flagged 'close-exposure' sets before applying",
    )
    ap.add_argument(
        "--min-step", type=float, default=core.DEFAULT_MIN_STEP,
        help="Smallest step in stops between the exposures of a bracket (default %(default)s)",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = ap.parse_args(argv)

    folder = args.folder.resolve()
    if not folder.is_dir():
        print(f"Not a folder: {folder}", file=sys.stderr)
        return 1

    try:
        lines = [] if args.no_archive else (args.archive_root or config.load_config().get("archive_pairs", []))
        pairs = core.parse_archive_pairs(lines)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    for photo, archive in pairs:
        print(f"Archive: {photo} -> {archive}")

    if args.cleanup:
        cleanup_folders = core.discover_cleanup_folders(folder, args.recurse, args.holding_folder, pairs)
        index_path = folder / core.INDEX_HTML_NAME
        has_index = args.recurse and index_path.exists()
        if not cleanup_folders and not has_index:
            print("Nothing to clean up -- no report, decisions file, or thumbs folder found.")
            return 0

        print(f"This will remove the report, decisions file, and thumbs folder from "
              f"{len(cleanup_folders)} folder(s)"
              + (", plus the top-level index page" if has_index else "") + ":")
        for f in cleanup_folders:
            print(f"  {f}")
        if has_index:
            print(f"  {index_path} (index)")
        print("Your RAW files, sidecars, and holding folder(s) are never touched.")

        if not args.yes:
            print("Press Enter to proceed, or Ctrl+C to cancel...")
            try:
                input()
            except (KeyboardInterrupt, EOFError):
                print("\nCancelled -- nothing removed.")
                return 1

        total_removed = 0
        for f in cleanup_folders:
            for p in core.cleanup_folder(f):
                total_removed += 1
                print(f"Removed: {p}")
        if has_index:
            index_path.unlink()
            total_removed += 1
            print(f"Removed: {index_path}")

        print(f"\nCleaned up {len(cleanup_folders)} folder(s), {total_removed} item(s) removed.")
        return 0

    if args.apply:
        decision_folders = core.discover_decision_folders(folder, args.recurse, args.holding_folder, pairs)
        if not decision_folders:
            scope = "folder or its subfolders" if args.recurse else "folder"
            print(f"No {core.DECISIONS_JSON_NAME} found in that {scope} -- scan first (without --apply).",
                  file=sys.stderr)
            return 1

        apply_results = []
        for f in decision_folders:
            try:
                r = core.apply_folder(f, args.holding_folder, progress_cb=print, archive_pairs=pairs)
            except Exception as e:
                print(f"FAILED, continuing: {f}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            if r is not None:
                apply_results.append(r)

        total_moved = sum(r.moved for r in apply_results)
        total_errors = sum(len(r.errors) for r in apply_results)
        total_skipped = sum(1 for r in apply_results if r.skipped)
        print(f"\nScanned {len(decision_folders)} folder(s) with decisions.")
        print(f"Moved {total_moved} file(s) total.")
        if total_skipped:
            print(f"{total_skipped} folder(s) skipped (marked \"don't process this folder\").")
        if total_errors:
            print(f"{total_errors} error(s):")
            for r in apply_results:
                for p, msg in r.errors:
                    print(f"  {p}: {msg}")
        log_path = core.write_apply_log_csv(folder, apply_results)
        core.refresh_reports(folder, decision_folders)
        if log_path:
            print(f"Log saved to: {log_path}")
        return 0

    shoot_folders = core.discover_shoot_folders(folder, args.recurse, args.holding_folder, pairs)
    scan_results = []
    skipped_scan_count = 0
    failures = []
    for f in shoot_folders:
        try:
            r = core.scan_folder(
                f, args.gap, args.recoverable_clip, progress_cb=print,
                skip_slower_than=args.skip_slower_than,
                long_exposures=args.long_exposures,
                tiebreak_close_groups=args.tiebreak_close_groups,
                min_step=args.min_step,
            )
        except Exception as e:
            failures.append((f, f"{type(e).__name__}: {e}"))
            print(f"FAILED, continuing: {f}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        if r.skipped:
            skipped_scan_count += 1
        elif r.n_raw:
            scan_results.append(r)

    if failures:
        print(f"\n{len(failures)} folder(s) FAILED:")
        for f, msg in failures:
            print(f"  {f}: {msg}")
    if not scan_results:
        if failures:
            return 1
        if skipped_scan_count:
            print(f"\n{skipped_scan_count} folder(s) skipped (marked \"don't process this folder\").")
        else:
            print("No RAW capture files found.")
        return 0

    index_path = core.write_index(folder, scan_results)

    print(f"\nScanned {len(scan_results)} folder(s) with RAW files.")
    if skipped_scan_count:
        print(f"{skipped_scan_count} folder(s) skipped (marked \"don't process this folder\").")
    print(f"{sum(len(r.bracket_sets) for r in scan_results)} bracket set(s), "
          f"{sum(len(r.singles) for r in scan_results)} single file(s) left alone.")
    n_hard = sum(r.n_hard for r in scan_results)
    if n_hard:
        print(f"{n_hard} set(s) flagged for manual HDR merge.")
    n_excluded = sum(len(r.excluded_bursts) for r in scan_results)
    if n_excluded:
        n_pano = sum(r.n_panorama_likely for r in scan_results)
        n_burst = sum(r.n_burst_likely for r in scan_results)
        print(f"{n_excluded} time-clustered group(s) left alone "
              f"({n_pano} likely panorama, {n_burst} likely burst, unverified -- check the report).")
    n_close = sum(r.n_close_exposure for r in scan_results)
    if n_close:
        print(f"{n_close} close-exposure set(s) tie-broken -- verify these before applying.")
    report_path = index_path or scan_results[0].html_path
    if index_path:
        print(f"Index: {index_path}")
    else:
        print(f"Report: {scan_results[0].html_path}")

    if args.serve:
        server, port = review_server.start_server(folder)
        rel = report_path.relative_to(folder).as_posix()
        url = f"http://127.0.0.1:{port}/{rel}"
        print(f"\nReview server running -- open: {url}")
        print("\"Save my overrides\" in the report writes straight back to the right "
              "_bracket_decisions.json, no save dialog.")
        print("Press Enter when you're done reviewing to stop the server...")
        try:
            input()
        except (KeyboardInterrupt, EOFError):
            pass
        server.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
