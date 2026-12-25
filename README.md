# bracket-cleaner

Finds exposure-bracket sets (AEB bursts, usually fired as a precaution
and most of the time not even needed) in a folder of RAW photos, picks
the single best-exposed frame from each set, and writes a reviewable
HTML contact sheet before anything is ever moved.

Non-keepers are never deleted outright — they're moved to a holding
folder (default `_BracketCulls`, created alongside the photos) so you
can spot-check them first.

Comes in two forms, sharing the same underlying logic:

- **A desktop app** — double-click, choose a folder, click Scan, review
  the report, click Apply Moves.
- **A command-line tool** — for scripted/batch use.

Both are Windows only for now.

---

## For anyone just running this tool

**No Python install needed.** Grab the latest build from this repo's
[Releases page](../../releases/latest) (or the **Actions** tab for the
newest build from `main`, if there isn't a tagged release yet):

- **Desktop app:** `Bracket-Cleaner-GUI-Windows` → `Bracket-Cleaner-GUI.exe`
- **Command line:** `bracket-cleaner-windows` → `bracket-cleaner.exe`

Double-click the GUI to open it. Windows may show a "Windows protected
your PC" SmartScreen warning the first time — this is a well-known false
positive for unsigned PyInstaller apps like this one. Click **More info**,
then **Run anyway**.

### Archive folders (optional)

To get culls out of the photo tree altogether, list one line per drive:

    E:\Photos = E:\PhotosRetired
    F:\Photos = F:\PhotosRetired

A frame culled from `E:\Photos\2016\Elk Lake` moves to
`E:\PhotosRetired\2016\Elk Lake`. Junctions are followed to the real
folder first, so scanning through a junctioned tree gives the same result.
Anything not under a listed photo folder still goes to the holding folder
inside its shoot. An existing archived file is never overwritten.

The desktop app has a box for this list and remembers it. The command line
uses the saved list too, unless you pass `--archive-root "PHOTOS=ARCHIVE"`
(repeatable) or `--no-archive`.

Moving files does not remove them from a Lightroom Classic catalog. They
show as missing until you remove them there (Library > Find All Missing
Photos).

### How it works

1. **Scan.** Point it at a folder and click **Scan (build report)**.
   Check **Include subfolders** to treat every subfolder with RAW files
   as its own independent shoot (bracket sets are never grouped across
   folders — a trip's 2024/2024-06-16/, 2024-06-20/, etc. each get their
   own report). This writes, into each scanned folder:
   - `_bracket_report.html` — a dark contact sheet: every bracket set,
     thumbnails, which frame is the keeper, and why.
   - `_bracket_decisions.json` — the picks behind it, hand-editable.
   - `_bracket_thumbs/` — the previews the report displays (JPEG data saved as
     `.thumb`, so Lightroom Classic doesn't import them).

   Nothing is moved at this stage.

2. **Review.** Click **Open Report**. The GUI quietly runs a small
   local review server for this (127.0.0.1 only, stops when you close
   the window) so the report's checkboxes can save with no dialog at
   all — see "Live, dialog-free saves" below. Every thumbnail has a
   checkbox under it — checked means "move to holding," unchecked means
   "keep." It starts out matching the tool's own pick; uncheck one you
   disagree with, or check a different frame in the same set to make
   that the keeper instead. The top of the report also shows an
   approximate size of everything currently selected to move, which
   updates live as you check/uncheck boxes, and a checkbox of its own —
   **"Don't process this folder at all"** — for when you decide an
   entire folder (in a multi-folder recursive run) shouldn't be touched;
   checking it and saving means Apply skips every frame there, however
   its individual checkboxes are set. When you're happy, click **Save my
   overrides as updated \_bracket_decisions.json**. (You can also just
   edit `_bracket_decisions.json` by hand instead, flipping `"action"`
   to `"keep"` or `"move"` for any frame, or adding `"skip_folder":
   true` — the checkboxes are a shortcut for that, not a replacement.)
   Leaving everything alone and running Apply directly is always fine
   too — nothing on disk changes until you do.

   **Live, dialog-free saves.** When the report is opened through the
   local review server (the GUI does this automatically; from the CLI,
   pass `--serve`), "Save my overrides" writes straight back to the
   exact `_bracket_decisions.json` it came from — no save dialog, no
   guessing where it landed. Reloading the page also re-reads the
   current on-disk file rather than the scan-time snapshot, so it
   reflects whatever you last saved. Opened as a plain local file
   instead (no server), the button falls back to the browser's own save
   dialog (which, depending on browser, may or may not let you choose
   exactly where it goes — otherwise it downloads, and you move it into
   the folder yourself, overwriting the original, before applying).

3. **Apply.** Click **Apply Moves**. Every frame still marked `"move"`
   goes into the holding folder; its sidecar files (`.xmp` and others,
   see `SIDECAR_EXTS` in `core.py`) travel with it.

**Scan and Apply** does steps 1 and 3 in one click. The report is still
written. Panorama/burst groups stay put, and so do doubtful sets (high
dynamic range, or flagged by the close-exposure option); both are
listed under "Your call" at the top of the report.

4. **Rescan safely.** Re-running Scan on a folder you've already
   reviewed never throws your work away. A folder whose **"Don't
   process this folder at all"** box was checked and saved is left
   completely alone on rescan -- nothing in it is even looked at. Any
   other folder keeps every already-reviewed frame's hand-picked action
   exactly as you left it; only files that are new since the last scan
   (e.g. you added a few more shots to that folder afterward) get a
   fresh pick for you to review. This means you can run Scan again on a
   whole tree at any time to pick up new photos without re-deciding
   folders you've already finished with.

5. **Clean up.** Once you're completely done with a folder tree
   (reviewed, applied, and happy with the result), click **Clean Up
   Review Files...** This removes `_bracket_report.html`,
   `_bracket_decisions.json`, and `_bracket_thumbs/` from every folder
   under it (plus the top-level index page, for a recursive run) --
   it's worth doing before Lightroom Classic (or anything else that
   walks the folder) indexes the thumbnail JPEGs as if they were real
   photos. Your RAW files, sidecars, and holding folder are never
   touched by this step.

### Picking the best exposure

The picker optimizes for fewest blown highlights: it chooses the
**brightest** frame in the set whose clipped-highlight area stays within
the clip limit (default 1%, "Clip limit" in the GUI, `--recoverable-clip`)
— an ETTR-style pick that keeps more usable shadow/midtone detail than
simply avoiding all clipping. If every frame in a set exceeds the
budget, it falls back to whichever frame clips least.

When two or more frames land within a few gray levels of that best
exposure, the **sharpest** of those near-tied frames is kept, rather
than the literal brightest one, so a frame with slight camera shake or
a focus miss doesn't win purely for being marginally brighter. This
only breaks ties among closely-exposed frames — it never overrides a
real exposure difference, since a genuinely darker frame reads as
"less sharp" by this measure anyway and sharpness-across-a-real-gap
would make the wrong kind of comparison. This matters most for
same-exposure safety/focus bracket sets (see below), where exposure
alone gives almost no signal to pick from.

A set is flagged **"high dynamic range — consider a manual HDR merge"**
when the keeper had to sit well below the set's brightest frame to stay
under budget: real highlight detail likely exists above it that no
single developed frame can capture. This tool doesn't attempt to
auto-merge those (tested and dropped — handheld-camera-shake and
wind-blown-foliage motion between bracket frames produced visible ghost
artifacts that simple alignment couldn't fix); it just flags them for
you to merge by hand with your usual HDR tool.

If a bracket set already has a merged output sitting in the folder
(matched by filename suffix: `-HDR`, `-Pano`, `-Panorama`, `-Merge`,
`-Merged`, `-Stack`), the best individual frame is still picked and kept
alongside it — only the other raw frames in that set move to holding.

### Panoramas and other same-exposure bursts

Frames shot close together in time aren't always a bracket — a panorama
sweep or a continuous burst can land in the same time window.

"Close together" is judged by the capture time recorded in the photo, not the
file's date, which copying or processing can change.

A time-clustered group becomes a bracket set only when, going by the recorded
shutter speed, aperture and ISO (read with exiftool):

- there are **at least three exposures**, each
- **at least about half a stop** from the next ("Min. step"; 0.4 is allowed
  for shutter-speed rounding).

Preview brightness can only veto: frames given more exposure must not look
darker. All frames must also come from the same camera, with the same pixel
dimensions and orientation. `.dng` files are not scanned (merged `-HDR.dng` /
`-Pano.dng` outputs are still noted). Without readable camera settings, nothing
is treated as a bracket.

A group that doesn't pass is left untouched unless you choose otherwise: it is
listed on the "Panos and bursts" tab, where ticking the frames to keep moves the
rest. Your choice is kept through rescans. Each frame shows
its sharpness and clipping, and clicking a thumbnail enlarges it. When the
camera settings match across a group, the proposed keep is simply the
sharpest frame.

Sometimes a close-exposure group does have an obvious best frame by eye
(a slightly different cloud pattern, a better moment of light) even
though the numbers can't tell them apart. `--tiebreak-close-groups`
(or the GUI's matching checkbox) picks a keeper for those groups too
instead of leaving them alone — but it comes with the same risk this
whole section exists to avoid: if the group actually is a panorama,
this will move its other source frames to holding. Sets picked this
way are flagged in the report as "close-exposure... verify these"
rather than looking like an ordinary confident pick, and it's off by
default.

### Multi-stop HDR panoramas

A panorama made of several HDR-bracketed stops (e.g. 6-11 triple
brackets swept across a scene, each stop a real exposure bracket)
isn't treated as one giant set. Each stop's own 3 (or however many)
frames still get grouped and picked independently, same as any other
bracket — which is also the safe outcome even if nothing below applies:
one frame is kept from every stop either way.

If a merged panorama output already exists in the folder (a `.dng`,
`.tif`, or `.jpg`/`.jpeg` ending in `-HDR`, `-Pano`, or a chained suffix
like `-HDR-Pano`), and its filename's frame number matches a frame in
one of those per-stop sets — usually the very first frame of the whole
sweep — that set's report entry notes the existing merge, same as an
ordinary single-bracket HDR merge. Later stops in the sweep won't be
individually linked back to that one merge file (there's no reliable
way to know how many stops it covers), but that doesn't change what
gets kept or moved.

### Portrait frames never mix into a landscape group (or vice versa)

A frame's shot-time orientation (read from the RAW file itself, not
guessed from its thumbnail) splits groups the same way a camera change
does: a portrait-held frame is never merged into the same bracket set
*or* panorama/burst group as landscape-held frames shot moments
earlier or later, even if the timing and brightness would otherwise
look like a continuous sequence. The report also labels any portrait
frame's thumbnail so you can spot it at a glance, and its thumbnail is
rotated upright for display (previews are stored sensor-native and
aren't pre-rotated, so without this a portrait shot would look sideways
in the contact sheet).

### Frames from more than one camera

If two cameras were used on the same shoot and their frames happen to
land within `--gap` of each other, they're never merged into the same
bracket set — a filename-based camera tag (the letter code before the
frame number, e.g. `XT1A` vs `N71K`, plus the extension) splits the
group first, even when the mixed brightness values would otherwise
look like a plausible bracket ramp.

### Focal length also splits groups

A real AEB bracket is never shot mid-zoom, so a change in focal length
between adjacent frames splits a group the same way a camera or
orientation change does. Focal length is read straight from the file's
EXIF block (not through a full raw-sensor decode) using the `exiftool`
executable — confirmed against real Fuji RAF files to correctly read
focal length where it matters (an earlier version used the `exifread`
Python library, which turned out unable to parse RAF files at all). A
frame whose focal length can't be read is never treated as "different"
from its neighbors — this check only ever acts when both frames' values
are actually known.

The Windows `.exe` builds bundle `exiftool` automatically — nothing to
install. Running from source (or the test suite) needs `exiftool` on
your PATH separately: `apt install libimage-exiftool-perl` on Linux,
`brew install exiftool` on macOS, or the Windows download from
[exiftool.org](https://exiftool.org/) otherwise. Without it, focal-length
grouping just quietly does nothing (every frame's focal length reads as
unknown) rather than erroring.

### Rescans reuse unchanged scores, and run on multiple files at once

Scoring a frame (decoding its embedded preview, computing sharpness and
clipping) now runs on a small thread pool instead of one file at a
time. A rescan of an already-reviewed folder also skips re-decoding any
file whose modification time and size haven't changed since the last
scan (and whose thumbnail is still on disk) — only files that are new
or have actually changed get re-scored.

### Command line

```
bracket-cleaner "L:\Photos\2024-06-16 Thacher"                 # scan
bracket-cleaner "L:\Photos\2024-06-16 Thacher" --recurse        # scan every subfolder too
bracket-cleaner "L:\Photos\2024-06-16 Thacher" --apply           # move per the decisions file(s)
bracket-cleaner "L:\Photos\2024-06-16 Thacher" --recurse --apply # apply across every subfolder
bracket-cleaner "L:\Photos\2024-06-16 Thacher" --serve           # scan, then serve the report for live saves
bracket-cleaner "L:\Photos\2024-06-16 Thacher" --cleanup         # remove report/decisions/thumbs when done
```

Run `bracket-cleaner --help` for the full flag list, including `--gap`
(bracket-set time grouping, default 6 sec), `--holding-folder`
(default `_BracketCulls`), `--serve` (see "Live, dialog-free saves"
above -- prints a `http://127.0.0.1:...` URL to open, and keeps running
until you press Enter), and `--cleanup` (removes this tool's own
generated files once you're done -- asks for confirmation first unless
you also pass `--yes`; never touches RAW files, sidecars, or the
holding folder).

---

## Long exposures

A series with any shutter speed slower than 1/4 s counts as a long
exposure, usually moving water. "Long exposures" (`--long-exposures`) chooses
Skip (default, left alone and not listed), Include, or Only. The limit is
adjustable (`--skip-slower-than`). Apply one pass before running another, since
a new scan replaces the folder's earlier report.

The gap between frames allows for the shutter time and long-exposure noise
reduction, so slow brackets stay together.

## Reviewing

Each frame shows shutter speed, aperture and ISO. Click one to fit it to the
screen, and click again for the full size of the camera's embedded preview.

The report has three tabs:

- **Brackets**: confident picks, already ticked "keep". The rest move on Apply.
- **Your call**: brackets with a doubt (high dynamic range, a darker frame over
  30% sharper than the pick). Nothing moves until you choose.
- **Panos and bursts**: groups that aren't brackets. Nothing moves until you choose.

Tick the frames to keep and the rest of that group moves. With nothing ticked,
the whole group stays. **Move all** is the only way to move a whole group.
To apply, tick the tabs you want next to **Apply Moves** (all start unticked,
and clear again afterward). Scan and Apply applies only Brackets.

Click a frame to enlarge it, and again for full size. Arrow keys or buttons step
through its group, K ticks "keep", Esc closes. Each frame also shows its
exposure in stops from the group's middle frame.

Back-to-back matching brackets are treated as one panorama run and all keep the
same exposure. A set whose pick still clips more than the limit (default 1% of
the picture) is held under "Your call". A rescan keeps only the choices you
changed.

Each group has a "Show in Lightroom" link. To use it, add
`lightroom/ShowInLightroom.lrplugin` in Lightroom Classic's Plug-in Manager and
keep Lightroom Classic open.

"Keep suggested: all Your call" (on each report and on the summary page) ticks
every untouched suggestion for you to review, except sets that may include
panorama frames. It moves nothing.

A set in which two frames share an exposure is always held, and frames kept from
a group you have applied are not grouped again.

After Apply Moves, and whenever you open a report, finished groups are hidden
and the summary page lists only folders that still have something to do. A set
is finished once its files have moved, or once you chose to keep all of it.

A scan of many folders carries on past a folder that fails, and lists the
failures at the end. The summary page leaves out folders with nothing to review.

A set that already has a merged `-HDR` or `-Pano` file shows it in a panel on
the right. Merged files are never moved.

A bracket needs three exposures at least a half stop apart
("Min. step", `--min-step`). The folder box keeps a drop-down of folders with
the dates they were last scanned and applied.

## For development

### Requirements

- Python 3.9+

### Install from source

```bash
pip install -e ".[dev]"
```

This installs both commands — `bracket-cleaner` (CLI) and
`bracket-cleaner-gui` (desktop app) — plus `pytest`, `pyinstaller`, and
`PyQt6` for development/building.

Run the GUI from source directly with:

```bash
bracket-cleaner-gui
```

### Building the executable yourself

Normally you don't need to — GitHub Actions builds both (the CLI exe and
the GUI exe) automatically on every push to `main`, and the results show
up under the **Actions** tab (or **Releases**, for tagged versions). Grab
the build from there rather than building locally, unless you're changing
the code and need to test something.

```powershell
# CLI -- from src/run_bracket_cleaner.py, a thin wrapper (PyInstaller
# needs a plain top-level script; running cli.py directly would break its
# internal relative imports). --collect-all rawpy bundles libraw's native
# DLL, which PyInstaller's default import-scan otherwise misses.
pyinstaller --onefile --name bracket-cleaner --paths src --collect-all rawpy `
  src/run_bracket_cleaner.py

# GUI -- same wrapper idea, plus --windowed (no console window)
pyinstaller --onefile --windowed --name Bracket-Cleaner-GUI --paths src --collect-all rawpy `
  --add-data "src/bracket_cleaner/assets;bracket_cleaner/assets" `
  src/run_bracket_cleaner_gui.py
```

## Releasing a new version

Before tagging, bump the version number in two places so it matches the
tag you're about to create (nothing does this automatically):

- `src/bracket_cleaner/__init__.py` — `__version__ = "X.Y.Z"`
- `pyproject.toml` — `version = "X.Y.Z"`

Then tag that commit `vX.Y.Z` and push the tag — GitHub Actions builds
both artifacts and attaches them to a new Release automatically:

```bash
git tag v1.0.0
git push origin v1.0.0
```

## Development / tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover the pure grouping/keeper/hard-set/recursion/apply logic
without needing real RAW files or rawpy/opencv (`score_frame` itself,
the only part that needs those, isn't exercised — it's built from
`Frame` objects directly instead).

## Supported RAW extensions

`.raf .nef .nrw .cr2 .cr3 .crw .arw .orf .rw2 .mrw .pef .srw`

`.dng` is not scanned; merged `-HDR.dng` and `-Pano.dng` files are still noted.

## Where this came from

Built from scratch for this account's photo-culling workflow, in the
same CLI+GUI/core-logic-split shape as this account's other Windows
tools (`jpeg-companion-cleaner`, `photo-date-organizer`, `add_frontmatter`),
with GitHub Actions building the `.exe` files. The exposure-picker and
hard-set-flagging logic went through a few rounds of real-photo testing
and tuning before landing on the ETTR-with-budget approach described
above.
