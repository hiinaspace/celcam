# Task card: p22-05 — a hold-to-swap A/B comparison viewer

## Goal

A reusable generator that writes one self-contained `compare.html` next to a run
directory's PNGs, letting a reviewer pick any two panels and **click-and-hold to
swap them in place with no flicker**. Small differences — a 1 % red veil, a
sub-code-value print delta — are essentially invisible side by side and obvious
under a fast in-place toggle. That is why this exists.

Afterwards, `p22-06` (and any later sweep) can call one function with its panel
manifest and get a review page.

## Physics / reference

None. This is presentation code and grades nothing. It has no tolerances and no
fixtures.

There is one substantive constraint, and it is a *correctness* constraint rather
than a cosmetic one: **the swap must not flicker.** A reviewer judging a 1 %
difference cannot distinguish "the image changed" from "the browser repainted".
That forces three implementation choices which are not negotiable:

- both images are `<img>` elements whose `src` is assigned **once, at init**, and
  the swap toggles opacity/visibility only — the script must never assign to
  `.src` after init;
- every image is `await img.decode()`d before the hold interaction is enabled,
  because `new Image().src = ...` does not guarantee the first paint is hitch-free;
- zoom transforms the **container**, not the two layers separately, or a zoomed
  swap ends up misregistered by a subpixel and every comparison reads as motion.

## Acceptance

```
uv run pytest tests/test_compare_viewer.py
```

- [ ] `uv run pytest` passes.
- [ ] `ruff format --check` and `ruff check` clean on the new files.
- [ ] A hand check: generate a page from two of the existing PNGs in
      `/tmp/celcam-p22-01e-cuda/`, serve it with
      `cd /tmp && python3 -m http.server 8000`, and confirm in a browser that
      hold-to-swap works and does not flash. Report what you saw.

## Files

- `src/celcam/review/__init__.py` — new package. It renders nothing and grades
  nothing, so it does not belong under `benchmark/`.
- `src/celcam/review/compare.py` — `ComparePanel` and `write_compare_viewer`.
- `tests/test_compare_viewer.py`.

## API

```python
@dataclass(frozen=True)
class ComparePanel:
    axis: str      # "gel_material", "remjet", "defocus", "exposure", "resolution", "composite"
    level: str     # "intermediate tau 1.20", "none", "0.5x", ...
    frame: str     # "5426"
    png: Path      # must be a sibling of the output html
    caption: str = ""


def write_compare_viewer(
    path: Path,
    panels: Sequence[ComparePanel],
    *,
    title: str,
    notes: Sequence[str] = (),
    default_a: tuple[str, str, str] | None = None,   # (axis, level, frame)
    default_b: tuple[str, str, str] | None = None,
) -> Path
```

Raises `ValueError` on: an empty manifest; any `png.parent != path.parent` (the
relative-href rule below); a `default_a`/`default_b` naming a panel not present.

## Behaviour

- **Self-contained.** No external stylesheet, script, font or image. The manifest
  is embedded via `json.dumps` into an inline `<script type="application/json">`.
  Follow the house style of `benchmark/water_shimmer.py::_write_player` (line
  154) — an f-string written with `path.write_text`.
- **Relative refs only.** PNGs are referenced by `png.name`, never an absolute
  path and never a `data:` URI, matching `benchmark/rostrum._contact_sheet`'s
  `href="{image_path.name}"`. The page must work when served by
  `python -m http.server` from the run directory.
- **Two stacked `<img>`** in a `position:relative` container, `src` set once at
  load, swap by toggling a class that flips opacity on the B layer with
  `transition:none`.
- **Preload and decode** the whole manifest on load with a visible `decoding
  n/N` status; keep the hold interaction disabled until it resolves.
- **Hold to swap**: `pointerdown` / `pointerup` / `pointercancel` /
  `pointerleave` on the image area — one path covering mouse, pen and touch —
  plus `keydown`/`keyup` on Space with `preventDefault()` (so the page does not
  scroll) and an `if (e.repeat) return` guard (so autorepeat does not re-fire).
  Plus a click-to-latch toggle, so a comparison can be pinned on B hands-free.
- **Pixel zoom**: a button and the `z` key cycling 1× / 2× / 4× / 8×, applying
  `image-rendering: pixelated` and a `transform: scale()` on the container with
  `transform-origin` following the last cursor position. Scroll to pan inside an
  `overflow:auto` pane — drag would fight hold-to-swap. The subjects here are a
  few pixels across, so this is load-bearing, not a nicety.
- **Arrow keys**: Left/Right step the level along the current axis, Up/Down step
  the frame. They drive whichever of A or B was last touched, defaulting to B.
- **Selectors**: two independent (axis, level, frame) `<select>` triples. Level
  options re-filter when the axis changes; a frame absent from an axis is
  *disabled* rather than removed, so the grid's shape stays visible.
- A and B labels, captions and any metric text printed under the pane.
- Dark `#222` / `#eee` to match the SVG sheets, and the same footer string every
  sheet carries: `HUMAN REVIEW — diagnostic only, never a release gate`.

## Tests

String assertions on the generated HTML — no browser, no snapshot. Test exactly
the properties that are load-bearing and silently breakable:

- [ ] exactly two `<img>` tags;
- [ ] every manifest PNG appears as a bare filename, and no absolute path and no
      `data:` URI appears anywhere in the document;
- [ ] a regex over the script body finds **no** assignment to `.src`;
- [ ] `decode(` is present; `image-rendering` with `pixelated` is present;
- [ ] the embedded JSON round-trips to the input manifest;
- [ ] a non-sibling PNG, an empty manifest, and an unknown `default_a` each raise
      `ValueError`.

## Non-goals

- **Do not touch the three existing `_write_player` functions**
  (`benchmark/water_shimmer.py:154`, `selected_shimmer_motion.py:109`,
  `temporal_ocean_shimmer.py:184`). They are frame-sequence *players* for
  temporal review; this is an axis-manifest *A/B swap*. Different tool, and their
  runs are already reviewed and recorded. Do not helpfully consolidate them.
- Do not move `_write_png`, `_normalize_preview` or `_contact_sheet` out of
  `benchmark/rostrum.py`. Twenty modules import them; that is a separate cleanup
  and it is deliberately deferred.
- No image processing, no metric computation, no diff/onion-skin/slider modes.
  The caller supplies finished PNGs and any text.
- No build step, no npm, no bundler, no framework.

## Rules

- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising.
- Project-owned code stays under `ty`.
