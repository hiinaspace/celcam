"""A hold-to-swap A/B comparison viewer for finished PNG panels.

This is presentation code only: it renders nothing and grades nothing, and it
has no tolerances. It exists so a reviewer can pick any two panels out of a
sweep's manifest and click-and-hold to swap between them with no flicker --
small differences (a 1 % red veil, a sub-code-value print delta) are essentially
invisible side by side and obvious under a fast in-place toggle.

The flicker-free requirement is a correctness constraint, not a cosmetic one,
and it drives three implementation choices:

- the two on-screen ``<img>`` elements are the only ``<img>`` tags in the
  document; the fast hold-to-swap toggle only ever flips the top layer's
  opacity, it never touches an image ``src``;
- the whole manifest is preloaded with detached ``<img>`` elements and
  ``decode()``d before the hold interaction is enabled, because assigning
  ``src`` and using the image immediately does not guarantee a hitch-free
  first paint;
- zoom transforms the shared container, not the two layers separately, or a
  zoomed swap ends up misregistered by a subpixel and every comparison reads
  as motion.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

FOOTER = "HUMAN REVIEW — diagnostic only, never a release gate"


@dataclass(frozen=True)
class ComparePanel:
    axis: str  # "gel_material", "remjet", "defocus", "exposure", "resolution", "composite"
    level: str  # "intermediate tau 1.20", "none", "0.5x", ...
    frame: str  # "5426"
    png: Path  # must be a sibling of the output html
    caption: str = ""


def _no_script_close(text: str) -> str:
    """Guard a JSON payload embedded in a ``<script>`` element against ``</script``."""
    return text.replace("</", "<\\/")


def write_compare_viewer(
    path: Path,
    panels: Sequence[ComparePanel],
    *,
    title: str,
    notes: Sequence[str] = (),
    default_a: tuple[str, str, str] | None = None,
    default_b: tuple[str, str, str] | None = None,
) -> Path:
    """Write a self-contained hold-to-swap A/B viewer next to a run's PNGs."""
    if not panels:
        raise ValueError("panels must not be empty")
    for panel in panels:
        if panel.png.parent != path.parent:
            raise ValueError(
                f"{panel.png} is not a sibling of {path}: compare-viewer PNGs must live "
                "next to the generated HTML so the page can reference them by a bare "
                "relative filename"
            )
    known = {(panel.axis, panel.level, panel.frame) for panel in panels}
    if default_a is not None and default_a not in known:
        raise ValueError(f"default_a {default_a!r} does not name a panel in the manifest")
    if default_b is not None and default_b not in known:
        raise ValueError(f"default_b {default_b!r} does not name a panel in the manifest")

    manifest = [
        {
            "axis": panel.axis,
            "level": panel.level,
            "frame": panel.frame,
            "png": panel.png.name,
            "caption": panel.caption,
        }
        for panel in panels
    ]
    manifest_json = _no_script_close(json.dumps(manifest))
    default_a_json = json.dumps(list(default_a) if default_a is not None else None)
    default_b_json = json.dumps(list(default_b) if default_b is not None else None)
    notes_html = "".join(f'<p class="note">{escape(text)}</p>' for text in notes)

    html = f"""<!doctype html>
<meta charset="utf-8">
<title>{escape(title)}</title>
<style>
{_STYLE}
</style>
<h1>{escape(title)}</h1>
{notes_html}
<p class="sub">Hold (pointer or Space) over the pane to peek B; click to latch B; zoom
with the button or the Z key; arrow keys step whichever of A/B was last touched.</p>
<div id="status">decoding 0/{len(panels)}</div>

<div class="bar">
  <div class="field"><span>A axis</span><select id="axisA"></select></div>
  <div class="field"><span>A level</span><select id="levelA"></select></div>
  <div class="field"><span>A frame</span><select id="frameA"></select></div>
  <div class="field"><span>B axis</span><select id="axisB"></select></div>
  <div class="field"><span>B level</span><select id="levelB"></select></div>
  <div class="field"><span>B frame</span><select id="frameB"></select></div>
  <button id="zoom" type="button" aria-pressed="false">zoom 1x</button>
</div>

<div class="pane" id="pane">
  <div class="stage" id="stage">
    <img class="layer layer-a" id="imgA" alt="A panel">
    <img class="layer layer-b" id="imgB" alt="B panel">
  </div>
</div>

<div class="readout">
  <div><span class="who">A</span> <span id="labelA"></span></div>
  <div><span class="who">B</span> <span id="labelB"></span></div>
</div>

<footer>{FOOTER}</footer>

<script type="application/json" id="manifest">{manifest_json}</script>
<script>
(function () {{
  const MANIFEST = {manifest_json};
  const DEFAULT_A = {default_a_json};
  const DEFAULT_B = {default_b_json};
{_SCRIPT_BODY}
}})();
</script>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


_STYLE = """
  :root { color-scheme: dark; }
  body { background:#222; color:#eee; font:14px/1.5 system-ui, sans-serif; margin:0;
    padding:24px 32px; }
  h1 { font-size:20px; font-weight:600; margin:0 0 4px; }
  p.sub { color:#ffd27f; margin:4px 0; max-width:75ch; }
  p.note { color:#aaa; margin:2px 0; max-width:75ch; }
  .bar { display:flex; gap:16px; align-items:flex-end; flex-wrap:wrap; margin:16px 0; }
  .field { display:flex; flex-direction:column; gap:2px; }
  .field span { color:#888; font-size:12px; }
  select, button { font:inherit; background:#222; color:#eee; border:1px solid #444;
    padding:4px 8px; }
  select:disabled, button:disabled { opacity:0.5; }
  button { cursor:pointer; }
  button[aria-pressed="true"] { background:#3a5; color:#000; border-color:#3a5; }
  #status { font-variant-numeric:tabular-nums; color:#888; margin:8px 0; }
  .pane { overflow:auto; border:1px solid #333; background:#000;
    max-width:min(100%, 1100px); max-height:75vh; touch-action:pan-x pan-y; }
  .pane.ready { cursor:pointer; }
  .stage { position:relative; display:inline-block; transform-origin:0 0; }
  .layer { display:block; position:absolute; top:0; left:0; image-rendering:pixelated;
    user-select:none; -webkit-user-drag:none; }
  .layer-a { position:relative; }
  .layer-b { opacity:0; transition:none; }
  .layer-b.shown { opacity:1; }
  .readout { display:flex; gap:32px; margin-top:10px; font-variant-numeric:tabular-nums;
    flex-wrap:wrap; }
  .readout .who { color:#fff; font-weight:600; }
  footer { color:#888; margin-top:24px; }
"""

# Pure JS, no Python interpolation below -- this keeps the template above free of
# doubled braces. MANIFEST / DEFAULT_A / DEFAULT_B are declared by the caller.
_SCRIPT_BODY = """
  const els = {
    axisA: document.getElementById('axisA'),
    levelA: document.getElementById('levelA'),
    frameA: document.getElementById('frameA'),
    axisB: document.getElementById('axisB'),
    levelB: document.getElementById('levelB'),
    frameB: document.getElementById('frameB'),
    imgA: document.getElementById('imgA'),
    imgB: document.getElementById('imgB'),
    labelA: document.getElementById('labelA'),
    labelB: document.getElementById('labelB'),
    status: document.getElementById('status'),
    zoom: document.getElementById('zoom'),
    pane: document.getElementById('pane'),
    stage: document.getElementById('stage'),
  };
  const ALL_SELECTS = [els.axisA, els.levelA, els.frameA, els.axisB, els.levelB, els.frameB];

  const SEP = '\\u0001';
  const AXES = [];
  const LEVELS_BY_AXIS = {};
  const ALL_FRAMES = [];
  const BY_KEY = {};
  for (const panel of MANIFEST) {
    BY_KEY[panel.axis + SEP + panel.level + SEP + panel.frame] = panel;
    if (!AXES.includes(panel.axis)) AXES.push(panel.axis);
    if (!LEVELS_BY_AXIS[panel.axis]) LEVELS_BY_AXIS[panel.axis] = [];
    if (!LEVELS_BY_AXIS[panel.axis].includes(panel.level)) {
      LEVELS_BY_AXIS[panel.axis].push(panel.level);
    }
    if (!ALL_FRAMES.includes(panel.frame)) ALL_FRAMES.push(panel.frame);
  }

  function findPanel(axis, level, frame) {
    return BY_KEY[axis + SEP + level + SEP + frame];
  }

  function firstPanelFor(axis, level) {
    for (const frame of ALL_FRAMES) {
      const panel = findPanel(axis, level, frame);
      if (panel) return panel;
    }
    return undefined;
  }

  function makeSelection(triple) {
    if (triple) return { axis: triple[0], level: triple[1], frame: triple[2] };
    return { axis: MANIFEST[0].axis, level: MANIFEST[0].level, frame: MANIFEST[0].frame };
  }

  const ZOOM_LEVELS = [1, 2, 4, 8];
  let originX = 50, originY = 50;

  const state = {
    ready: false,
    zoomIndex: 0,
    latched: false,
    holding: false,
    lastTouched: 'B',
    a: makeSelection(DEFAULT_A),
    b: makeSelection(DEFAULT_B),
  };

  function fillSelect(select, values) {
    select.innerHTML = '';
    for (const value of values) {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    }
  }

  function refreshOptions(prefix, sel) {
    const axisSelect = els['axis' + prefix];
    fillSelect(axisSelect, AXES);
    axisSelect.value = sel.axis;
    const levelSelect = els['level' + prefix];
    fillSelect(levelSelect, LEVELS_BY_AXIS[sel.axis] || []);
    levelSelect.value = sel.level;
    const frameSelect = els['frame' + prefix];
    fillSelect(frameSelect, ALL_FRAMES);
    for (const option of frameSelect.options) {
      option.disabled = !findPanel(sel.axis, sel.level, option.value);
    }
    frameSelect.value = sel.frame;
  }

  function updateLabel(prefix, sel) {
    const panel = findPanel(sel.axis, sel.level, sel.frame);
    const el = els['label' + prefix];
    if (!panel) {
      el.textContent = '(no panel for this combination)';
      return;
    }
    el.textContent = panel.axis + ' \\u00b7 ' + panel.level + ' \\u00b7 frame ' + panel.frame
      + (panel.caption ? ' \\u2014 ' + panel.caption : '');
  }

  function applySelection(prefix, sel) {
    refreshOptions(prefix, sel);
    updateLabel(prefix, sel);
    const panel = findPanel(sel.axis, sel.level, sel.frame);
    if (!panel) return;
    const img = els['img' + prefix];
    if (img.getAttribute('src') !== panel.png) img.setAttribute('src', panel.png);
  }

  function renderSelection() {
    applySelection('A', state.a);
    applySelection('B', state.b);
  }

  function renderVisual() {
    const shown = state.holding || state.latched;
    els.imgB.classList.toggle('shown', shown);
    const zoomValue = ZOOM_LEVELS[state.zoomIndex];
    els.zoom.textContent = 'zoom ' + zoomValue + 'x';
    els.zoom.setAttribute('aria-pressed', String(zoomValue > 1));
    els.stage.style.transform = 'scale(' + zoomValue + ')';
    els.stage.style.transformOrigin = originX + '% ' + originY + '%';
  }

  function bindTriple(prefix) {
    els['axis' + prefix].addEventListener('change', () => {
      const sel = state[prefix.toLowerCase()];
      sel.axis = els['axis' + prefix].value;
      const levels = LEVELS_BY_AXIS[sel.axis] || [];
      if (!levels.includes(sel.level)) sel.level = levels[0];
      const panel = findPanel(sel.axis, sel.level, sel.frame)
        || firstPanelFor(sel.axis, sel.level);
      if (panel) sel.frame = panel.frame;
      state.lastTouched = prefix;
      renderSelection();
    });
    els['level' + prefix].addEventListener('change', () => {
      const sel = state[prefix.toLowerCase()];
      sel.level = els['level' + prefix].value;
      const panel = findPanel(sel.axis, sel.level, sel.frame)
        || firstPanelFor(sel.axis, sel.level);
      if (panel) sel.frame = panel.frame;
      state.lastTouched = prefix;
      renderSelection();
    });
    els['frame' + prefix].addEventListener('change', () => {
      const sel = state[prefix.toLowerCase()];
      sel.frame = els['frame' + prefix].value;
      state.lastTouched = prefix;
      renderSelection();
    });
  }
  bindTriple('A');
  bindTriple('B');

  function stepLevel(prefix, delta) {
    const sel = state[prefix.toLowerCase()];
    const levels = LEVELS_BY_AXIS[sel.axis] || [];
    if (levels.length === 0) return;
    let index = (levels.indexOf(sel.level) + delta + levels.length) % levels.length;
    sel.level = levels[index];
    const panel = findPanel(sel.axis, sel.level, sel.frame)
      || firstPanelFor(sel.axis, sel.level);
    if (panel) sel.frame = panel.frame;
    renderSelection();
  }

  function stepFrame(prefix, delta) {
    const sel = state[prefix.toLowerCase()];
    const frames = ALL_FRAMES.filter((frame) => findPanel(sel.axis, sel.level, frame));
    if (frames.length === 0) return;
    let index = (frames.indexOf(sel.frame) + delta + frames.length) % frames.length;
    sel.frame = frames[index];
    renderSelection();
  }

  function beginHold() {
    if (!state.ready) return;
    state.holding = true;
    renderVisual();
  }
  function endHold() {
    state.holding = false;
    renderVisual();
  }

  let clickStart = 0;
  let clickMoved = false;
  let pointerDownPos = null;

  els.pane.addEventListener('pointerdown', (event) => {
    if (!state.ready) return;
    clickStart = performance.now();
    clickMoved = false;
    pointerDownPos = { x: event.clientX, y: event.clientY };
    beginHold();
  });
  els.pane.addEventListener('pointermove', (event) => {
    const rect = els.stage.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      originX = ((event.clientX - rect.left) / rect.width) * 100;
      originY = ((event.clientY - rect.top) / rect.height) * 100;
    }
    if (pointerDownPos) {
      const dx = event.clientX - pointerDownPos.x;
      const dy = event.clientY - pointerDownPos.y;
      if (Math.hypot(dx, dy) > 6) clickMoved = true;
    }
    if (ZOOM_LEVELS[state.zoomIndex] > 1) renderVisual();
  });
  function finishPointer() {
    if (!state.ready) return;
    const wasHolding = state.holding;
    endHold();
    const duration = performance.now() - clickStart;
    if (wasHolding && !clickMoved && duration < 400) {
      state.latched = !state.latched;
      renderVisual();
    }
    pointerDownPos = null;
  }
  els.pane.addEventListener('pointerup', finishPointer);
  els.pane.addEventListener('pointercancel', () => { endHold(); pointerDownPos = null; });
  els.pane.addEventListener('pointerleave', () => {
    if (state.holding) endHold();
    pointerDownPos = null;
  });

  window.addEventListener('keydown', (event) => {
    if (event.code === 'Space') {
      event.preventDefault();
      if (event.repeat) return;
      beginHold();
    } else if (event.key === 'z' || event.key === 'Z') {
      event.preventDefault();
      state.zoomIndex = (state.zoomIndex + 1) % ZOOM_LEVELS.length;
      renderVisual();
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      stepLevel(state.lastTouched, -1);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      stepLevel(state.lastTouched, 1);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      stepFrame(state.lastTouched, -1);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      stepFrame(state.lastTouched, 1);
    }
  });
  window.addEventListener('keyup', (event) => {
    if (event.code === 'Space') {
      event.preventDefault();
      endHold();
    }
  });

  els.zoom.addEventListener('click', () => {
    state.zoomIndex = (state.zoomIndex + 1) % ZOOM_LEVELS.length;
    renderVisual();
  });

  renderSelection();
  renderVisual();

  const total = MANIFEST.length;
  let decoded = 0;
  els.status.textContent = 'decoding 0/' + total;
  const decodes = MANIFEST.map((panel) => {
    const probe = document.createElement('img');
    probe.setAttribute('src', panel.png);
    return probe.decode().catch(() => {}).then(() => {
      decoded += 1;
      els.status.textContent = 'decoding ' + decoded + '/' + total;
    });
  });
  Promise.all(decodes).then(() => {
    state.ready = true;
    els.status.textContent = 'ready \\u2014 ' + total + ' panels decoded, hold or click';
    els.pane.classList.add('ready');
    for (const select of ALL_SELECTS) select.disabled = false;
  });
  for (const select of ALL_SELECTS) select.disabled = true;
"""
