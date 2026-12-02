# Task card: p22-04 — antihalation states, and the gel's missing anisotropy

## Goal

Two knobs that p22-06 needs and that do not exist yet:

1. A **named antihalation state** on the negative, so the halation *ratio* can
   change and not only its overall strength.
2. `gel_anisotropy` plumbed through `backlit_matte_sweep._scene`, which today
   silently builds a gel that cannot exist.

Afterwards a caller can ask for "the same 5219, with the remjet peeled off" and
for a named `GELS` preset whose exponent and asymmetry actually arrive together.

## Physics / reference

### The antihalation states

`HalationSpec.halation_strength` defaults to `(0.015, 0.005, 0.0)`. That is not a
neutral value: both bundled profiles declare `"antihalation": "strong"` (see
`src/celcam/data/profiles/kodak_vision3_500t.json`), so **the default is already
the remjet-suppressed case**, and `film/stock.py` never reads the flag.

The bound is Fresnel. A base/air interface at n = 1.5 returns
`((n-1)/(n+1))**2 = 4.0%` at normal incidence, and that caps what can come back
off the base before any antihalation layer absorbs any of it. The three states
recorded in `docs/tasks/p4-02-development-and-halation.md`:

| state | strength (R,G,B) | halo R:G:B at r=4 px | r99 |
|---|---|---|---|
| `remjet` (bundled prior) | `(0.015, 0.005, 0.000)` | 1.000 : 0.337 : 0.000 | 1.4 px |
| `half_suppressed` | `(0.025, 0.012, 0.004)` | 1.000 : 0.486 : 0.163 | 2.2 px |
| `none` | `(0.040, 0.020, 0.008)` | 1.000 : 0.510 : 0.206 | 3.2 px |

**What this is.** The same Kodak VISION3 500T 5219 — same H-D curves, same
spectral sensitivities, same dye densities, same emulsion scatter — with the
remjet backing peeled off and nothing else changed. That is a real thing people
do to real film, and it is the only claim being made.

**What this is not.** It is not a named non-remjet *stock*. No such profile is
bundled, none is measured here, and the strengths are read off a Fresnel bound
rather than off a datasheet. Bundling a `FilmStock` for it would be fitting a
stock to a demonstration. The docstring must say this, because the code is what
the next benchmark reads.

Measured impulse response through `apply_halation` on a delta, 20 mm film
diagonal, three film pitches — these are the numbers the tests pin:

| pitch | E beyond r=1 px (remjet / half / none) | E beyond r=3 px | ring R:G:B, remjet → none |
|---|---|---|---|
| 31.25 µm/px (512×384) | 1.18 / 1.94 / 3.05 % | 0.432 / 0.713 / 1.124 % | 1.00:0.34:0.00 → 1.00:0.51:0.21 |
| 15.63 µm/px (1024×768) | 10.30 / 11.12 / 12.32 % | 1.065 / 1.758 / 2.772 % | — |
| 7.81 µm/px (2048×1536) | 45.41 / 45.93 / 46.69 % | 4.528 / 5.382 / 6.631 % | — |

`halation_spec_for_antihalation` changes **only** `halation_strength`. It must
not touch `scatter_amount`, `scatter_core_um`, `scatter_tail_um` or
`scatter_tail_weight`: emulsion scatter is a different physical stage from base
back-reflection, and conflating them is exactly why the existing uniform
`_halation_spec(scale)` knob cannot express this axis.

### The gel's anisotropy

`celcam.scene.gel` names four internally consistent presets, because particle
size sets selectivity and forward-peaking *together* — sub-wavelength particles
give `lambda^-4` with essentially zero asymmetry, particles at or above the
wavelength forward-scatter tightly with little colour. The module's docstring
states the finding: **a gel that both tints strongly and blooms tightly does not
exist.**

`backlit_matte_sweep._scene` (lines 375-381) calls `gel_object(...,
exponent=gel_exponent)` and **never passes `anisotropy`**, so the
`FORWARD_ANISOTROPY = 0.85` default applies whatever exponent is asked for. A
caller requesting `GELS["rayleigh"]`'s exponent 4.0 gets `g = 0.85` — precisely
the `lambda^-4` + strong-forward-peaking pairing that p4-02 calls out by name as
*"a beautiful blue halo, and it describes no gel that exists"*. This is a live
defect, not a gap.

No committed result depends on it: no caller has ever passed a non-zero
`gel_sigma_s`, so no gel object has ever been built by a benchmark. Say that in
the commit message.

## Acceptance

```
uv run pytest tests/test_film.py tests/test_gel.py tests/test_backlit_matte_sweep.py
uv run celcam validate
```

- [ ] `uv run celcam validate` still reports **34/34** fixtures, unchanged.
- [ ] `uv run pytest` passes, with the new tests below.
- [ ] `ruff format --check src/celcam/film/negative.py src/celcam/benchmark/backlit_matte_sweep.py`
      and `ruff check` are clean on the touched files. (Note
      `src/celcam/calibration.py` is unformatted at HEAD — pre-existing, leave it.)

New tests:

- [ ] `ANTIHALATION_STATES` is strictly monotone per channel across
      `remjet` → `half_suppressed` → `none`, and no channel exceeds
      `FRESNEL_NORMAL_INCIDENCE_RETURN`.
- [ ] Every state is red-dominant: `R > G >= B`.
- [ ] `halation_spec_for_antihalation` changes `halation_strength` **and nothing
      else** — compare every other field against `HalationSpec()`.
- [ ] Impulse-response energy beyond r = 3 px at 31.25 µm/px reproduces
      `0.432 / 0.713 / 1.124 %` to 3 decimal places, and is strictly increasing.
      Put the measured numbers in the comment beside the assertion.
- [ ] A `GELS` preset's anisotropy reaches the built scene: for each name, a
      `_scene(..., gel_sigma_s=600, gel_exponent=e, gel_anisotropy=g)` has
      `objects["gel"]["interior"]["phase"]["g"] == g` (and, for `rayleigh` where
      `g == 0.0`, that **no** `phase` key is emitted — `gel_medium` omits it).
- [ ] With `gel_sigma_s == 0.0` the built `SceneSpec` is unchanged by any value
      of `gel_anisotropy`: no `gel` object, integrator still `path`/`max_depth=8`,
      and `content_hash()` equal. This is what keeps p22-01/p22-02 reproducible.

## Files

- `src/celcam/film/negative.py` — add `FRESNEL_NORMAL_INCIDENCE_RETURN`,
  `ANTIHALATION_STATES`, `halation_spec_for_antihalation(state, base=None)`.
  Place them beside `HalationSpec`, not in a benchmark: the antihalation backing
  is a property of the film, and `docs/CONVENTIONS.md` already records what
  happened the last time a film constant (`pixel_size_um = 10.0`) was defined in
  a benchmark and copied outward.
- `src/celcam/benchmark/backlit_matte_sweep.py` —
  - `_scene()` gains keyword-only `gel_anisotropy: float = FORWARD_ANISOTROPY`
    (import it from `celcam.scene.gel`) and passes it to `gel_object`. Add a
    comment that exponent and anisotropy are a pair and must come from
    `gel_preset`, never be set independently.
  - `_print_rgb()` changes its `halation_scale: float` parameter to
    `halation: HalationSpec | None`. Update its single call site (line ~957) to
    `halation=_halation_spec(case.halation_scale)`. Behaviour-preserving.
- `tests/test_film.py`, `tests/test_gel.py`, `tests/test_backlit_matte_sweep.py`.

## Non-goals

- **No new `FilmStock` or profile** for a non-remjet stock, and no change to
  `film/stock.py`. The `"antihalation"` flag stays documentation-only metadata.
- Do not modify `shimmer_mixtures._halation_spec`. Its uniform scale is the right
  knob for its own axis and p20/p21/p22 records depend on it.
- Do not add a gel field to `PhysicalCase` or to `run_backlit_matte_sweep`, and
  do not change its case list, metrics schema or checks. p22-01 stays frozen.
- No new fixture in `celcam validate` and no new tolerance in the gated suite.

## Rules

- **Do not loosen a tolerance to make a check pass.** A tolerance is a physics
  claim. If your prediction and the renderer disagree, one of them is wrong —
  find out which, and say which in the commit message.
- Set any new tolerance from a **measured** convergence rate, and write the
  measurement into the comment beside it.
- Read `docs/CONVENTIONS.md` before writing a fixture. Several conventions here
  are counter-intuitive and were measured, not assumed.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising a physics decision.
