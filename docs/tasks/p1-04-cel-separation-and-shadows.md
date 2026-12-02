# Task card: p1-04 — separated cel layers and physically generated shadows

Charter Phase 1: *"Add multiple separated cels and verify physically generated cel
shadows."* This card carries the **Phase 1 gate** itself — that no compositor
operation is needed for cel shadows.

Depends on `p1-03` (textured planes) and `p1-02` (a carrier that transmits, so a
"shadow" is a real partial occlusion rather than a silhouette).

## Goal

Stack several cel planes at finite Z separations and show that shadow offset and
penumbra softness match closed-form geometry — because they emerge from transport,
not from any shadow primitive.

## Physics / reference

Pure similar-triangles geometry, which is why this is a good analytic fixture.

For an area light of half-width `a`, at distance `L` from an occluding edge, with
occluder-to-receiver separation `s`:

```
penumbra half-width on receiver   p = a · s / L
```

and for a light whose direction makes angle `θ` with the layer normal, the shadow
of an edge is displaced along the receiver by

```
offset                            d = s · tan θ
```

Both are exact for a planar occluder parallel to a planar receiver, which is
exactly the cel-stack geometry. Note the two predictions are *independent knobs*:
`p` responds to source size and `s`, `d` responds to `θ` and `s`. Sweeping them
separately is what makes a failure diagnosable.

Sanity limit worth asserting: as `a → 0` the penumbra must collapse toward a hard
edge, recovering the point-light case.

### The measurement definition (supervisor, amended 2026-08-12)

Do **not** use a bare 10%–90% width. Derive the profile shape first, because it
sets a factor the tolerance would otherwise silently absorb.

Receiver plane at `z=0`, occluding half-plane edge at `x=0, z=s` (occluder
occupies `x<0`), uniform rectangular source spanning `x∈[-a,a]` at `z=s+L`. A
source point `x_s` is visible from receiver point `x` iff the connecting ray
clears the edge:

```
x_p = x + (x_s - x)·s/(s+L) > 0   ⟺   x_s > -x·L/s
```

so the visible fraction of the source is

```
f(x) = (a + x·L/s) / (2a)        for |x| ≤ a·s/L,  clamped to [0,1]
```

— **linear** in `x`, with the transition spanning exactly `x ∈ [-p, +p]`,
`p = a·s/L`. Full geometric penumbra width is therefore `W = 2p = 2a·s/L`.

Linearity in *visible fraction* becomes linearity in *irradiance* only because
the `cos·cos/r²` kernel is near-constant across a source with `a ≪ L`; the
residual curvature is `O((a/L)²)`. So:

- **Penumbra width `W`**: least-squares fit a line to the illumination profile
  over its 20%–80% region, extrapolate to the 0% and 100% levels, and take the
  separation of those crossings. Predict `W = 2a·s/L` with no shape factor.
- **Offset `d`**: the 50%-illumination crossing. Exact for a symmetric ramp
  whatever its shape, so it stays valid even if linearity degrades.
- **Assert the shape, don't assume it**: report max deviation of the profile
  from the fitted line across the 20%–80% window, and bound it. This is what
  makes a width disagreement diagnosable — a failed linearity check says the
  kernel assumption broke, a failed width check with linearity intact says the
  geometry is wrong. Choose `a/L` small enough that the predicted `O((a/L)²)`
  curvature sits under the bound, and record the chosen ratio.
- The emitter must be a **rectangle with edges parallel to the occluding edge**,
  and the profile sampled along `x` at the source's center in `y`, or the
  finite `y` extent tilts the ramp.
- The `a → 0` limit is bounded below by the pixel pitch and reconstruction
  filter width. State that floor and assert collapse only down to it; an
  unqualified "collapses to a hard edge" is not testable.

## Acceptance

```
uv run celcam validate f33_cel_separation
```

- [x] **Penumbra sweep.** Across at least three separations `s`, the measured
      full penumbra width matches `W = 2a·s/L` within a measured tolerance. Fit
      the contiguous 20%–80% ramp, extrapolate it to its 0%/100% crossings, and
      compare their separation; do not substitute a bare threshold width.
- [x] **Offset sweep.** Across at least three separations, measured shadow
      displacement matches `s·tan θ` within a measured tolerance.
- [x] **Penumbra scales with source size** at fixed `s`, matching
      `W = 2a·s/L`, and collapses to the measured pixel/box-filter floor as
      `a → 0`.
- [x] **The gate, stated as a test:** the scene contains no shadow-specific
      construct — no shadow catcher, no manually darkened region, no compositing
      step. Assert this structurally if you can (e.g. the scene dict contains only
      geometry, BSDFs and emitters) and state it in the fixture docstring.
- [x] Full suite green: `uv run celcam validate` and `uv run pytest`.

## Files

- `src/celcam/scene/cel_stack.py` — N planes at given Z separations, one builder
- `src/celcam/fixtures/scene.py` — **new file** (settled: `spectral.py` is at 816
  lines, well past the ~400 threshold)
- `docs/CONVENTIONS.md` — the penumbra measurement definition, since later phases
  will reuse it

## Non-goals

- Diffusion sheets (`p1-06`).
- Inter-layer *reflections* (light bouncing between cels). Real and interesting,
  but it needs its own card and its own analytic prediction; `max_depth` should be
  set so this fixture measures only direct occlusion, and the docstring should say
  so explicitly.
- Newton's rings / thin-film interference between contacting cels. Out of scope
  for Phase 1; it is a wave-optics effect and this is a ray transport model.
- Animation timing, held cels, pegbars.

## Rules

See `TEMPLATE.md`. The measurement definition is the load-bearing part here: a
penumbra "width" tolerance without a stated width definition is not a physics
claim. Do not tune the definition until the numbers agree — choose it first, on
geometric grounds, then measure.
