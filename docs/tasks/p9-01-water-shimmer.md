# Task card: p9-01 — temporal transmitted-light water shimmer

## Goal

Test one explicitly labelled hypothesis for the historically documented
“shimmering-sea transmitted light” operation: translate a sparse perforated/streak
matte beneath a moving wave-glass proxy (bump-mapped rough dielectric), accumulate
each frame through the same film/print chain, and measure temporal behavior without
using video-model judgment.

## Acceptance

- [x] Procedural mattes are deterministic, sparse, and translate by a declared
      displacement; they are a test hypothesis, not a claim about one studio rig.
- [x] Each frame is a separately rendered spectral exposure through explicit
      rough-dielectric geometry and is recorded in the report.
- [x] Cross-correlation recovers the direction of motion, adjacent frames change,
      translation-compensated brightness/state metrics detect finite highlight
      lifetimes, sparkle density remains bounded, and all film/print outputs are finite.
- [x] `celcam water-shimmer` writes source/effect frame strips, metrics, and a
      human-review list; `f72_water_shimmer` contains only objective gates.

## Human review

Judge whether the sequence implies one coherent moving surface rather than noise,
whether sparkles survive the photographic chain without becoming blobs, and
whether highlight brightness/lifetime changes beyond simple translation without a
mechanically repetitive cadence. Phase 10 calibrated the print endpoint, but this
isolated light-only plate still lacks the ordinary artwork exposure needed to judge
final contrast; judge its optical mechanism primarily in the physical-exposure view.
This is a review gate, not a numeric tolerance and not delegated to current
video-language models.
