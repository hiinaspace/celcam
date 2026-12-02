# Task card: p5-03 — complete photographic chain

## Goal

Run one spectral scene through camera exposure, negative development, optical
printing, 2383 development, and display with independently controllable stages.

## Physics / reference

Tone reversal must emerge from negative transmission and increasing print H-D
curves: more scene exposure makes the negative darker, reducing print exposure
and leaving the positive brighter.

## Acceptance

```
uv run celcam validate f61_negative_print_chain
uv run celcam validate
```

- [x] Negative-only and negative→print tone order differ as predicted.
- [x] Printer intensity changes developed print density.
- [x] Printer SPD changes print-layer balance before development.

## Non-goals

No assertion that default output is aesthetically matched to a release print;
the gate covers physical coupling and independently controllable semantics.
