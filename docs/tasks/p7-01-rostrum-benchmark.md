# Task card: p7-01 — standardized rostrum-camera benchmark

## Goal

Create one license-clean procedural target and one command that carries it from
scene transport through negative, print, and display, emitting machine-readable
metrics and a compact review sheet. The target is an instrument, not a “cel anime”
look preset.

## Evidence classes

- **Release gates:** analytic identities, structural presence, monotonic response,
  and stage-ordering checks. These may fail the command.
- **Diagnostics:** measured profiles, ratios, and stage deltas without a sourced
  target value. They are recorded but cannot fail a release.
- **Human review:** fine-line legibility, subtle halos, objectionable clipping,
  false contours, and whether the sheet makes stage attribution easy. S's
  close visual judgment is authoritative here; model vision is only broad triage.

## Acceptance

- [x] The target contains neutral/color patches, fine lines, hard apertures,
      overlap/depth cues, point sources, effects-matte patterns, and registration
      marks, with unit tests for their exact geometry.
- [x] `celcam rostrum` writes the target, scene exposure, negative, print, and
      comparison panels plus JSON metrics and a self-contained index under the
      external run root.
- [x] The same benchmark is registered as `f70_rostrum_suite`; numeric checks are
      separate from diagnostic and human-review annotations in its manifest.
- [x] Camera exposure retains the expected positive tone order after the optical
      print, halation moves energy beyond point-source cores, and the report names
      the existing physical depth/ghost gates rather than silently replacing them
      with painted imitations.

## Non-goals

- Historical-shot matching, multi-pass transmitted light, or temporal shimmer.
- Treating a generated/reference image or human preference as a numeric oracle.
- Combining every physical mechanism into one uninterpretable hero render.
