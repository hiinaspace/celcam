# Task card: p14-01 — end-to-end calibration audit

## Goal

Audit every calibration bridge in the modern 5219 -> 2383 rostrum chain before
changing exposure or look parameters. Explain repeated bright/washed review
results with stage-level evidence and produce a reviewed remediation order.

## Deliverables

- [x] `docs/CALIBRATION_AUDIT.md` classifies every integrated calibration claim,
      source, uncertainty, and permitted use.
- [x] A non-production command writes machine-readable probe results, a compact
      report, and fixed-transform -1/0/+1 K75P/D65 comparison panels.
- [x] The probe compares the current `log10 H=0.5` target, the bundled profile
      midscale negative, pinned spektrafilm's 0.184-neutral path, and Kodak's
      EI-500 operational reference without pretending they share units.
- [x] Camera, negative/process, printer/LAD, projector/scan and review-display
      controls remain separately named.
- [x] One authenticated Claude Opus 5 xhigh review verifies and challenges the
      evidence and roadmap; transport is checked from JSON metadata.
- [x] Review recommendations receive adopted/adapted/rejected dispositions and
      become ordered task cards. No production calibration constant changes.
- [x] CPU/CUDA fixtures, tests, Ruff and targeted ty remain green. Repository-wide
      ty retains 37 pre-existing diagnostics outside this card's files.

## Non-goals

No exposure retuning by eye, period-stock selection, animation-paint fitting,
paid-standard reconstruction, ECN-2 chemistry model, scanner/projector look,
or historical anime preset. Public-source gaps remain gaps.
