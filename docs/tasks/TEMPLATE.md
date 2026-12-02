# Task card: <id> — <short title>

> Copy this file. One card = one unit of delegated work, sized so a single
> command decides whether it is done.

## Goal

One or two sentences. What should be true afterwards that is not true now.

## Physics / reference

What this is modelling and where the ground truth comes from — a published
prescription, a Kodak datasheet, an equation, a reference implementation. If
there is no ground truth, say so explicitly; that changes how the work is graded.

## Acceptance

The exact command, and what its output must show:

```
uv run celcam validate <fixture-name>
```

- [ ] New fixture `<name>` passes.
- [ ] The existing suite still passes: `uv run celcam validate`.
- [ ] `uv run pytest` passes.

## Files

- `src/celcam/<module>.py` — what changes
- `src/celcam/fixtures/<module>.py` — the fixture that grades it

## Non-goals

What *not* to build. Being explicit here is usually what keeps a card to one
unit of work.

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
