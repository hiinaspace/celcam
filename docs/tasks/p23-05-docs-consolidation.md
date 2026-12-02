# Task card: p23-05 — promote the findings, delete the cards

## Goal

`docs/` is 7480 lines across 59 task cards spanning p1 to p23. Most of it is
closed work whose durable content is trapped inside cards nobody will delete.
Cut it substantially, and — more importantly — establish the rule that stops it
growing back.

## The root cause, which is why a one-off cleanup would not hold

A task card is written as *instructions for work*, but it ends up being the only
place a *measured finding* is recorded. That makes the card undeletable: throwing
it away loses the physics. So cards accumulate, `grep` gets slower and noisier,
and — worse — superseded claims keep reading as authoritative.

The fix is a division of labour that already half exists in this repository:

- **Cards are ephemeral.** Instructions, acceptance checklists, file lists,
  non-goals, the Rules block. All of it is worthless once the work lands.
- **`docs/CONVENTIONS.md` is durable.** Measured numbers with the conditions
  they were measured under, counter-intuitive conventions, decisions and their
  rationale, and explicit invalidations.
- **The org tracker carries the narrative**, and **git carries everything.**

So: **when a card closes, promote its durable findings, then delete the card.**
A finding that lives only in a card is misfiled, and the correct response to
finding one is to move it, not to preserve the card around it.

## Actively misleading content, which is worse than clutter

Stale docs are a nuisance; wrong docs that read as authoritative are a hazard.
The known case, and the reason this card is not merely cosmetic:

`docs/tasks/p4-02-development-and-halation.md` carries a gel sweep whose numbers
describe a gel that **cannot physically exist**. `backlit_matte_sweep._scene`
called `gel_object()` without `anisotropy`, so every exponent silently took
`FORWARD_ANISOTROPY = 0.85`, building the `lambda^-4` plus `g=0.85` pairing that
`celcam.scene.gel`'s own docstring calls unphysical. Fixed in p22-04; the card
still reads as measurement. Correct or delete it, do not leave it standing.

Sweep for others of the same kind rather than assuming this is the only one.
Anything about halation strengths bounded by "4% at normal incidence" is in the
same category — that bound is wrong and p23-02 replaces it.

## The pass

1. Read each card. Decide: **open**, **closed with durable findings**, or
   **closed with nothing worth keeping**.
2. For the middle category, promote the finding to `CONVENTIONS.md` as a claim
   plus its measured number plus the conditions it holds under. **Summarise;
   do not paste.** `CONVENTIONS.md` is already 797 lines and the failure mode
   here is moving the clog rather than clearing it.
3. Delete every closed card.
4. Correct or delete every invalidated claim found along the way, and say in
   the commit message which ones and why they were wrong.
5. Record the promote-then-delete rule in `TEMPLATE.md` and `CLAUDE.md`, so the
   next card's author closes it correctly without being told.
6. Give `docs/tasks/DEFERRED.md` (221 lines) the same treatment: entries that
   have since been done, refuted or abandoned come out.

## Acceptance

There is no fixture for this, so the acceptance is a diff review plus:

- [ ] `docs/` line count is materially lower — state the before and after.
- [ ] Every deleted card's measured numbers appear either in `CONVENTIONS.md`
      or, deliberately, nowhere. **List the deliberate drops in the commit
      message.** This is the check that makes the deletion safe, and it is not
      optional: promote-then-delete, verified, never delete-then-hope.
- [ ] `grep -ri "4% at normal incidence" docs/` and the p4-02 gel numbers return
      nothing, or return an explicit invalidation.
- [ ] No open card is deleted. In flight at time of writing: **p23-01, p23-02,
      p23-04** — leave all three alone.
- [ ] `nix develop -c uv run celcam validate` and `pytest` unchanged. This card
      touches no code; if a number moves, something was wrong.

## Files

- `docs/tasks/*.md` — most of them, deleted
- `docs/tasks/DEFERRED.md` — pruned
- `docs/CONVENTIONS.md` — receives the promotions
- `docs/tasks/TEMPLATE.md`, `CLAUDE.md` — the promote-then-delete rule

## Non-goals

- **No code changes.** None. If the pass turns up a defect, write a card.
- No rewriting of git history. The whole safety argument rests on the history
  being intact.
- No touching `CHARTER.md`'s scope or the phase sequence.
- No deleting `docs/REFERENCES.md` entries for material still mirrored under
  `/work/mirrors/`.
- Do not "tidy" `CONVENTIONS.md` prose while promoting into it. Additions and
  deletions of superseded claims only — a rewrite would bury the diff that makes
  this reviewable.

## Rules

- **Do not loosen a tolerance to make a check pass.** Not applicable here, and
  that is itself a signal: if you find yourself editing a tolerance during a
  docs pass, stop.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising. "Is this finding
  still true?" is a physics question, not an editorial one — if a card's claim
  cannot be verified as still holding, promote it **with** that uncertainty
  stated rather than promoting it as settled or dropping it silently.
