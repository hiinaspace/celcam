# cel-camera-sim

Physically modeled cel-animation photography: spectral transport through scene,
compound lens, and film. Read `CHARTER.md` first — it carries the scope, the
design principles, the phased implementation sequence and the validation plan.
Then read `docs/CONVENTIONS.md`, which carries the units, coordinate frames and
spectral-band conventions; several of them are counter-intuitive and were
measured rather than assumed.

- **Live project tracker**: the owner's private tracker note (State / Next /
  Log), not in this repo. Prefer it over this repo's history for "where is this", and record
  meaningful progress there with the `/checkpoint` skill.
- **Current phase**: `p23`. `p22-06` ran the gel and de-remjet halation on the
  Bad Apple petal frames; both hypotheses closed (H1 refuted, H2 invalidated by
  a furnace-reflection artifact) and the run exposed two model defects. Open
  cards: `p23-01` gel on a synthetic target (transmitted-only, carries the LSI
  test that decides whether the gel can be precomputed), `p23-02` add the
  total-internal-reflection annulus to `apply_halation`, `p23-04` one declared
  film format with a derived pitch. `p23-03`, the halation look study, is
  written only after `p23-02` lands.
- **Source material is a subject, not a reference.** Bad Apple is a demoscene
  test target that behaves like a matte — not cel animation, not a photographic
  reference. It cannot adjudicate an aesthetic question, and its 1080p upload is
  a synthesised upscale. Both are measured and written up in
  `docs/CONVENTIONS.md` under "Source animations are subjects, not references";
  read it before proposing to switch sources or to sharpen the matte.
- **Printer claim**: the current TH-KG3/CMY solve is an internal K75P-neutral
  proxy, not Status-A/APD measurement or full Kodak LAD conformance.
- **Substrate**: Mitsuba 3.9.1 + Dr.Jit 1.5, pinned. This NixOS workstation has
  an RTX 4090; use `cuda_ad_spectral` for production review renders and retain
  `llvm_ad_spectral` as the CPU release gate.
- **Local reference material**: `docs/REFERENCES.md`. Mitsuba/rgb2spec source at
  the pinned version and several papers are cloned under `/work/mirrors/`. Consult
  the source before assuming a convention — that is how the counter-intuitive ones
  in `docs/CONVENTIONS.md` were settled.
- **Python**: uv, with ruff format/lint and ty typecheck as pre-commit hooks.

## The gate

```sh
uv run celcam validate      # every fixture, numeric pass/fail, ~25s on the dev container
uv run pytest               # unit tests + the same fixtures
uv run celcam doctor        # environment check; run this first if anything is odd
uv run celcam rostrum       # chart, JSON metrics, and human-review sheet
uv run celcam dangerous-light  # multi-pass transmitted-light exposure ladder
uv run celcam water-shimmer    # temporal frame strip and local player
uv run celcam ordinary-rostrum --variant cuda_ad_spectral
```

`celcam validate` is the acceptance command for essentially all work here. It
prints a per-fixture table with a `worst` column showing how close each fixture
came to its tolerance, and writes a full manifest per run to `/work/cel-runs/`.

**If renders are mysteriously slow, run `celcam doctor`.** Dr.Jit dlopens
libLLVM at runtime; without it Mitsuba silently falls back to a path ~100×
slower while still reporting `llvm_ad_spectral` as active. The durable fix is
`llvm-19` in `/work/.bootstrap/apt-extra.txt` (this container's rootfs is
ephemeral; a plain `apt install` does not survive a pod restart).

## Working rules

**Never loosen a tolerance to make a check pass.** A tolerance is a physics
claim — "this prediction holds this closely, and the residual has this cause".
If a prediction and the renderer disagree, one of them is wrong; find out which.
Changing a tolerance requires its justification in the commit message. This is
the single easiest way to destroy the value of the harness, and it is invisible
in a green test run.

Set new tolerances from a **measured** convergence rate, and record the
measurement in a comment beside the tolerance. Do not fit a bound to whatever
the current seed happened to produce.

Prefer analytic fixtures over golden images. A closed-form check says *what* is
wrong; a golden only says *something* changed. Bless a golden (`celcam bless`)
only when you can say why the new image is correct.

Render outputs belong in `/work/cel-runs/`, never inside the working tree — the
remote-control server spawns a git worktree per session and anything written
inside it dies with the session.

## Delegation

Work is decomposed into task cards under `docs/tasks/` (see `TEMPLATE.md`). The
division of labour:

- **Supervisor (opus)**: writes cards, owns physics and architecture decisions,
  owns tolerances, reviews diffs, blesses goldens.
- **Implementer (sonnet subagent)**: takes one card, implements it directly,
  does not sub-delegate, and reports the acceptance command's **actual output**
  verbatim rather than paraphrasing it.

If you are an implementer and hit a physics or design question the card does not
answer, surface it upward instead of improvising — a plausible-looking wrong
physical assumption is exactly what this harness exists to prevent, and it is
cheap to ask.

If you are running headless (`claude -p`), run long commands in the **foreground**
and wait. Backgrounding work and ending the turn orphans it; the notification can
never arrive. The whole fixture suite takes about a second, so this is rarely a
real constraint.
