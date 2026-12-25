# Imagegen test-scene packs, round 1 (2026-11-03)

Five scenes generated with Codex image generation (gpt-5.6-luna, ChatGPT Plus login): a finished
frame, then by editing it a background painting, cels with alpha, a transmitted-light mask and
(harbor_fog) a shadow cel. `rooftop_stars_try1` is the first rooftop attempt, whose decomposition
drifted; it is kept as a failure example.

The finished frame is a generated reference, not ground truth.

Here: per scene `manifest.json` (exact prompts), `check.json` (composite-back ΔE/SSIM; grades the
decomposition only), the celcam shot TOML plus `convert_stats.json`, and `sim_metrics.json`
(1024 px, 4096 spp, cuda_ad_spectral, night_street settings, untuned).

Images are not committed (about 130 MB on the laptop, plus 4096 x 2986 shot assets and EXRs on
the RTX 4090 desktop). Their sha256s are in `SHA256SUMS.laptop` (the laptop; paths relative to
`~/code/cel-camera-sim/out/imagegen-packs/`) and `SHA256SUMS.desktop` (the desktop; relative to
`~/code/cel-camera-sim/runs/imagegen-r1/`).

Tools: `tools/imagegen_packs/` (briefs, check_pack.py, to_shot.py, sheet.py, run_r1.sh). The Python
tools run with `uv run --no-project --with numpy,pillow,scikit-image,scikit-learn,scipy python -I`.
