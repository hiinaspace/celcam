"""R7 neon ladder: the night_street neon at strength s of its Academy-equivalent softening.

``python probes/r7_ladder.py <format> <s> [--variant V] [--max-wavefront N]`` writes a
derived shot TOML (neon ``defocus_frame`` and ``spread_frame`` both multiplied by ``s``;
everything else, including the main/headlight/windows passes, is the committed shot) and
renders it at 2048 px / 8192 spp / seed 0 into ``runs/sprint/r7/ladder/<format>_s<s>/``
with ``display_gamut=compress``, reusing the R3 plates through ``cache_dir``
(``runs/sprint/r3/<format>/work/cache``; the plate key ignores the output directory).
Prints the measured neon blur sigma next to the prediction
``hypot(blur_circle / 4, sheet_sigma)`` from ``celcam.shot.tframe``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import celcam.shot.run as shot_run
from celcam.determinism import configure, env_thread_override
from celcam.shot import load_shot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sprint/r7/ladder"
NEON_DEFOCUS_FRAME = 0.005529604917  # s = 1 (Academy-equivalent)
NEON_SPREAD_FRAME = 0.004700292053
TOML_S = 0.5  # night_street.toml declares the neon at s = 0.5 since 2026-10-21


def derived_toml(s: float) -> Path:
    text = (ROOT / "shots/night_street.toml").read_text()
    for old, new in (
        (
            f"defocus_frame = {NEON_DEFOCUS_FRAME * TOML_S:.10g}",
            f"defocus_frame = {NEON_DEFOCUS_FRAME * s:.10g}",
        ),
        (
            f"spread_frame = {NEON_SPREAD_FRAME * TOML_S:.10g}",
            f"spread_frame = {NEON_SPREAD_FRAME * s:.10g}",
        ),
    ):
        assert old in text, old
        text = text.replace(old, new)
    text = text.replace('"../assets/shots', f'"{ROOT}/assets/shots')
    assert "../assets" not in re.sub(r"#.*", "", text)
    path = OUT / "specs" / f"night_street_neon_s{s:g}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("format")
    ap.add_argument("s", type=float)
    ap.add_argument("--variant", default="llvm_ad_spectral")
    ap.add_argument("--max-wavefront", type=int, default=None)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--spp", type=int, default=8192)
    args = ap.parse_args()
    if args.max_wavefront:
        shot_run.MAX_WAVEFRONT = args.max_wavefront
    configure(args.variant, thread_count=env_thread_override())
    loaded = load_shot(derived_toml(args.s), format_override=args.format)
    out = OUT / f"{args.format}_s{args.s:g}"
    result = shot_run.run_shot(
        loaded,
        out,
        width=args.width,
        spp=args.spp,
        variant=args.variant,
        seed=0,
        display_gamut="compress",
        cache_dir=ROOT / f"runs/sprint/r3/{args.format}/work/cache",
    )
    m = json.loads(result.metrics.read_text())
    neon = next(p for p in m["exposure"]["passes"] if p["name"] == "neon")
    pitch = m["render"]["film_pitch_um"]
    pred_um = math.hypot(
        neon["resolved_blur_diameter_um"] / 4.0, neon["predicted_sheet_sigma_um"]
    )
    summary = {
        "format": args.format,
        "s": args.s,
        "print": str(result.print_png),
        "pitch_um": pitch,
        "gate_width_mm": neon["gate_width_mm"],
        "resolved_defocus_mm": neon["resolved_defocus_mm"],
        "resolved_diffusion_alpha": neon["resolved_diffusion_alpha"],
        "measured_sigma_px": neon["measured_blur_sigma_px"],
        "measured_sigma_frac": neon["measured_blur_sigma_px"]
        * pitch
        / (neon["gate_width_mm"] * 1e3),
        "predicted_sigma_px": pred_um / pitch,
        "predicted_sigma_frac": pred_um / (neon["gate_width_mm"] * 1e3),
        "cache_hits": m["exposure"]["cache_hits"],
        "variant": args.variant,
        "timings_s": m["timings_s"],
    }
    (out / "ladder.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
