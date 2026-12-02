"""Render ``shots/night_street_sparkles.toml`` reusing the R3/R7 plates: only the sparkles
pass is rendered (at its own spp, ``pass_spp``), everything else comes from the plate cache
(``runs/sprint/r3/<format>/work/cache``).

``python probes/r7_sparkles.py <format> [--variant cuda_ad_spectral] [--sparkles-spp 1024]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import celcam.shot.run as shot_run
from celcam.determinism import configure, env_thread_override
from celcam.shot import load_shot

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("format")
    ap.add_argument("--variant", default="cuda_ad_spectral")
    ap.add_argument("--max-wavefront", type=int, default=4194304)
    ap.add_argument("--sparkles-spp", type=int, default=1024)
    args = ap.parse_args()
    shot_run.MAX_WAVEFRONT = args.max_wavefront
    configure(args.variant, thread_count=env_thread_override())
    loaded = load_shot(ROOT / "shots/night_street_sparkles.toml", format_override=args.format)
    out = ROOT / "runs/sprint/r7/sparkles" / args.format
    result = shot_run.run_shot(
        loaded,
        out,
        width=2048,
        spp=8192,
        variant=args.variant,
        seed=0,
        display_gamut="compress",
        cache_dir=ROOT / f"runs/sprint/r3/{args.format}/work/cache",
        pass_spp={"sparkles": args.sparkles_spp},
    )
    m = json.loads(result.metrics.read_text())
    print(json.dumps({"cache_hits": m["exposure"]["cache_hits"], "timings_s": m["timings_s"]}))


if __name__ == "__main__":
    main()
