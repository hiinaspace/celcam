"""R5 driver: re-run film/print from the R3 exposure EXRs for every R5 variant.

Each film chain is computed once per (hero, scatter profile, windows scale) and written
with both display mappings (``clip`` and ``compress``; the latter in ``*_compress``).
"""

from __future__ import annotations

import sys
from pathlib import Path

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.shot.refilm import make_crops, refilm

ROOT = Path(__file__).resolve().parents[1]
R3 = ROOT / "runs/sprint/r3"
R5 = ROOT / "runs/sprint/r5"
HEROES = ("standard_16", "academy_35", "academy_35_hard_t")
PROFILES = {"model_default": "model_default", "kodak_5219_datasheet_fit": "datasheet_mtf"}


def run(name: str, src: Path, profile: str, tag: str, scale: float = 1.0) -> None:
    base = f"{name}_{tag}" if tag else name
    outs = {"clip": R5 / base, "compress": R5 / f"{base}_compress"}
    res = refilm(
        src,
        outs,
        scatter_profile=profile,
        windows_scale=scale,
        grain_structure="white",
        print_mtf="none",
    )  # type: ignore[arg-type]
    res.pop("_linear")
    for gamut, d in outs.items():
        make_crops(
            d / "print_k75p.png",
            R5 / "crops",
            base + ("_compress" if gamut == "compress" else ""),
        )
    print(name, tag, profile, scale, flush=True)


def main() -> None:
    configure(DEFAULT_VARIANT, thread_count=env_thread_override())
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "heroes"):
        for hero in HEROES:
            for profile, tag in PROFILES.items():
                run(hero, R3 / hero, profile, tag)
    if which in ("all", "windows"):
        for scale in (0.5, 0.25):
            for profile, tag in PROFILES.items():
                tag = "" if profile == "kodak_5219_datasheet_fit" else tag
                run(f"academy_35_windows_x{scale:g}", R3 / "academy_35", profile, tag, scale)


if __name__ == "__main__":
    main()
