"""R7 sparkle A/B: refilm the sparkles render (no render) with and without a cross screen.

Variants per format (display_gamut=compress, the shot's seed so CRN grain is identical):
``sparkles_base``, ``sparkles_cross15`` and ``sparkles_cross50`` (4-point, 2 mm pitch, on
every T-light pass including ``sparkles``), ``sparkles_cross15_6pt`` (6-point, 15 um).
Each output directory holds only the print PNG and ``metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.shot.refilm import refilm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sprint/r7/filters"
T = "passes=headlight+windows+neon+sparkles"
VARIANTS: dict[str, dict] = {
    "sparkles_base": {},
    "sparkles_cross15": {"cross": [f"4pt:pitch_mm=2,groove_um=15,{T}"]},
    "sparkles_cross50": {"cross": [f"4pt:pitch_mm=2,groove_um=50,{T}"]},
    "sparkles_cross15_6pt": {"cross": [f"6pt:pitch_mm=2,groove_um=15,{T}"]},
}


def main() -> None:
    configure(DEFAULT_VARIANT, thread_count=env_thread_override())
    summary = {}
    for fmt in ("academy_35", "standard_16"):
        for name, kw in VARIANTS.items():
            out = OUT / f"{fmt}_{name}"
            refilm(
                ROOT / "runs/sprint/r7/sparkles" / fmt,
                {"compress": out},
                write_linear_exr=False,
                **kw,
            ).pop("_linear")
            meta = json.loads((out / "metrics.json").read_text())
            summary[f"{fmt}_{name}"] = {
                "print": str(out / "print_k75p.png"),
                "kernels": {
                    p: [
                        {k["kind"]: k["kernel_sum_per_layer"], "acc": k["accounting"]}
                        for k in c["kernels"]
                    ]
                    for p, cs in meta.get("front_filters", {}).items()
                    for c in cs
                },
            }
            print(fmt, name, flush=True)
    (OUT / "sparkles_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
