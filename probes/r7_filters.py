"""R7 front-filter A/B: refilm (no render) the neon s=0.5 ladder rung with lens-front filters.

Variants per format, all ``display_gamut=compress`` and the shot's seed (so the CRN grain
field is identical in every variant and a difference is the filter alone):

* ``base``    no filters
* ``fog1``/``fog2``   Fog 1 / 2 on the lens, every exposure
* ``cross50``/``cross15``   4-point cross screen, 2 mm line pitch, groove 50 / 15 um, on
  the three T-light passes only
* ``neonx0.5``/``neonx1``/``neonx2``   neon exposure x0.5, x1, x2 (Academy only)

Written to ``runs/sprint/r7/filters/<format>_<variant>/``; ``summary.json`` lists the
kernel energy accounting of each filtered variant.
"""

from __future__ import annotations

import json
from pathlib import Path

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.shot.refilm import refilm

ROOT = Path(__file__).resolve().parents[1]
LADDER = ROOT / "runs/sprint/r7/ladder"
OUT = ROOT / "runs/sprint/r7/filters"
T_PASSES = "passes=headlight+windows+neon"


def variants(fmt: str) -> dict[str, dict]:
    v: dict[str, dict] = {
        "base": {},
        "fog1": {"fog": 1},
        "fog2": {"fog": 2},
        "cross50": {"cross": [f"4pt:pitch_mm=2,groove_um=50,{T_PASSES}"]},
        "cross15": {"cross": [f"4pt:pitch_mm=2,groove_um=15,{T_PASSES}"]},
    }
    if fmt == "academy_35":
        v |= {f"neonx{s:g}": {"pass_scales": {"neon": s}} for s in (0.5, 1.0, 2.0)}
    return v


def main() -> None:
    configure(DEFAULT_VARIANT, thread_count=env_thread_override())
    summary: dict[str, dict] = {}
    for fmt in ("academy_35", "standard_16"):
        src = LADDER / f"{fmt}_s0.5"
        for name, kw in variants(fmt).items():
            out = OUT / f"{fmt}_{name}"
            res = refilm(src, {"compress": out}, **kw)
            res.pop("_linear")
            meta = json.loads((out / "metrics.json").read_text())
            summary[f"{fmt}_{name}"] = {
                "print": str(out / "print_k75p.png"),
                "front_filters": {
                    plate: [
                        {
                            "filters": [f["kind"] for f in c["filters"]],
                            "kernel_sum_per_layer": [
                                k["kernel_sum_per_layer"] for k in c["kernels"]
                            ],
                            "accounting": [k["accounting"] for k in c["kernels"]],
                        }
                        for c in chains
                    ]
                    for plate, chains in meta["front_filters"].items()
                },
                "effective_exposure_ratio": meta["effective_exposure_ratio"],
            }
            print(fmt, name, flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
