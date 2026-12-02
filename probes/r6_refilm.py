"""R6 driver: re-run film/print from the R3 exposure EXRs with common-random-number grain.

Variants (all ``display_gamut=compress``; written to ``runs/sprint/r6/<hero>_<tag>/``):

* ``crn_white``     (i)   datasheet scatter, grain_structure=white,      print_mtf=none
* ``dyecloud_2383`` (ii)  datasheet scatter, grain_structure=dye_cloud,
  print_mtf=kodak_2383_datasheet
* ``modeldefault_crn_white`` (iii, academy_35 only) model_default scatter, white, none

(i) vs (iii) is the Q4 A/B redone without the grain confound.
"""

from __future__ import annotations

from pathlib import Path

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.shot.refilm import make_crops, refilm

ROOT = Path(__file__).resolve().parents[1]
R3 = ROOT / "runs/sprint/r3"
R6 = ROOT / "runs/sprint/r6"
HEROES = ("standard_16", "academy_35", "academy_35_hard_t")
DATASHEET = "kodak_5219_datasheet_fit"

VARIANTS: dict[str, dict[str, str]] = {
    "crn_white": {
        "scatter_profile": DATASHEET,
        "grain_structure": "white",
        "print_mtf": "none",
    },
    "dyecloud_2383": dict(
        scatter_profile=DATASHEET, grain_structure="dye_cloud", print_mtf="kodak_2383_datasheet"
    ),
    "modeldefault_crn_white": dict(
        scatter_profile="model_default", grain_structure="white", print_mtf="none"
    ),
}


def run(hero: str, tag: str) -> None:
    name = f"{hero}_{tag}"
    out = R6 / name
    v = VARIANTS[tag]
    res = refilm(
        R3 / hero,
        {"compress": out},
        scatter_profile=v["scatter_profile"],
        grain_structure=v["grain_structure"],
        print_mtf=v["print_mtf"],
    )
    res.pop("_linear")
    make_crops(out / "print_k75p.png", R6 / "crops", name)
    print(name, flush=True)


def main() -> None:
    configure(DEFAULT_VARIANT, thread_count=env_thread_override())
    for hero in HEROES:
        for tag in ("crn_white", "dyecloud_2383"):
            run(hero, tag)
    run("academy_35", "modeldefault_crn_white")


if __name__ == "__main__":
    main()
