r"""Trace the reference shots with the production path and record where the time goes.

  CELCAM_RANK_SHOTS=DIR nix develop -c \
      uv run python tools/preview_rank/trace_refs.py OUT [--seeds 0,1] [--shots a,b]

DIR holds the shot files that shots.json names.

Every wall-clock second is attributed to a named stage by wrapping the functions run_shot
calls; "other" is what is left. Two seeds per shot give the tracer's own noise floor.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

VARIANT = "cuda_ad_spectral"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="0,1", help="comma-separated realisations")
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument("--shots", default="")
    ap.add_argument("--diagnostics", action="store_true")
    a = ap.parse_args()
    from celcam.cli import _setup

    _setup(VARIANT)
    import celcam.render as render_mod
    import celcam.shot.run as run
    from celcam.shot.spec import load_shot

    stage: dict[str, float] = {}
    depth = [0]

    def wrap(mod: object, name: str, label: str) -> None:
        fn = getattr(mod, name)

        def timed(*args, **kw):
            if depth[0] and label != "scene_build":
                return fn(*args, **kw)
            depth[0] += 1
            t = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                depth[0] -= 1
                stage[label] = stage.get(label, 0.0) + time.perf_counter() - t

        setattr(mod, name, timed)

    wrap(render_mod, "build", "scene_build")
    for name, label in {
        "load_assets": "load_assets",
        "main_scene": "derive_textures",
        "write_opacity_png": "derive_textures",
        "render_layers": "render_layers",
        "build_plate_filters": "lens_filters",
        "combine_plates": "lens_filters",
        "fit_k75p_neutral_proxy_500t_2383": "film_fits",
        "invert_profile_midscale_neutral": "film_fits",
        "write_exr": "write_exr",
        "write_png_rgba": "write_png",
        "sha256_file": "hashing",
        "gamut_report": "gamut_report",
        "git_provenance": "provenance",
        "environment_provenance": "provenance",
    }.items():
        wrap(run, name, label)
    np_save = run.np.save

    def save(*args, **kw):
        t = time.perf_counter()
        np_save(*args, **kw)
        stage["plate_cache_write"] = (
            stage.get("plate_cache_write", 0.0) + time.perf_counter() - t
        )

    setattr(run.np, "save", save)  # noqa: B010  (ty rejects a plain assignment)

    cfg = json.loads((Path(__file__).parent / "shots.json").read_text())
    root = Path(os.environ["CELCAM_RANK_SHOTS"]).expanduser()
    pick = [s for s in a.shots.split(",") if s] or list(cfg["shots"])
    log = a.out / "profile.json"
    rows = json.loads(log.read_text()) if log.exists() else []
    for seed_i in map(int, a.seeds.split(",")):
        for name in pick:
            loaded = load_shot(root / cfg["shots"][name]["toml"])
            seed = loaded.spec.seed + 1000 * seed_i
            od = a.out / f"seed{seed_i}" / name
            stage.clear()
            t = time.perf_counter()
            run.run_shot(
                loaded,
                od,
                width=1024,
                spp=a.spp,
                variant=VARIANT,
                seed=seed,
                diagnostics=a.diagnostics,
            )
            wall = time.perf_counter() - t
            timings = json.loads((od / "metrics.json").read_text())["timings_s"]
            s = dict(stage)
            s["film_chain"] = timings["film_chain"] - 0.0
            transport = sum(
                v for k, v in timings.items() if k not in ("film_chain", "total_wall")
            )
            s["transport"] = transport
            layers = s.pop("render_layers", 0.0)
            s["other"] = (
                wall
                - layers
                - sum(v for k, v in s.items() if k not in ("scene_build", "transport"))
            )
            s["readback"] = max(0.0, layers - transport - s.get("scene_build", 0.0))
            row = {
                "shot": name,
                "seed": seed_i,
                "wall": wall,
                "load1": os.getloadavg()[0],
                "passes": len(loaded.spec.t_passes),
                "stages": s,
            }
            rows.append(row)
            top = sorted(s.items(), key=lambda kv: -kv[1])[:7]
            print(
                f"{name:11s} s{seed_i} {wall:6.1f}s  "
                + "  ".join(f"{k} {v:.1f}" for k, v in top),
                flush=True,
            )
            log.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
