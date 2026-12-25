"""Render the car loop frames (GPU machine, repo root, under the GPU flock). Each frame is its own shot (the pan
moves every frame), with its own grain seed in the TOML.
  nix develop -c uv run python runs/imagegen-car-r2/car_driver.py 0 48     # frames [a, b)
"""
import sys, time
from pathlib import Path
from celcam.cli import _setup

V = "cuda_ad_spectral"; _setup(V)
from celcam.shot.run import run_shot  # noqa: E402
from celcam.shot.spec import load_shot  # noqa: E402

R = Path("runs/imagegen-car-r2")
for f in range(int(sys.argv[1]), int(sys.argv[2])):
    od = R / f"out/f{f:02d}"
    if (od / "metrics.json").exists():
        continue
    t = time.time()
    run_shot(load_shot(R / f"shots/car_loop/car_loop_f{f:02d}.toml"), od, width=1024, spp=2048, variant=V, cache_dir=R / "cache")
    print("frame", f, round(time.time() - t), "s", flush=True)
