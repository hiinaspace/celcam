"""Render dangerous-light audition frames. usage: dl_driver.py <shot> <prefix> a b [spp]"""
import sys, time
from pathlib import Path
from celcam.cli import _setup
V = "cuda_ad_spectral"; _setup(V)
from celcam.shot.run import run_shot  # noqa: E402
from celcam.shot.spec import load_shot  # noqa: E402
import os; R = Path(os.environ.get("DL_RUNS", "runs/dl")); shot, pre, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); spp = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
for f in range(a, b):
    od = R / os.environ.get("DL_OUT", "out") / shot / f"f{f:02d}"
    if (od / "metrics.json").exists():
        continue
    t = time.time()
    run_shot(load_shot(R / f"shots/{shot}/{pre}_f{f:02d}.toml"), od, width=1024, spp=spp, variant=V, cache_dir=R / f"cache_{shot}")
    print(shot, "frame", f, round(time.time() - t), "s", flush=True)
