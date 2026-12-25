"""Round-5 renders in one process (GPU machine, repo root, under the GPU flock).

  nix develop -c uv run python runs/imagegen-r5b/r3_driver.py still              # island_house hold, 1024 px 4096 spp
  nix develop -c uv run python runs/imagegen-r5b/r3_driver.py motion 48          # one render per drawing, 2048 spp
  nix develop -c uv run python runs/imagegen-r5b/r3_driver.py frames 48          # 2 frames/drawing, own grain seed each
"""
import json, os, sys, time
from pathlib import Path
from celcam.cli import _setup

V = "cuda_ad_spectral"; _setup(V)
from celcam.shot.refilm import refilm  # noqa: E402
from celcam.shot.run import run_shot  # noqa: E402
from celcam.shot.spec import load_shot  # noqa: E402

R = Path("runs/imagegen-r5b"); mode = sys.argv[1]
if mode == "still":
    t = time.time()
    run_shot(load_shot(R / "shots/island_house/island_house.toml"), R / "out/island_house", width=1024, spp=4096, variant=V, cache_dir=R / "cache")
    print("still", round(time.time() - t), "s", flush=True)
elif mode == "motion":
    for d in range(int(sys.argv[2])):
        od = R / f"out/motion/d{d:02d}"
        if (od / "metrics.json").exists():
            continue
        t = time.time()
        run_shot(load_shot(R / f"shots/island_r5b_motion/island_r5b_motion_d{d:02d}.toml"), od, width=1024, spp=2048, variant=V, cache_dir=R / "cache_motion")
        print("drawing", d, round(time.time() - t), "s", flush=True)
elif mode == "frames":
    for f in range(2 * int(sys.argv[2])):
        src = R / f"out/motion/d{f // 2:02d}"; fd = R / f"out/motion_frames/f{f:03d}"; fd.mkdir(parents=True, exist_ok=True)
        for p in [*src.glob("negative_exposure_*.exr"), src / "print_k75p.png"]:
            if not (fd / p.name).exists():
                os.symlink(p.resolve(), fd / p.name)
        m = json.loads((src / "metrics.json").read_text()); m["render"]["seed"] = 1000 + f
        (fd / "metrics.json").write_text(json.dumps(m))
        refilm(fd, {"clip": fd / "print"})
        print("frame", f, flush=True)
