"""Render komorebi2: per frame pass A; per drawing passes B1, B2, B12 (main only); mix
main = s * (0.30 A + 0.25 B1 + 0.25 B2 + 0.20 B12), update the plate hash, refilm into out2/C/fNN/print.
  nix develop -c uv run python runs/komorebi/komorebi2_driver.py a b [s]"""
import hashlib, json, shutil, sys, time
from pathlib import Path
from celcam.cli import _setup
V = "cuda_ad_spectral"; _setup(V)
from celcam.imageio import SpectralImage, read_exr, write_exr  # noqa: E402
from celcam.shot.refilm import refilm  # noqa: E402
from celcam.shot.run import run_shot  # noqa: E402
from celcam.shot.spec import load_shot  # noqa: E402
R = Path("runs/komorebi"); S = R / "shots/k2"; O = R / "out2"
a, b = int(sys.argv[1]), int(sys.argv[2]); s = float(sys.argv[3]) if len(sys.argv) > 3 else 1.6
W = json.loads((S / "loop.json").read_text())["weights"]
def render(toml, od, **kw):
    if not (od / "metrics.json").exists():
        run_shot(load_shot(toml), od, width=1024, spp=2048, variant=V, cache_dir=R / "cache2", **kw)
for f in range(a, b):
    t = time.time(); d = f // 2
    A = O / f"A/f{f:02d}"; render(S / f"komorebi2_A_f{f:02d}.toml", A)
    Bs = {tag: O / f"{tag}/d{d:02d}" for tag in ("B1", "B2", "B12")}
    for tag, od in Bs.items():
        render(S / f"komorebi2_{tag}_d{d:02d}.toml", od, diagnostics=False)
    C = O / f"C/f{f:02d}"
    if C.exists():
        shutil.rmtree(C)
    C.mkdir(parents=True)
    for p in A.iterdir():
        if p.is_file():
            shutil.copy(p, C / p.name)
    ea = read_exr(A / "negative_exposure_main.exr")
    mix = W["A"] * ea.data
    for tag, od in Bs.items():
        mix = mix + W[tag] * read_exr(od / "negative_exposure_main.exr").data
    write_exr(SpectralImage(s * mix, ea.channels), C / "negative_exposure_main.exr")
    m = json.loads((C / "metrics.json").read_text())
    m["outputs"]["negative_exposure_plate_sha256"]["main"] = hashlib.sha256((C / "negative_exposure_main.exr").read_bytes()).hexdigest()
    m["outputs"]["dabrashi"] = {"weights": W, "scale": s}
    (C / "metrics.json").write_text(json.dumps(m))
    refilm(C, {"clip": C / "print"})
    print("frame", f, round(time.time() - t), "s", flush=True)
