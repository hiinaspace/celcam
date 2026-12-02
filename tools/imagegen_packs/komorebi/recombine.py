"""Re-mix the ダブラシ exposure without re-rendering: main = s * ((1-w) A + w B); refilm into out/<tag>/fNN/print.
usage: recombine.py w s tag a b"""
import hashlib, json, shutil, sys
from pathlib import Path
from celcam.cli import _setup
_setup("cuda_ad_spectral")
from celcam.imageio import SpectralImage, read_exr, write_exr
from celcam.shot.refilm import refilm
R = Path("runs/komorebi"); S = R / "shots/k"
w, s, tag, a, b = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
seq = json.loads((S / "loop.json").read_text())["shadow_drawing_per_frame"]
for f in range(a, b):
    A = R / f"out/A/f{f:02d}"; B = R / f"out/B/d{seq[f]}"; C = R / f"out/{tag}/f{f:02d}"
    if C.exists():
        shutil.rmtree(C)
    C.mkdir(parents=True)
    for p in A.iterdir():
        if p.is_file():
            shutil.copy(p, C / p.name)
    ea, eb = read_exr(A / "negative_exposure_main.exr"), read_exr(B / "negative_exposure_main.exr")
    write_exr(SpectralImage(s * ((1 - w) * ea.data + w * eb.data), ea.channels), C / "negative_exposure_main.exr")
    m = json.loads((C / "metrics.json").read_text())
    m["outputs"]["negative_exposure_plate_sha256"]["main"] = hashlib.sha256((C / "negative_exposure_main.exr").read_bytes()).hexdigest()
    m["outputs"]["dabrashi"] = {"w": w, "scale": s, "B": str(B)}
    (C / "metrics.json").write_text(json.dumps(m))
    refilm(C, {"clip": C / "print"})
    print("frame", f, flush=True)
