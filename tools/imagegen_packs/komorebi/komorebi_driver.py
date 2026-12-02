"""Render the komorebi loop with the shadow as a double exposure (ダブラシ / 半露光), then refilm.

  nix develop -c uv run python runs/komorebi/komorebi_driver.py a b [w]     # frames [a, b)
Per frame: pass A (no shadow cel; T-light passes) and pass B (black shadow cel, main plate only; one render per
shadow drawing, reused) -> main = (1-w) A_main + w B_main in a copy of A's run dir, plate hashes updated in
metrics.json, then refilm (same film chain, fresh grain from the frame's seed) into <frame>/print/.
"""
import hashlib, json, shutil, sys, time
from pathlib import Path
from celcam.cli import _setup

V = "cuda_ad_spectral"; _setup(V)
from celcam.imageio import SpectralImage, read_exr, write_exr  # noqa: E402
from celcam.shot.refilm import refilm  # noqa: E402
from celcam.shot.run import run_shot  # noqa: E402
from celcam.shot.spec import load_shot  # noqa: E402

R = Path("runs/komorebi"); S = R / "shots/k"; a, b = int(sys.argv[1]), int(sys.argv[2]); w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.55
seq = json.loads((S / "loop.json").read_text())["shadow_drawing_per_frame"]
def render(toml, od, **kw):
    if not (od / "metrics.json").exists():
        run_shot(load_shot(toml), od, width=1024, spp=2048, variant=V, cache_dir=R / "cache", **kw)
for f in range(a, b):
    t = time.time(); d = seq[f]
    A = R / f"out/A/f{f:02d}"; B = R / f"out/B/d{d}"; C = R / f"out/C/f{f:02d}"
    render(S / f"komorebi_A_f{f:02d}.toml", A)
    render(S / f"komorebi_B_d{d}.toml", B, diagnostics=False)
    if C.exists():
        shutil.rmtree(C)
    C.mkdir(parents=True)
    for p in A.iterdir():
        if p.is_file():
            shutil.copy(p, C / p.name)
    ea, eb = read_exr(A / "negative_exposure_main.exr"), read_exr(B / "negative_exposure_main.exr")
    write_exr(SpectralImage((1 - w) * ea.data + w * eb.data, ea.channels), C / "negative_exposure_main.exr")
    m = json.loads((C / "metrics.json").read_text())
    hs = m["outputs"]["negative_exposure_plate_sha256"]
    hs["main"] = hashlib.sha256((C / "negative_exposure_main.exr").read_bytes()).hexdigest()
    m["outputs"]["dabrashi"] = {"w": w, "B": str(B)}
    (C / "metrics.json").write_text(json.dumps(m))
    refilm(C, {"clip": C / "print"})
    print("frame", f, "drawing", d, round(time.time() - t), "s", flush=True)
