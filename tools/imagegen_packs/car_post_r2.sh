#!/usr/bin/env bash
# Fetch the car loop frames from the render machine ($RENDER_HOST, an ssh name), encode the 2 s loop (and x4 for review), build review stills.
set -euo pipefail
cd "$(dirname "$0")/.."
R=car_loop/render_r2; V=${REVIEW_DIR:-$HOME/celcam-review}/cel-camera-sim-car-loop
mkdir -p $R/frames "$V"
for f in $(seq -w 0 47); do
  [ -e $R/frames/f$f.png ] || scp -q ${RENDER_HOST:?}:code/cel-camera-sim/runs/imagegen-car-r2/out/f$f/print_k75p.png $R/frames/f$f.png
done
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%02d.png -vf "crop=iw:ih-mod(ih\,2)" -c:v libx264 -crf 16 -pix_fmt yuv420p $R/car_loop.mp4
ffmpeg -loglevel error -y -stream_loop 3 -i $R/car_loop.mp4 -c copy $R/car_loop_x4.mp4
ffmpeg -loglevel error -y -stream_loop 2 -framerate 24 -i $R/frames/f%02d.png -vf "scale=800:-2" -c:v libx264 -crf 30 -pix_fmt yuv420p "$V/r2-car-loop.mp4"
uv run --with pillow,numpy python - "$R" "$V" <<'PY'
import sys
from pathlib import Path
from PIL import Image
R, V = Path(sys.argv[1]), Path(sys.argv[2])
f0 = Image.open(R / "frames/f00.png").convert("RGB")
ref = Image.open("car2/pack/finished.png").convert("RGB"); cw = round(1024 * 4096 / 2986); x0 = (1536 - cw) // 2
ref = ref.crop((x0, 0, x0 + cw, 1024)).resize(f0.size, Image.Resampling.LANCZOS)
side = Image.new("RGB", (f0.width * 2, f0.height)); side.paste(ref, (0, 0)); side.paste(f0, (f0.width, 0))
side.resize((1600, round(1600 * side.height / side.width))).save(V / "r2-car-reference-vs-render.webp", quality=82)
f0.resize((1280, round(1280 * f0.height / f0.width)), Image.Resampling.LANCZOS).save(V / "r2-car-frame0.webp", quality=80)
box = (700, 150, 1024, 470)  # sun path glints
tiles = [Image.open(R / f"frames/f{i:02d}.png").convert("RGB").crop(box) for i in range(0, 8, 2)]
strip = Image.new("RGB", (324 * 4, 320))
for i, t in enumerate(tiles): strip.paste(t, (i * 324, 0))
strip.save(V / "r2-car-glints-4-frames.webp", quality=85)
box = (100, 380, 760, 560)  # wheels + guardrail
tiles = [Image.open(R / f"frames/f{i:02d}.png").convert("RGB").crop(box) for i in range(0, 8, 2)]
strip = Image.new("RGB", (660, 180 * 4))
for i, t in enumerate(tiles): strip.paste(t, (0, i * 180))
strip.save(V / "r2-car-wheels-rail-4-frames.webp", quality=85)
PY
ls -la "$V" $R/*.mp4
