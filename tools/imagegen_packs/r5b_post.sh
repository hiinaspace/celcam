#!/usr/bin/env bash
# Fetch round-5 frames from the render machine ($RENDER_HOST, an ssh name), encode the clip, build review stills (reference GIF frame beside the render).
set -euo pipefail
cd "$(dirname "$0")/.."
R=r5b; V=${REVIEW_DIR:-$HOME/celcam-review}/cel-camera-sim-imagegen-packs-r5
mkdir -p $R/frames "$V"
for f in $(ssh ${RENDER_HOST:?} 'cd ~/code/cel-camera-sim/runs/imagegen-r5b/out/motion_frames && ls -d f*'); do
  [ -e $R/frames/$f.png ] || scp -q ${RENDER_HOST:?}:code/cel-camera-sim/runs/imagegen-r5b/out/motion_frames/$f/print/print_k75p.png $R/frames/$f.png
done
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%03d.png -vf "crop=iw:ih-mod(ih\,2)" -c:v libx264 -crf 16 -pix_fmt yuv420p $R/island_r5b.mp4
ffmpeg -loglevel error -y -stream_loop 2 -i $R/island_r5b.mp4 -c copy $R/island_r5b_x3.mp4
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%03d.png -vf scale=800:-2 -c:v libx264 -crf 30 -pix_fmt yuv420p "$V/island-r5b.mp4"
uv run --with pillow,numpy python - "$R" "$V" <<'PY'
import sys
from pathlib import Path
from PIL import Image
R, V = Path(sys.argv[1]), Path(sys.argv[2])
f0 = Image.open(R / "frames/f000.png").convert("RGB")
ref = Image.open("ref_gif/frames/f_001.png").convert("RGB"); ref = ref.resize((round(f0.height * ref.width / ref.height), f0.height), Image.Resampling.LANCZOS)
side = Image.new("RGB", (f0.width + ref.width, f0.height)); side.paste(f0, (0, 0)); side.paste(ref, (f0.width, 0))
side.resize((1600, round(1600 * side.height / side.width))).save(V / "island-r5b-vs-reference.webp", quality=82)
box = (560, 40, 900, 420)  # the glint patch
tiles = [Image.open(R / f"frames/f{i:03d}.png").convert("RGB").crop(box) for i in range(0, 16, 4)]
strip = Image.new("RGB", (340 * 4, 380))
for i, t in enumerate(tiles): strip.paste(t, (i * 340, 0))
strip.save(V / "island-r5b-glint-strip.webp", quality=85)
PY
ls -la "$V" $R/*.mp4
