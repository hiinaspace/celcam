#!/usr/bin/env bash
# Fetch round-3 frames from the render machine ($RENDER_HOST, an ssh name), encode the clip (loops 3x for review), build stills for the queue.
set -euo pipefail
cd "$(dirname "$0")/.."
R=r3; V=${REVIEW_DIR:-$HOME/celcam-review}/cel-camera-sim-imagegen-packs-r3
mkdir -p $R/frames "$V"
for f in $(ssh ${RENDER_HOST:?} 'cd ~/code/cel-camera-sim/runs/imagegen-r3/out/motion_frames && ls -d f*'); do
  [ -e $R/frames/$f.png ] || scp -q ${RENDER_HOST:?}:code/cel-camera-sim/runs/imagegen-r3/out/motion_frames/$f/print/print_k75p.png $R/frames/$f.png
done
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%03d.png -vf "crop=iw:ih-mod(ih\,2)" -c:v libx264 -crf 16 -pix_fmt yuv420p $R/island_motion.mp4
ffmpeg -loglevel error -y -stream_loop 2 -i $R/island_motion.mp4 -c copy $R/island_motion_x3.mp4
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%03d.png -vf scale=800:-2 -c:v libx264 -crf 30 -pix_fmt yuv420p "$V/island-motion.mp4"
uv run --with pillow,numpy python - "$R" "$V" <<'EOF'
import sys
from pathlib import Path
from PIL import Image
R, V = Path(sys.argv[1]), Path(sys.argv[2])
fin = Image.open("island_house/pack/finished.png").convert("RGB")
cw = round(1024 * 4096 / 2986); x0 = (1536 - cw) // 2
f0 = Image.open(R / "frames/f000.png").convert("RGB")
ref = fin.crop((x0, 0, x0 + cw, 1024)).resize(f0.size, Image.Resampling.LANCZOS)
side = Image.new("RGB", (f0.width * 2, f0.height)); side.paste(ref, (0, 0)); side.paste(f0, (f0.width, 0))
side.resize((1600, round(1600 * f0.height / (2 * f0.width)))).save(V / "island-reference-vs-render.webp", quality=82)
# glint strip: the same lower-right sea patch over 8 consecutive frames (4 drawings), 2x nearest
box = (560, 430, 860, 680); tiles = [Image.open(R / f"frames/f{i:03d}.png").convert("RGB").crop(box) for i in range(0, 16, 2)]
strip = Image.new("RGB", (300 * 4, 250 * 2))
for i, t in enumerate(tiles): strip.paste(t, ((i % 4) * 300, (i // 4) * 250))
strip.save(V / "island-glint-strip.webp", quality=85)
# surf strip: island crop over one surf cycle (drawings 0,2,..,10 -> frames 0,4,..,20)
sb = (90, 160, 520, 590); st = [Image.open(R / f"frames/f{i:03d}.png").convert("RGB").crop(sb) for i in range(0, 24, 4)]
ss = Image.new("RGB", (430 * 3, 430 * 2))
for i, t in enumerate(st): ss.paste(t, ((i % 3) * 430, (i // 3) * 430))
ss.resize((1290 * 1000 // 1290, 860 * 1000 // 1290)).save(V / "island-surf-cycle.webp", quality=82)
EOF
ls -la "$V" $R/*.mp4
