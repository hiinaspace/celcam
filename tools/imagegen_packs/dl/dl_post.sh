#!/usr/bin/env bash
# Fetch an audition loop's frames from the render machine ($RENDER_HOST, an ssh name) (out_fast), encode, measure the loop seam.  usage: dl_post.sh <shot>
set -euo pipefail
cd "$(dirname "$0")"; S=$1; R=renders/$S; mkdir -p $R/frames
for f in $(seq -w 0 47); do
  [ -e $R/frames/f$f.png ] || scp -q ${RENDER_HOST:?}:code/cel-camera-sim/runs/dl/${DL_OUT:-out_v2}/$S/f$f/print_k75p.png $R/frames/f$f.png
done
ffmpeg -loglevel error -y -framerate 24 -i $R/frames/f%02d.png -vf "crop=iw:ih-mod(ih\,2)" -c:v libx264 -crf 16 -pix_fmt yuv420p $R/$S.mp4
ffmpeg -loglevel error -y -stream_loop 2 -framerate 24 -i $R/frames/f%02d.png -vf "scale=800:-2" -c:v libx264 -crf 30 -pix_fmt yuv420p $R/${S}_review.mp4
uv run --with pillow,numpy,scipy python - $R <<'PY'
import sys, numpy as np
from PIL import Image
from scipy import ndimage
R = sys.argv[1]
F = [ndimage.gaussian_filter(np.asarray(Image.open(f"{R}/frames/f{i:02d}.png").convert("L")).astype(float), 4) for i in range(48)]
c = [np.abs(F[i + 1] - F[i]).mean() for i in range(47)]
print("frame-to-frame mean %.3f (min %.3f max %.3f); loop seam %.3f" % (np.mean(c), min(c), max(c), np.abs(F[0] - F[47]).mean()))
PY
ls -la $R/*.mp4 | awk '{print $5, $9}'
