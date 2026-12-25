#!/usr/bin/env bash
# build v3 shot, preview all 48 frames (CPU), then trace all 48 on the GPU (fast path), mp4s of both
set -e
R=~/code/cel-camera-sim/runs/monoeye
cd ~/code/cel-camera-sim
nix develop -c uv run --with pillow --with scikit-learn --with scikit-image python tools/imagegen_packs/dl/monoeye/monoeye_loop.py $R/r1 $R/roto/held_cel.png $R/roto/bg.png $R/shot_v3 tools/imagegen_packs/dl/monoeye/v3.json > $R/v3_build.log 2>&1
cd ~/code/cel-camera-sim-preview
for f in $(seq -w 0 47); do
  nix develop -c uv run celcam preview $R/shot_v3/monoeye_f$f.toml -o $R/prev3/f$f --width 1024 --no-plates >> $R/v3_prev.log 2>&1
done
mkdir -p $R/prev3_frames; for f in $(seq -w 0 47); do cp $R/prev3/f$f/print_k75p.png $R/prev3_frames/f$f.png; done
nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 3 -i $R/prev3_frames/f%02d.png -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_preview_v3.mp4"
echo PREVIEW_DONE
mkdir -p $R/shots; ln -sfn $R/shot_v3 $R/shots/monoeye
cd ~/code/cel-camera-sim
while pgrep -x monado-service >/dev/null; do sleep 60; done
DL_RUNS=$R DL_OUT=trace_v3 flock ${GPU_LOCK:-/tmp/gpu.lock} nix develop -c uv run python tools/imagegen_packs/dl/dl_driver.py monoeye monoeye 0 48 > $R/v3_trace.log 2>&1
mkdir -p $R/trace3_frames; for f in $(seq -w 0 47); do cp $R/trace_v3/monoeye/f$f/print_k75p.png $R/trace3_frames/f$f.png; done
nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 3 -i $R/trace3_frames/f%02d.png -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_trace_v3.mp4"
echo TRACE_DONE
