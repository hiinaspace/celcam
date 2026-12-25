#!/usr/bin/env bash
# v8 painted: preview all 96 frames + mp4, then trace on the GPU (shot_v8p built by monoeye_v6.py with v8p.json)
set -e
R=~/code/cel-camera-sim/runs/monoeye; T=~/code/cel-camera-sim/tools/imagegen_packs/dl/monoeye
cd ~/code/cel-camera-sim
cd ~/code/cel-camera-sim-preview
for v in p; do
  rm -rf $R/prev8$v; mkdir -p $R/prev8${v}_frames
  for f in $(seq -w 0 95); do
    nix develop -c uv run celcam preview $R/shot_v8$v/monoeye_f$f.toml -o $R/prev8$v/f$f --width 1024 --no-plates >> $R/v8${v}_prev.log 2>&1
    cp $R/prev8$v/f$f/print_k75p.png $R/prev8${v}_frames/f$f.png
  done
  nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 2 -i $R/prev8${v}_frames/f%02d.png -vf scale=1024:748 -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_preview_v8$v.mp4"
done
echo PREVIEW_DONE
cd ~/code/cel-camera-sim
for v in p; do
  mkdir -p $R/shots; ln -sfn $R/shot_v8$v $R/shots/monoeye
  while pgrep -x monado-service >/dev/null; do sleep 60; done
  DL_RUNS=$R DL_OUT=trace_v8$v flock ${GPU_LOCK:-/tmp/gpu.lock} nix develop -c uv run python tools/imagegen_packs/dl/dl_driver.py monoeye monoeye 0 96 > $R/v8${v}_trace.log 2>&1
  mkdir -p $R/trace8${v}_frames; for f in $(seq -w 0 95); do cp $R/trace_v8$v/monoeye/f$f/print_k75p.png $R/trace8${v}_frames/f$f.png; done
  nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 2 -i $R/trace8${v}_frames/f%02d.png -vf scale=1024:748 -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_trace_v8$v.mp4"
  echo TRACE_DONE_$v
done
