#!/usr/bin/env bash
# v6 mattes (m) and painted (p): build, preview all 96 frames, mp4s; then trace both on the GPU
set -e
R=~/code/cel-camera-sim/runs/monoeye; T=~/code/cel-camera-sim/tools/imagegen_packs/dl/monoeye
cd ~/code/cel-camera-sim
for v in m p; do
  roto=$R/roto2/held_flat_cel.png; [ $v = p ] && roto=$R/roto2/held_tones_cel.png
  rm -rf $R/shot_v6$v
  nix develop -c uv run --with pillow --with scikit-learn --with scikit-image python $T/monoeye_v6.py $R/r2 $roto $R/roto/bg.png $R/shot_v6$v $T/v6$v.json > $R/v6${v}_build.log 2>&1
done
cd ~/code/cel-camera-sim-preview
for v in m p; do
  rm -rf $R/prev6$v; mkdir -p $R/prev6${v}_frames
  for f in $(seq -w 0 95); do
    nix develop -c uv run celcam preview $R/shot_v6$v/monoeye_f$f.toml -o $R/prev6$v/f$f --width 1024 --no-plates >> $R/v6${v}_prev.log 2>&1
    cp $R/prev6$v/f$f/print_k75p.png $R/prev6${v}_frames/f$f.png
  done
  nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 2 -i $R/prev6${v}_frames/f%02d.png -vf scale=1024:748 -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_preview_v6$v.mp4"
done
echo PREVIEW_DONE
cd ~/code/cel-camera-sim
for v in p m; do
  mkdir -p $R/shots; ln -sfn $R/shot_v6$v $R/shots/monoeye
  while pgrep -x monado-service >/dev/null; do sleep 60; done
  DL_RUNS=$R DL_OUT=trace_v6$v flock ${GPU_LOCK:-/tmp/gpu.lock} nix develop -c uv run python tools/imagegen_packs/dl/dl_driver.py monoeye monoeye 0 96 > $R/v6${v}_trace.log 2>&1
  mkdir -p $R/trace6${v}_frames; for f in $(seq -w 0 95); do cp $R/trace_v6$v/monoeye/f$f/print_k75p.png $R/trace6${v}_frames/f$f.png; done
  nix-shell -p ffmpeg --run "ffmpeg -y -loglevel error -framerate 24 -stream_loop 2 -i $R/trace6${v}_frames/f%02d.png -vf scale=1024:748 -c:v libx264 -pix_fmt yuv420p -crf 18 $R/monoeye_trace_v6$v.mp4"
  echo TRACE_DONE_$v
done
