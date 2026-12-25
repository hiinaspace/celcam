#!/usr/bin/env bash
# Run on the GPU machine from ~/code/cel-camera-sim. Renders each imagegen pack shot through celcam.
set -u
cd ~/code/cel-camera-sim
W=${W:-1024}; SPP=${SPP:-1024}
for s in "$@"; do
  echo "== $s $(date +%T)"
  flock ${GPU_LOCK:-/tmp/gpu.lock} nix develop -c uv run celcam shot runs/imagegen-r1/shots/$s/$s.toml \
    --out runs/imagegen-r1/out/$s --width $W --spp $SPP --variant cuda_ad_spectral > runs/imagegen-r1/out/$s.log 2>&1
  echo "exit $? $(date +%T)"; tail -n 3 runs/imagegen-r1/out/$s.log
done
