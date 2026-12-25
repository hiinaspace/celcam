# Mech shots: Blender layers + imagegen retrace → cel-camera loop

Recipe from the mono-eye dangerous-light shot (2026-11-06, final = v8 painted; S: "a really good shot").
Reuse it for further shots of the mech-vr game model.

## Pipeline

1. **One Blender scene, every layer from it** (`scene.py <config.json>`, EEVEE on the RTX 4090 desktop under
   `flock ${GPU_LOCK:-/tmp/gpu.lock}`, skip if `pgrep -x monado-service`).
   - Game-visible meshes only: `p3.godot.glb`, viewer_data defaults (P3 armour/weapons, L7 skirt), plus
     `head_frame__P3` (it carries the mono-eye). No blockout/ghost/package.
   - Moving parts become their own object by vertex group (`head_eye` faces split with bmesh), so the held
     drawing has no eye and the eye cel is rendered with everything else as **holdout**.
   - Passes: `held_flat` (flat paint), `held_ink` (Freestyle over white), per light of a **rig**
     (`rig_<name>.png`, each sun alone on white diffuse: top key, side key, back rim, front fill), and per
     moving-part drawing: `*_eye_flat`, `*_eye_ink`, `*_core` (emissive only → T-light mask), `*_light`
     (the part's own lights on white diffuse → thrown-light matte). `info.json` holds per-drawing pose,
     screen position and `cos_to_cam`.
   - Masks register to the cels by construction because they share scene and camera.
2. **Cheap look-dev before the cel camera** (`blendlook.py`): composite tone levels from the rig and the
   thrown light three ways (whole plate / graded / airbrush) and make side-by-side loops. S picks lighting,
   spill style and speed here (seconds per frame, no film chain).
3. **Imagegen retrace of the held drawing** (Codex `gpt-5.6-luna`, `codex exec ... < /dev/null`, Codex
   for imagegen only): an EDIT of a guide image on flat magenta, "retrace by hand, keep every silhouette at
   the same pixel position". Two guides: flat paint, or with the key/rim tones so the retrace redraws the
   shadow shapes as a painter would (the winner). Registration after retrace: silhouette IoU ~0.986, ink
   median 3 px from Blender at 4K.
4. **Shot builder** (`monoeye_v6.py <blender dir> <held png> <bg png> <out> <variant.json>`): keys
   magenta, splits ink/paint (drop ink islands < `ink_min_px` = retrace speckle), k-means paint, then per
   drawing paints the thrown light onto the held cel as **airbrush steps** (one orange ramp, value from the
   plate), **stencilled** to plates the light reaches, plus an out-of-focus colour light super. Moving part
   on 2s; cel levels re-register by ~1-2 4K px at each swap (platen jitter). Writes one TOML per frame.
5. **Preview** with `celcam preview` (the desktop's `~/code/cel-camera-sim-preview`, ~3.5 s/frame CPU), then
   **trace** with `dl_driver.py` (~13 s/frame GPU). Seeds < 4000. `run_v8.sh` does both + mp4s.

## What mattered (S's judgement, in order)

- Half-speed sweep (96 frames, 21 drawings on 2s) beat 48 frames: smaller steps, less "coarse".
- Airbrushed light beat whole-plate switching and graded bands; 2-tone toon on its own reads as a
  cel-shaded game material.
- Shadows painted by the retrace (period default per research) beat Blender shadow mattes as separate cels.
- Top key + cold back rim gives the form; the eye's light carries the drama.
- Dark exposure comes from darker paint, not under-exposure (less grain).
- Glint: pinhole T-light through the cross screen near the camera axis; flash keyed on angle from the axis
  (symmetric), weighted by how lit each plate is.

## Research

A private research report (mono-eye shots, 透過光 vs ヌリ for thrown light) and
a note on mattes (separate shadow cels / 半露出 / ブラシ overlay cels, line quality).
