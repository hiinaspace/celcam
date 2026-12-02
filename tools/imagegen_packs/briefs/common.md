You are making one TEST SCENE PACK for a physically modelled cel-animation camera simulator.
Use your image generation tool. Every image is landscape 1536x1024. Style for all images:
late-1980s / early-1990s Japanese TV cel anime frame: hand-painted poster-colour background
painting (visible brush texture, painterly), characters as cels with uniform black ink lines,
completely FLAT paint fills with one hard-edged shadow tone (no gradients, no airbrush, no
glow painted on the cel), neutral colour balance (no warm/sepia cast), no text, no watermark,
no film grain, no bloom, no lens effects. Glows and lights must NOT be painted as soft halos:
the simulator adds those optically.

Produce these files in ./pack/ (copy from wherever the tool saves them; use these exact names):
1. finished.png  - the finished composited frame as it would look on screen (this one MAY show
   soft glow around the light sources, as a photographed frame would).
2. bg.png        - the SAME shot with every character/cel object removed: only the background
   painting, same framing, same perspective, same lighting, no glow halos. Generate it as an edit
   of finished.png so the framing matches.
3. cel_<name>.png - for each cel level listed in the scene: that object ALONE on a fully
   TRANSPARENT background (real alpha channel, not a checkerboard), in exactly the same position,
   size and pose as in finished.png, flat paint + ink lines, no glow. Generate each as an edit of
   finished.png asking to keep only that object and make everything else transparent.
4. tlight.png    - a transmitted-light mask: pure black everywhere, pure white ONLY on the small
   light-emitting shapes (light bulbs, neon tubes, lit windows, sparkle points) listed in the
   scene, in exactly the positions they occupy in finished.png. Hard edges, no glow, no grey.
5. Optionally shadow.png if the scene asks for it: a transparent image with a flat dark
   semi-transparent shadow shape only.

Then write ./pack/manifest.json:
{"scene": "<id>", "cels": ["cel_<name>.png", ...] (bottom to top), "tlight": {"<light name>": "<colour as hex>"},
 "prompts": {"finished": "...", "bg": "...", ...}  (the exact prompts you used), "notes": "anything that went wrong"}
Do not post-process images with code except copying/renaming and converting to PNG. Do not
generate anything not listed. If an image comes back without real transparency, retry once
asking explicitly for a transparent background, then record it in notes.
