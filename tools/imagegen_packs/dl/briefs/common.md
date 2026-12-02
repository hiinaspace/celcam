You are making one TEST SCENE PACK (stills only) for a physically modelled cel-animation camera simulator that
reproduces the late-1980s / early-1990s Japanese OVA "dangerous light" look: glowing lights made by TRANSMITTED
LIGHT (backlit second exposures through holes in black art), not painted glows.
Use your image generation tool; every image is landscape 1536x1024; each image in its OWN request (edits of
finished.png so the framing matches). Style: 1988-1992 OVA: hand-painted poster-colour backgrounds, cels with uniform
thin dark ink lines and flat paint with one hard-edged shadow tone; no text/logos/watermark (except where the scene
asks for fake display glyphs), no grain, no lens effects.
Files in ./pack/ (exact names):
1. finished.png - the finished frame (MAY show soft glow around lights, as a photographed frame would).
2. bg.png - the same shot with the cel objects removed and NO glow anywhere: lights painted as dull unlit shapes.
3. cel_<name>.png - each cel object alone on a fully TRANSPARENT background (real alpha), same position/size, no glow.
4. tlight.png - pure black except pure white ONLY on the light-emitting shapes listed, exactly where they are in
   finished.png; hard edges, no glow, no grey.
5. any extra mask the scene asks for, same convention (white on black).
Then ./pack/manifest.json: {"scene": "<id>", "cels": [...bottom to top], "tlight": {"<name>": "<hex colour>"},
"prompts": {...exact prompts...}, "notes": "anything that went wrong"}. No code post-processing except copy/rename/PNG.
