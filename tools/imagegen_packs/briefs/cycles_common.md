You are auditioning cel-animation CYCLES for a physically modelled cel-animation camera simulator.
Use your image generation tool (the newest image model, which makes animation sprite sheets).
Rules for every sprite sheet:
- ONE image per sheet, landscape 1536x1024, a precise grid as stated (columns x rows), read
  left-to-right then top-to-bottom; every panel identical size; NO borders, gutters, labels, numbers.
- Background of every panel: pure flat MAGENTA #FF00FF, nothing else, unless the sheet says otherwise.
- Style: late-1980s / early-1990s Japanese TV anime cels: uniform thin dark ink lines, completely flat
  paint fills with one hard-edged shadow tone, no gradients, no airbrush, no glow, no motion blur, no
  speed lines unless asked. The subject stays the same size and position in the panel unless the
  motion itself moves it (a cycle is animated in place, as on a pegbar).
- Make each sheet in its OWN image-generation request (never two animations in one request).
- The motion must be animator-style: distinct poses/drawings with clear, readable change between
  frames (key poses and in-betweens), not the whole figure uniformly scaling or wobbling.
Save each sheet in ./out/ with the exact file name given. Then write ./out/manifest.json:
{"sheets": {"<file>": {"grid": [cols, rows], "loop": true|false, "prompt": "<exact prompt>"}}, "notes": "..."}
No code post-processing except copying/renaming and converting to PNG.
