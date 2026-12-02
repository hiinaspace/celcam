# Review packet viewer

A single-page claude.ai Artifact used for owner review of sprint stills. Published as private artifact https://claude.ai/artifact/JNJ5Dhj79Hb8w53RNnjE2d (capabilities: db, user).

- index.html: the page. It provides hold-to-swap A/B, zoom/pan, owner crops, a calibration panel, and a questions sidebar where each question is bound to an A/B pair (manifest compare) with an inline swap view. There is a pixelmatch-style diff mode, redline comments, and agent flags.
- manifest.json: items, variants, crops (bbox), calibration, and questions with compare bindings. Image files are not in git; regenerate them with the assemble scripts from runs/sprint/.
- assemble_packet.py, add_r6.py: these built packet v1/v2 from runs/sprint/r3, r5 and r6. Their paths point at the orchestrator scratchpad; adapt them.
- odiff_like.py: the same diff as the page, as a CLI (numpy + PIL) for agent reviewers. The real odiff (nixpkgs#odiff 4.5.0) is also available.

DB collections: comments/<id>, snapshots/<id>, answers/<qid> (owner), model_answers/<qid> (agent-seeded, hidden until answered), and review_items/<id> (agent flags, approvable).
