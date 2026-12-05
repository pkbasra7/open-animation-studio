# Changelog

All notable changes to Open Animation Studio. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-04

### Added
- **Full animal cast** (`pipeline/lookdev/animals.py`, v1): a monkey, a golden lion, a white rabbit and a
  chubby bear.
  - They share the elephant's "clay" look: a chibi biped body made of metaballs, with face details
    ray-cast onto the surface.
- **Animal redesign v2** (`pipeline/lookdev/animals_v2.py`): each species has its own anatomy, so it can
  be recognised from its silhouette alone.
  - Monkey: tall and slim, with long arms and a spiral tail.
  - Lion: stocky, with a layered tuft mane and broad paws.
  - Rabbit: pear-shaped body, long hind feet and one flopped ear.
  - Bear: big belly and padded paws.
  - Each species also has its own head, eyes, mouth, nose, ears and limbs.
  - Fur is procedural shading (noise/voronoi bump, colour variation, soft rim light) rather than a hair
    system.
- **Procedural human children** (`pipeline/lookdev/humans.py`): a baby, a boy and a girl.
  - Each has a hand-placed skeleton, its own head shape, eye design, hair, clothing and prop.
  - Skin uses subsurface scattering and blush; clothing materials are patterned.
  - The first six-child design is kept in `pipeline/lookdev/archive/humans_v1_six_children.py`.
- **Children v3** (`characters_v3.py`, `characters_v3_dress.py`, `characters_v3_rig.py`), built on
  Blender Studio's CC0 Human Base Meshes instead of primitives.
  - Body shape: a per-vertex blend of the stylised male and female bodies, then a child
    re-proportioning warp (bigger head, shorter legs, chubby limbs) and childlike facial edits.
  - Clothes are cut from the body surface, so they follow the anatomy.
  - Hair: glossy curl clumps for the boy and baby; bangs and wavy pigtails for the girl.
  - Each child has face details and props.
  - Rig: a skeleton fitted to landmarks measured on the mesh, with automatic weights. Clothes take
    their weights from the body.
  - Bone names are consistent across all children, so poses and NLA actions can be reused.
- **Dance-stage environment "G"** in `environments.py`: the style-F jungle look with:
  - a short lawn, so feet stay visible;
  - an entrance path and a flower ring around the stage;
  - hibiscus bushes, palms and trees;
  - an HDRI-plus-backdrop sky and sun, fill and rim lights.
- **Group dance test** (`animate_group_test.py`): 10 s of the chorus with the whole animal cast.
  - Choreography: formations, per-character signature moves and interactions.
  - Staging: 8 beat-cut camera shots, balloons and falling confetti.
  - Includes a reusable biped rig for the animals.
- **Production layer** (`prod_common.py`) for rendering the full video scene by scene.
  - Frames use global numbering, so renders can be resumed; frames that already exist are skipped.
  - Mouth movement: a vocal-band envelope from the song, active only during sung lines, drives a
    `mouth_open` shape key on every character.
  - Shared helpers for beats, ambient motion, cameras, NLA clips and muxing with the original song.
- **First production scenes** (`produce_S01_S02.py`): the lead-in and intro shots, rendered to frames
  and muxed with the song into an approval clip.
- **Audio mastering** (`pipeline/master_audio.py`): a gentle FFmpeg chain that keeps timing
  sample-for-sample, so the timeline stays in sync.
  - Steps: noise reduction, a rumble filter, corrective EQ, a de-esser and light compression.
  - Loudness: normalised in two passes to −14 LUFS with a true peak of −1.5 dBTP.
  - Also writes an A/B comparison and spectrum images.
- **Preview renders** for every new cast member:
  - `render_group_preview.py`: the elephant and four animals.
  - `render_lineup_v2.py`: the v2 animals.
  - `render_kids_closeup.py`: the three children.
  - `render_lineup_11.py`: five animals and six v1 children.
- `scripts/fetch_assets.py --base-meshes`: downloads and safely extracts the Blender Studio Human Base
  Meshes bundle (CC0, about 50 MB). The v3 children need it.
- This changelog.

### Changed
- `pipeline/lookdev/environments.py`: `BUILDERS` now includes style `G`. Styles A, B, C and F are
  unchanged.
- `.gitignore` now also excludes:
  - downloaded base meshes;
  - private character reference sheets and scene plates (`assets/reference/`, `assets/scenes/`);
  - local Blender tooling (`tools/`).
- README, features, roadmap, credits and the licensing review now cover the new cast, the production
  layer and the mastering step.

### Not included
- Songs, lyrics, transcripts, timelines, character reference sheets, rendered frames and videos, and
  `.blend` files. These are private or too large, and `.gitignore` excludes them.

## [0.1.0] - initial open-source release
- Audio analysis, beat check, whisper.cpp lyric timing and alignment, and the timeline and storyboard
  generator.
- Procedural baby elephant (style presets A, B, C and F) and jungle environments A, B, C and F.
- Elephant rig, a beat-synced dance test with spring-based secondary motion, and the timeline-driven
  assembler.
