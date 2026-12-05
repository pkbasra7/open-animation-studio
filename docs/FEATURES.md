# Implemented features

## Audio and timing (`pipeline/`)
- **Beat tracking**: onset envelope from a mel spectrogram, tempo from autocorrelation, and a
  dynamic-programming beat tracker (after Ellis 2007). Downbeat phase is chosen from low-frequency energy.
- **Structure**: beat-synchronous self-similarity with a checkerboard novelty kernel finds section boundaries.
- **Beat check**: the song is rendered with click tracks so you can verify the beat grid by ear.
- **Lyric timing**: whisper.cpp with DTW token timestamps gives word-level timing. A monotonic
  dynamic-programming alignment matches the lyrics file to the transcript with per-line confidence.
  Lines it isn't sure of are flagged for manual review.
- **Corrections file**: hand fixes, sung repeats and ad-libs are stored separately and reapplied on every rebuild.
- **Timeline**: sections, a beat grid, lyric lines, word-level choreography cues (stomp, hop, clap, spin
  and so on), and scenes and shots anchored to lyric lines. Cuts snap to beats.
- **Storyboard**: a generated Markdown storyboard with cast, structure, shots and the timings to verify.
- **Mastering** (`master_audio.py`): headroom, FFT noise reduction, rumble filter, corrective EQ,
  de-esser and 2:1 glue compression, then two-pass EBU R128 normalisation (−14 LUFS, true peak −1.5 dBTP).
  Timing is preserved sample-for-sample. It writes A/B clips, spectrum images and a JSON report.
- **Assembly**: checks every scene clip's size, frame rate and frame count against the timeline; the
  original AAC audio is stream-copied rather than re-encoded.

## Look development (`pipeline/lookdev/`)
- **MeshBuilder**: vectorised instancing that merges tens of thousands of blades, leaves and petals into one mesh.
- **Organic templates**: leaves (banana, heart, oval, round), petals, fern and palm fronds, grass blades,
  path tubes, and metaball "clay" blobs.
- **Materials**: attribute-driven colour variation, procedural leaf veins, gradient materials, and
  distance-based aerial haze (a shader-level alternative to world volumes).
- **World**: the HDRI lights the scene while the camera sees a painted gradient sky.
- **Elephant**: one continuous body made from metaballs, with details ray-cast onto the surface
  (procedural irises, catchlights, lash lines, brows, a boolean-cut smile with tongue, wavy cupped ears
  with pink insides, toenails, hair tuft and tail). Style presets change only the materials.
- **Environments**: A (preschool meadow), B (cinematic lotus pond), C (toy diorama), F (final, A + B),
  G (dance stage).
  - The stage has a short lawn so feet stay visible, an entrance path and a flower ring.
  - It is framed by hibiscus bushes, palms and puffy trees.
  - Lighting: an HDRI with a painted backdrop, plus sun, fill and rim lights.
- **Animals v1** (`animals.py`): a monkey, lion, rabbit and bear, built on one chibi biped (metaball body,
  separate arms for clapping) plus species parts. Face details are ray-cast like the elephant's.
- **Animals v2** (`animals_v2.py`): each species has its own body plan, head, eyes, mouth, nose, ears and
  limbs, so it reads from its silhouette alone. Fur is lightweight procedural shading (noise/voronoi
  bump, colour variation, soft rim), with no hair systems.
- **Children** (`humans.py`): a baby, boy and girl.
  - Each has a hand-placed skeleton, its own head shape, eyes, hair, clothing and prop.
  - Skin uses subsurface scattering and blush; clothes have patterned materials.
- **Children v3** (`characters_v3*.py`), built on Blender Studio's CC0 Human Base Meshes:
  - The male and female stylised bodies are blended per vertex, then warped to child proportions
    (big head, short legs, chubby limbs), with childlike facial edits and subdivision.
  - Clothes are cut from the body's own surface. Hair is curl clumps or bangs with wavy pigtails.
  - Rig: a skeleton fitted to measured landmarks, with heat weights; clothes receive weights by data
    transfer.
  - Bone names are consistent across the children, ready for retargeting.
- **Compositor bloom**; render settings are read from `timeline.json`.

## Animation
- **Rig**: a procedural armature (body, head, five-bone trunk, four legs, tail) with computed smooth skin
  weights. Eyes, ears and brows sit on offset empties so they can blink, flap and lift.
- **Dance**: ground targets for each foot (independent lifts, side steps, stomps, planted feet), weight
  shift, anticipation, a jump, squash-and-stretch landings and cheer hops.
- **Secondary motion**: damped springs drive the trunk, ears, head and tail for follow-through and overlap.
- **Face**: natural blinks, happy squints and brow lifts timed to the lyric cues.
- **Ambient motion**: wind sway (displacement driven by vertex height), flapping butterflies, pond
  ripples (4D noise), and drifting sparkles.
- **Cameras**: several angles cut on the beat, using Track-To constraints and depth of field.
- **Group dance** (`animate_group_test.py`): a 10 s chorus with the elephant and four animals.
  - Includes a small biped rig for the animals.
  - Choreography: formations, per-character signature moves and interactions.
  - Staging: 8 camera shots, balloons and falling confetti.
- **Production layer** (`prod_common.py`):
  - Frames are numbered globally, so any range can be rendered or resumed; frames that already exist
    are skipped.
  - A vocal-band singing envelope, active only during lyric lines, drives a `mouth_open` shape key.
  - Shared helpers cover beats, keyframes, ambient motion, timed camera paths, NLA clips and muxing
    with the original song.
- **Production scenes** (`produce_S01_S02.py`): the lead-in and intro shots.
- **Audio**: the original song is placed on the Blender timeline and muxed into test clips.
