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
- **Environments**: A (preschool meadow), B (cinematic lotus pond), C (toy diorama), F (final, A + B).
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
- **Audio**: the original song is placed on the Blender timeline and muxed into test clips.
