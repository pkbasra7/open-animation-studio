# Planned improvements

These items are not implemented yet.

## Characters
- [ ] Baby monkey, golden baby lion, fluffy white rabbit, and a supporting baby bear, built in the
      same procedural style as the elephant.
- [ ] Shared character base (rig, face kit, style presets) so new animals reuse one code path.
- [ ] Inverse-kinematics leg chains (thigh, shin, foot) instead of single-bone legs.
- [ ] Mouth shapes / lip-sync from the word timings.

## Scenes and production
- [ ] Render all 10 storyboard scenes (`S01`–`S10`) from `timeline.json`.
- [ ] Scene templates per section (intro, chorus, verse, finale, goodbye with sunset and rainbow).
- [ ] Transitions in the assembler (whip pan, cross-dissolve) driven by the timeline.
- [ ] Subtitles / karaoke export (SRT/ASS) from the lyric timings.
- [ ] Render presets: fast preview, 720p final, 1080p final.

## Pipeline
- [ ] One CLI entry point (`oas analyze | timeline | lookdev | animate | assemble`).
- [ ] Replace the hard-coded song window and choreography in the animation tests with timeline-driven
      choreography templates.
- [ ] Merge the legacy `config.json` flow into `timeline.json` and remove it.
- [ ] Unit tests for the analysis, alignment and timeline code; lint and tests in CI.
- [ ] Tested setup guides for Linux and Windows.
- [ ] Language-agnostic lyric normalisation (Latin and other scripts, not only Devanagari).
- [ ] Optional vocal separation before transcription, for more accurate timings.
