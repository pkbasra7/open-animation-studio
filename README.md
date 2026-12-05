# Open Animation Studio

A free, local, **music-driven 3D animation pipeline** for children's nursery-rhyme videos, built with
**Blender (Python)**, **FFmpeg**, **numpy** and **whisper.cpp**. No paid APIs, no cloud services.

Give it a song and its lyrics. It finds the beats, times every lyric line, writes a storyboard and a
`timeline.json`, and drives procedural 3D characters, environments, cameras and dance choreography
from that timeline. It was built and tuned on an **Apple M1 with 8 GB of RAM**.

![Final production style - baby elephant at the lotus pond](docs/images/final_style_preview.jpg)

> Status: **early / experimental, v0.2.0**. The full cast now exists: the baby elephant, a monkey, a lion, a
> rabbit, a bear and three children (procedural, plus a v3 set built on CC0 base meshes). There is also a
> dance stage, a group dance test, an audio mastering step and the first production scenes (lead-in and
> intro). Rendering the remaining scenes is on the [roadmap](docs/ROADMAP.md). See the
> [CHANGELOG](CHANGELOG.md) for what changed.

---

## Features (summary)

- **Audio analysis**: tempo, beat grid, downbeats, loudness and section boundaries (FFmpeg + numpy).
- **Lyric timing**: word-level timestamps via whisper.cpp, automatically aligned to your `LYRICS.md`.
  Text normalisation is currently tuned for Hindi (Devanagari script). Hand corrections are kept in one
  JSON file, and your own cue words go in an optional `cue_words.json`.
- **Timeline and storyboard generation**: scenes, shots, camera notes and word-synced choreography cues,
  written out as `timeline.json` and `STORYBOARD.md`.
- **Audio mastering** (optional): noise reduction, EQ, de-essing, light compression and two-pass
  loudness normalisation to −14 LUFS. Timing is preserved sample-for-sample.
- **Procedural characters**: a sculpted "clay" baby elephant (metaballs), with details ray-cast onto its
  surface: glossy eyes with procedural irises, lashes, brows, an open smile, ears, toenails and tail.
- **Animal cast**: a monkey, a lion, a rabbit and a bear in the same style. The v2 designs give each
  species its own anatomy, so it can be recognised from its silhouette, with procedural fur shading.
- **Children**: a procedural baby, boy and girl. A v3 set is built on Blender Studio's CC0 Human Base
  Meshes, with re-proportioned child bodies, clothes cut from the body surface, sculpted hair, and a
  rig with automatic weights and consistent bone names.
- **Procedural environments**: grass, flowers, leafy bushes, palms, cartoon trees, ferns, a lotus pond,
  clouds, butterflies and light shafts, merged into a few meshes to stay light on memory. A new
  **dance stage (style G)** has a short lawn, an entrance path, a flower ring and framing trees.
- **Animation**: a procedural rig plus beat-synchronised dance (stomps, jumps, side steps, weight shift,
  spring-based secondary motion for the trunk, ears and head), blinks, and camera cuts on the beat.
  The **group dance** adds a biped rig for the animals, formations, signature moves, interactions,
  8 camera shots, balloons and confetti.
- **Production**: scene-by-scene rendering with resumable, globally numbered frames. A singing
  envelope from the song drives every character's mouth shape key.
- **Assembly**: per-scene clips are joined and the original song is muxed in without re-encoding it.

Full details: [docs/FEATURES.md](docs/FEATURES.md).

---

## Requirements

| Tool | Version | Needed for |
|---|---|---|
| [Blender](https://www.blender.org/download/) | 5.x (developed on 5.3; EEVEE) | all 3D work |
| [FFmpeg](https://ffmpeg.org/) | 6+ | audio decoding, video assembly |
| Python | 3.10+ | analysis and timeline scripts |
| numpy | see `requirements.txt` | audio analysis and mastering (Blender ships its own numpy) |
| [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (`whisper-cli`) | optional | lyric timestamps |

### Install (macOS with Homebrew)

```bash
brew install ffmpeg python whisper-cpp
brew install --cask blender
git clone https://github.com/pkbasra7/open-animation-studio.git
cd open-animation-studio
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/fetch_assets.py                # free CC0 lighting HDRIs (~5 MB)
python3 scripts/fetch_assets.py --base-meshes  # optional: CC0 Human Base Meshes (~50 MB) for the v3 children
python3 scripts/fetch_assets.py --whisper      # optional: Whisper model (~550 MB) for lyric timing
```

On Linux and Windows, install Blender and FFmpeg from their websites and make sure `blender` and
`ffmpeg` are on your `PATH`.

---

## Usage

All commands run from the repository root.

### 1. Add your song and lyrics
Put **your own** song at `assets/audio/song.mp3` and its lyrics at `LYRICS.md`, using the format in
[examples/LYRICS.example.md](examples/LYRICS.example.md): `[SECTION]` headers, one sung line per row.
Neither file is committed to git.

### 2. Analyse the music and time the lyrics
```bash
python3 pipeline/analyze_audio.py                 # beats, tempo, sections -> analysis/song_analysis.json
python3 pipeline/make_beat_check.py               # optional: song + click track to check the beat grid by ear
python3 pipeline/transcribe_lyrics.py --dtw       # word-level lyric timing (needs whisper-cli + model)
```
Fix any wrong timings in `analysis/lyrics_corrections.json`.

Optional: master the song (`assets/audio/song.mp3` is never modified):
```bash
python3 pipeline/master_audio.py   # -> assets/audio/song_mastered.wav + analysis/audio_compare/
```
To use the mastered file, set `audio_file` in `RENDER` at the top of `pipeline/build_timeline.py` and
rebuild the timeline.

### 3. Build the timeline and storyboard
```bash
python3 pipeline/build_timeline.py                # -> timeline.json + STORYBOARD.md
```
The render settings (EEVEE, 1280x720, 24 fps) live in `timeline.json`.

### 4. Look development: render a style preview
```bash
blender -b --python pipeline/lookdev/render_lookdev.py -- --style F          # final style
blender -b --python pipeline/lookdev/render_lookdev.py -- --style all --save  # A/B/C explorations
```
Output goes to `output/lookdev/`. Add `--preview` for a fast half-resolution test.

Cast previews on the style G dance stage:
```bash
blender -b --python pipeline/lookdev/render_group_preview.py              # elephant + 4 animals (v1)
blender -b --python pipeline/lookdev/render_lineup_v2.py                  # redesigned v2 animals
blender -b --python pipeline/lookdev/render_kids_closeup.py -- --preview  # baby, boy and girl
blender -b --python pipeline/lookdev/render_lineup_11.py -- --preview     # 5 animals + the six v1 children
```

### 5. Animation tests
```bash
blender -b --python pipeline/lookdev/animate_dance_test.py -- --frames 20,50,80   # check poses
blender -b --python pipeline/lookdev/animate_dance_test.py -- --render            # render frames
python3 pipeline/lookdev/animate_dance_test.py --mux                              # add the song audio
```
Group dance on the chorus (whole animal cast):
```bash
blender -b --python pipeline/lookdev/animate_group_test.py -- --frames 20,110   # check poses
blender -b --python pipeline/lookdev/animate_group_test.py -- --render
python3 pipeline/lookdev/animate_group_test.py --mux
```
The animation tests are timed to the reference song (elephant verse and chorus). Change `T0`/`W0` and
the choreography lists at the top of each script to match your own song's timeline.

### 6. Production scenes
```bash
blender -b --python pipeline/lookdev/produce_S01_S02.py -- --frames 150,400          # check shots
blender -b --python pipeline/lookdev/produce_S01_S02.py -- --render --range 1-480    # resumable
python3 pipeline/lookdev/produce_S01_S02.py --mux 1-480                              # clip + song
```
Frames go to `output/production/frames/f_####.png` (frame = round(t × 24) + 1). Existing frames are
skipped, so an interrupted render can be resumed.

### 7. Assemble the final video
```bash
python3 pipeline/assemble_video.py --check   # validate per-scene clips against timeline.json
python3 pipeline/assemble_video.py           # -> output/<title>_720p.mp4
```

---

## Project structure

```
pipeline/
  analyze_audio.py         beat / tempo / section analysis
  make_beat_check.py       click-track check audio
  transcribe_lyrics.py     whisper.cpp transcription + lyric alignment
  build_timeline.py        timeline.json + STORYBOARD.md generator
  master_audio.py          optional loudness/EQ mastering, timing preserved
  assemble_video.py        joins scene clips + original audio (reads timeline.json)
  lookdev/
    lib.py                 shared toolkit: materials, mesh builder, scatter, world, render settings
    elephant.py            procedural baby elephant (style presets A/B/C/F)
    animals.py             monkey, lion, rabbit, bear (v1, shared chibi body)
    animals_v2.py          redesigned animals with per-species anatomy and fur
    humans.py              procedural children: baby, boy, girl
    characters_v3.py       children v3 from CC0 Human Base Meshes (body)
    characters_v3_dress.py     v3 face details, hair, clothes, props
    characters_v3_rig.py       v3 skeleton, weights and poses
    environments.py        jungle environments (A, B, C, final F, dance stage G)
    render_lookdev.py      still previews (styles A/B/C/F)
    render_group_preview.py, render_lineup_v2.py, render_kids_closeup.py, render_lineup_11.py
                           cast previews on the dance stage
    animate_elephant_test.py   rig + 10 s verse test
    animate_dance_test.py      5 s dance test (independent legs, jumps, springs)
    animate_group_test.py      10 s group chorus dance (biped rig, formations, 8 shots)
    prod_common.py         production layer: global frames, mouth sync, cameras, NLA, mux
    produce_S01_S02.py     first production scenes (lead-in + intro)
    archive/               superseded designs kept for reference (six v1 children)
scripts/fetch_assets.py    downloads free third-party assets (HDRIs, base meshes, Whisper model)
legacy/                    first prototype (single script) and the original assembler
docs/                      features, roadmap, scene prompts, licensing review, images
examples/                  example lyrics file format
CHANGELOG.md               release notes
```

## Performance notes (Apple M1, 8 GB)

- Scene build: about 2-4 s. Peak memory: under 1 GB.
- Stills at 80 samples: about 25-40 s. Animation frames at 28 samples: about 6-14 s each.
- Dense detail (grass, leaves, flowers) is merged into a few meshes. The scripts do not use world
  volumes (they flatten EEVEE depth); light shafts are sculpted geometry instead.

## Third-party assets and licensing

- Code: [MIT License](LICENSE).
- HDRIs: [Poly Haven](https://polyhaven.com), CC0. Downloaded by `scripts/fetch_assets.py`, not stored in
  git. Credits are in [assets/thirdparty/CREDITS.md](assets/thirdparty/CREDITS.md).
- Human Base Meshes: [Blender Studio](https://studio.blender.org), CC0. Downloaded by
  `scripts/fetch_assets.py --base-meshes`, not stored in git.
- Whisper model weights: MIT (OpenAI Whisper), converted by the whisper.cpp project. Downloaded on demand.
- **Songs and lyrics are not included.** Use only audio and lyrics you own or have the rights to.

See [docs/SECURITY_AND_LICENSING.md](docs/SECURITY_AND_LICENSING.md) for the pre-release review.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.
