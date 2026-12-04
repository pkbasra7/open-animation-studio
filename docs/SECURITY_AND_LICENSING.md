# Pre-release security and licensing review

This review covers the files in this repository at the first public release.

## Security
| Check | Result |
|---|---|
| API keys, tokens, passwords, bearer strings | None found in source or docs |
| Personal data (emails, home paths, usernames) | None in source. Paths are resolved relative to the repository. |
| Network access | Only in `scripts/fetch_assets.py` (Poly Haven API and the Hugging Face model file, over HTTPS) and in the optional Homebrew and Blender install steps in the README |
| Code execution | Scripts run local tools (`ffmpeg`, `ffprobe`, `whisper-cli`, `blender`) with argument lists, never through a shell, so file names cannot be injected as commands |
| Blender drivers | Simple expressions only, which Blender evaluates without needing Python "Auto Run" |
| Binary blobs | None committed except two small JPEG preview images in `docs/images/` |

## Licensing
| Item | Licence | In the repository? |
|---|---|---|
| Source code and docs | MIT (`LICENSE`) | yes |
| Preview images in `docs/images/` | MIT. Rendered from this project's own procedural assets. | yes |
| Poly Haven HDRIs | CC0 1.0 | no, downloaded by script; credits in `assets/thirdparty/CREDITS.md` |
| Whisper model weights (whisper.cpp ggml) | MIT | no, downloaded on demand |
| Songs, lyrics, transcripts, timelines and storyboards derived from a song | owned by the song's rights holder | **no** (excluded by `.gitignore`) |
| Rendered frames, videos and `.blend` files | the project | **no** (too large; excluded) |

Characters and environments are original designs created procedurally in code. No existing show's
characters, logos or assets are used.
