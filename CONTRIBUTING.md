# Contributing to Open Animation Studio

Thank you for helping. Bug reports, ideas, docs and code are all welcome.

## Getting set up
1. Fork the repository and clone your fork.
2. Install the tools listed in the [README](README.md#requirements).
3. Run `python3 scripts/fetch_assets.py` to download the free lighting assets.
4. Use your own short test song and lyrics. Don't commit them.

## Making changes
- Open an issue first for larger changes, so we can agree on the approach.
- Keep changes focused: one feature or fix per pull request.
- Follow the existing style: PEP 8, readable names, a docstring on each module and on each
  non-trivial function.
- Python scripts that run inside Blender must work in background mode:
  `blender -b --python <script> -- <args>`.
- Keep memory use modest. The project targets an 8 GB laptop. Prefer `MeshBuilder` and
  `add_many` over creating thousands of objects.
- Before opening a pull request, check that a quick render still works:
  ```bash
  blender -b --python pipeline/lookdev/render_lookdev.py -- --style F --preview
  python3 -m py_compile pipeline/*.py pipeline/lookdev/*.py scripts/*.py
  ```
  If your change affects visuals, attach a before and after image to the pull request.

## What must never be committed
- Songs, lyrics, voice recordings or any audio you don't have the rights to publish.
- Copyrighted characters, logos, textures or models. Contributions must be original work or
  permissively licensed (CC0, CC-BY or MIT, with credit added to `assets/thirdparty/CREDITS.md`).
- Rendered videos, frame sequences, `.blend` files and model weights. These are covered by `.gitignore`.
- API keys, tokens, passwords, personal data or absolute paths from your own machine.

## Content guidelines
The project makes videos for young children. Keep characters friendly: no frightening expressions,
no violence, no flashing lights, and no movements that would be dangerous to imitate.

## Licence
By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
