#!/usr/bin/env python3
"""
Download the free third-party assets the pipeline uses (not stored in git).

  * 3 CC0 HDRIs from Poly Haven (1K, ~5 MB total)  -> assets/thirdparty/polyhaven/hdri/
  * optional: whisper.cpp model for lyric timing   -> models/  (~550 MB, MIT-licensed weights)

Standard library only. Existing files are skipped.

Usage:
  python3 scripts/fetch_assets.py              # HDRIs only
  python3 scripts/fetch_assets.py --whisper    # HDRIs + Whisper large-v3-turbo (q5_0)
  python3 scripts/fetch_assets.py --dry-run    # show what would be downloaded
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HDRI_DIR = ROOT / "assets" / "thirdparty" / "polyhaven" / "hdri"
HDRIS = ["kloofendal_48d_partly_cloudy_puresky", "rainforest_trail", "studio_small_09"]
WHISPER_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
WHISPER_FILE = ROOT / "models" / "ggml-large-v3-turbo-q5_0.bin"
UA = {"User-Agent": "open-animation-studio-asset-fetcher"}


def fetch(url, dest, dry):
    if dest.exists():
        print(f"  skip (exists) {dest.relative_to(ROOT)}")
        return
    print(f"  {'would download' if dry else 'downloading'} {url}\n    -> {dest.relative_to(ROOT)}")
    if dry:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def main():
    dry = "--dry-run" in sys.argv
    print("Poly Haven HDRIs (CC0):")
    for asset in HDRIS:
        dest = HDRI_DIR / f"{asset}_1k.hdr"
        if dest.exists():
            print(f"  skip (exists) {dest.relative_to(ROOT)}")
            continue
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            url = json.load(r)["hdri"]["1k"]["hdr"]["url"]
        fetch(url, dest, dry)
    if "--whisper" in sys.argv:
        print("Whisper model (for lyric timing):")
        fetch(WHISPER_URL, WHISPER_FILE, dry)
    print("done")


if __name__ == "__main__":
    main()
