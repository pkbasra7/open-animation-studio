#!/usr/bin/env python3
"""
Download the free third-party assets the pipeline uses (not stored in git).

  * 3 CC0 HDRIs from Poly Haven (1K, ~5 MB total)  -> assets/thirdparty/polyhaven/hdri/
  * optional: Blender Studio Human Base Meshes v1.4.1 (CC0, ~50 MB zip), needed by the v3 children
                                                   -> assets/thirdparty/blender_studio/human_base_meshes/
  * optional: whisper.cpp model for lyric timing   -> models/  (~550 MB, MIT-licensed weights)

Standard library only. Existing files are skipped.

Usage:
  python3 scripts/fetch_assets.py              # HDRIs only
  python3 scripts/fetch_assets.py --whisper    # HDRIs + Whisper large-v3-turbo (q5_0)
  python3 scripts/fetch_assets.py --base-meshes  # HDRIs + human base meshes (characters_v3*.py)
  python3 scripts/fetch_assets.py --dry-run    # show what would be downloaded
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HDRI_DIR = ROOT / "assets" / "thirdparty" / "polyhaven" / "hdri"
HDRIS = ["kloofendal_48d_partly_cloudy_puresky", "rainforest_trail", "studio_small_09"]
WHISPER_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
WHISPER_FILE = ROOT / "models" / "ggml-large-v3-turbo-q5_0.bin"
BASE_MESH_URL = ("https://download.blender.org/demo/asset-bundles/human-base-meshes/"
                 "human-base-meshes-bundle-v1.4.1.zip")
BASE_MESH_DIR = ROOT / "assets" / "thirdparty" / "blender_studio" / "human_base_meshes"
BASE_MESH_BLEND = BASE_MESH_DIR / "human-base-meshes-bundle-v1.4.1" / "human_base_meshes_bundle.blend"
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


def fetch_base_meshes(dry):
    if BASE_MESH_BLEND.exists():
        print(f"  skip (exists) {BASE_MESH_BLEND.relative_to(ROOT)}")
        return
    zpath = BASE_MESH_DIR / "human-base-meshes-bundle-v1.4.1.zip"
    fetch(BASE_MESH_URL, zpath, dry)
    if dry:
        return
    dest = BASE_MESH_DIR.resolve()
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():                     # refuse paths that would escape the folder
            if not (dest / name).resolve().is_relative_to(dest):
                raise SystemExit(f"unsafe path in zip: {name}")
        z.extractall(dest)
    zpath.unlink()
    if not BASE_MESH_BLEND.exists():
        raise SystemExit(f"expected {BASE_MESH_BLEND.relative_to(ROOT)} after extracting; check the bundle layout")
    print(f"  extracted -> {BASE_MESH_BLEND.relative_to(ROOT)}")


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
    if "--base-meshes" in sys.argv:
        print("Blender Studio Human Base Meshes (CC0):")
        fetch_base_meshes(dry)
    if "--whisper" in sys.argv:
        print("Whisper model (for lyric timing):")
        fetch(WHISPER_URL, WHISPER_FILE, dry)
    print("done")


if __name__ == "__main__":
    main()
