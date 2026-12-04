#!/usr/bin/env python3
"""
Assemble the final music video from timeline.json (replaces the outdated
config.json + render.py flow, which is kept untouched for reference).

Reads from timeline.json:
  render.width / height / fps        -> 1280x720, 24 fps
  scenes[].id / frame_start / frame_end
  audio.file                         -> the original song, used UNCHANGED
                                        (its AAC stream is copied, not re-encoded)

Expects one rendered clip per scene:  output/scenes/<SceneID>.mp4
(e.g. output/scenes/S04.mp4 for the elephant verse), each exactly
frame_end - frame_start + 1 frames long at the timeline fps.

Usage:
  python3 pipeline/assemble_video.py --check   # validate clips, change nothing
  python3 pipeline/assemble_video.py           # build output/jungle_animal_dance_party_720p.mp4
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "output" / "scenes"
OUTPUT = ROOT / "output" / "jungle_animal_dance_party_720p.mp4"


def probe(path, entries):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                          "-show_entries", entries, "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def main():
    check_only = "--check" in sys.argv
    tl = json.loads((ROOT / "timeline.json").read_text())
    r = tl["render"]
    fps, w, h = r["fps"], r["width"], r["height"]
    audio = ROOT / tl["audio"]["file"]
    if not shutil.which("ffmpeg"):
        sys.exit("FFmpeg not found (brew install ffmpeg)")
    if not audio.exists():
        sys.exit(f"Song missing: {audio}")

    print(f"timeline: {len(tl['scenes'])} scenes, {tl['total_frames']} frames @ {fps} fps, {w}x{h}, "
          f"audio {tl['audio']['file']} ({tl['audio']['duration']:.3f} s)")
    problems, clips = [], []
    for sc in tl["scenes"]:
        need = sc["frame_end"] - sc["frame_start"] + 1
        clip = SCENES_DIR / f"{sc['id']}.mp4"
        if not clip.exists():
            problems.append(f"{sc['id']} {sc['name']}: missing {clip.relative_to(ROOT)} "
                            f"(needs {need} frames, {sc['start']:.2f}-{sc['end']:.2f} s)")
            continue
        info = probe(clip, "stream=width,height,r_frame_rate,nb_read_frames")
        got = int(info.get("nb_read_frames", 0))
        num, den = map(int, info["r_frame_rate"].split("/"))
        if (info["width"], info["height"]) != (w, h) or abs(num / den - fps) > 0.01 or got != need:
            problems.append(f"{sc['id']}: {info['width']}x{info['height']} @ {num / den:.2f} fps, "
                            f"{got} frames (expected {w}x{h} @ {fps}, {need} frames)")
        clips.append(clip)

    if problems:
        print("\nNot ready:")
        for p in problems:
            print("  -", p)
        sys.exit(0 if check_only else 1)
    print("all scene clips match the timeline")
    if check_only:
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jadp_") as td:
        lst = Path(td) / "concat.txt"
        lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips))
        joined = Path(td) / "joined.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-r", str(fps), "-an", str(joined)], check=True)
        acodec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                 "stream=codec_name", "-of", "csv=p=0", str(audio)],
                                capture_output=True, text=True).stdout.strip()
        a_args = ["-c:a", "copy"] if acodec == "aac" else ["-c:a", "aac", "-b:a", "192k"]
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(joined), "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *a_args,
                        "-movflags", "+faststart", str(OUTPUT)], check=True)
    print(f"done: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
