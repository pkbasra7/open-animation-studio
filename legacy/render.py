#!/usr/bin/env python3
"""Assemble scene clips and a song into one MP4 using local FFmpeg."""
from pathlib import Path
import json, shutil, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parent

def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)

def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("FFmpeg not found. Install it with: brew install ffmpeg")

    audio = ROOT / cfg["audio_file"]
    if not audio.exists():
        sys.exit(f"Song missing: {audio}\nAdd your song as assets/audio/song.mp3")

    missing = [s["file"] for s in cfg["scenes"] if not (ROOT / s["file"]).exists()]
    if missing:
        print("Missing scene clips:")
        for m in missing:
            print(" -", m)
        sys.exit("\nExport your scene clips using the filenames in config.json.")

    output = ROOT / cfg["output_file"]
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kids_studio_") as td:
        td = Path(td)
        normalized = []
        for i, scene in enumerate(cfg["scenes"], start=1):
            src = ROOT / scene["file"]
            dst = td / f"scene_{i:02d}.mp4"
            # Loop short clips to fill their allocated slot, then normalize.
            run([
                ffmpeg, "-y", "-stream_loop", "-1", "-i", str(src),
                "-t", str(scene["duration"]),
                "-vf",
                f"scale={cfg['width']}:{cfg['height']}:force_original_aspect_ratio=increase,"
                f"crop={cfg['width']}:{cfg['height']},fps={cfg['fps']},setsar=1,format=yuv420p",
                "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-b:v", cfg.get("video_bitrate", "6000k"),
                "-movflags", "+faststart", str(dst)
            ])
            normalized.append(dst)

        concat_file = td / "concat.txt"
        concat_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in normalized))
        silent_video = td / "joined.mp4"
        run([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c", "copy", str(silent_video)
        ])

        run([
            ffmpeg, "-y", "-i", str(silent_video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output)
        ])

    print(f"\nDone: {output}")
    srt = ROOT / "subtitles.srt"
    if srt.exists():
        dest = output.with_suffix(".srt")
        shutil.copy2(srt, dest)
        print(f"Subtitle file: {dest}")
    print("Tip: check that the song duration matches the assembled scene duration.")

if __name__ == "__main__":
    main()
