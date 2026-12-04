#!/usr/bin/env python3
"""Mix soft clicks onto the song at every detected beat (higher click on bar
downbeats) so the beat grid can be checked by ear.
Usage: python3 pipeline/make_beat_check.py   ->  analysis/beat_check.mp3"""
import json, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 44100
a = json.loads((ROOT / "analysis/song_analysis.json").read_text())
n = int((a["duration"] + 1) * SR)
clicks = np.zeros(n, np.float32)
down = set(a["downbeats"])
t = np.arange(int(0.04 * SR)) / SR
for b in a["beats"]:
    f = 1760 if b in down else 1100
    tone = 0.35 * np.sin(2 * np.pi * f * t) * np.exp(-t * 90)
    i = int(b * SR)
    clicks[i:i + len(tone)] += tone[: n - i]
raw = ROOT / "analysis/_clicks.f32"
clicks.tofile(raw)
out = ROOT / "analysis/beat_check.mp3"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / a["source"]),
                "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(raw),
                "-filter_complex", "[1:a]volume=1.0[c];[0:a][c]amix=inputs=2:normalize=0",
                "-b:a", "192k", str(out)], check=True)
raw.unlink()
print("wrote", out)
