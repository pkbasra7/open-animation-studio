#!/usr/bin/env python3
"""
Hindi lyric timing (free, local): whisper.cpp transcription + alignment
of LYRICS.md lines to the transcript.

Steps
  1. whisper-cli (Metal GPU) transcribes the song in Hindi with word timings
     -> analysis/transcript.json
  2. Every LYRICS.md line is matched, in order, to the transcript words with
     a monotonic dynamic-programming alignment on character similarity
     -> analysis/lyrics_alignment.json  (start, end, confidence per line)

Usage:
    python3 pipeline/transcribe_lyrics.py            # transcribe + align
    python3 pipeline/transcribe_lyrics.py --align    # re-align only
    add --dtw for the precise-timing pass (writes *_dtw.json files)
"""
import json
import re
import shutil
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "ggml-large-v3-turbo-q5_0.bin"
SONG = ROOT / "assets" / "audio" / "song.mp3"
OUT = ROOT / "analysis"
# Pass A ("hint"): names the animals - best recognition, but can leak words.
# Pass B ("dtw"):  neutral prompt + DTW token timestamps - more precise timing.
PASSES = {
    "hint": dict(prompt="A cheerful children's jungle song about an elephant, a monkey, a lion and a rabbit.",
                 dtw=False),
    "dtw": dict(prompt="A children's song.", dtw=True),
}


def norm(s):
    s = re.sub(r"[^\u0900-\u097F\s]", " ", s)          # keep Devanagari only (Hindi)
    s = s.replace("\u093c", "")                        # nukta
    s = re.sub("[\u0901\u0902]", "\u0902", s)          # chandrabindu ~ anusvara
    return re.sub(r"\s+", " ", s).strip()


def parse_lyrics():
    lines, section = [], None
    for raw in (ROOT / "LYRICS.md").read_text().splitlines():
        raw = raw.strip()
        m = re.match(r"\[(.+)\]", raw)
        if m:
            section = m.group(1)
        elif raw and not raw.startswith("#") and section:
            lines.append({"section": section, "text": raw})
    return lines


def transcribe(name):
    cfg = PASSES[name]
    exe = shutil.which("whisper-cli")
    if not exe:
        sys.exit("whisper-cli not found (brew install whisper-cpp)")
    if not MODEL.exists():
        sys.exit(f"model missing: {MODEL}")
    OUT.mkdir(exist_ok=True)
    wav = OUT / "_song16k.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(SONG), "-ac", "1",
                    "-ar", "16000", str(wav)], check=True)
    base = OUT / ("transcript_raw" if name == "hint" else f"transcript_raw_{name}")
    cmd = [exe, "-m", str(MODEL), "-l", "hi", "-f", str(wav),
           "--prompt", cfg["prompt"], "-ojf", "-of", str(base),
           "-ml", "1", "-sow", "-t", "4"]
    if cfg["dtw"]:
        cmd += ["--dtw", "large.v3.turbo"]
    subprocess.run(cmd, check=True)
    wav.unlink()
    data = json.loads(Path(str(base) + ".json").read_text())
    words = []
    for seg in data.get("transcription", []):
        txt = norm(seg.get("text", ""))
        if not txt:
            continue
        off = seg["offsets"]
        words.append({"t0": off["from"] / 1000, "t1": off["to"] / 1000, "w": txt})
    (OUT / tname(name)).write_text(json.dumps(words, ensure_ascii=False, indent=1))
    print(f"transcribed {len(words)} words")
    return words


def tname(name):
    return "transcript.json" if name == "hint" else f"transcript_{name}.json"


def sim(a, b):
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def align(lines, words):
    """Monotonic DP: each lyric line takes a contiguous run of words
    (or is marked 'not sung'). Maximises total similarity."""
    L, W = len(lines), len(words)
    texts = [norm(l["text"]) for l in lines]
    MAXW = 14
    NEG = -1e9
    best = [[NEG] * (W + 1) for _ in range(L + 1)]
    back = [[None] * (W + 1) for _ in range(L + 1)]
    best[0] = [0.0] * (W + 1)          # may skip leading words (instrumental noise)
    for i in range(1, L + 1):
        for j in range(W + 1):
            # line i not sung
            if best[i - 1][j] - 0.35 > best[i][j]:
                best[i][j], back[i][j] = best[i - 1][j] - 0.35, (i - 1, j, None)
            # skip a stray transcript word
            if j > 0 and best[i][j - 1] - 0.05 > best[i][j]:
                best[i][j], back[i][j] = best[i][j - 1] - 0.05, (i, j - 1, "skip")
            for k in range(1, min(MAXW, j) + 1):
                prev = best[i - 1][j - k]
                if prev <= NEG / 2:
                    continue
                s = sim(texts[i - 1], " ".join(w["w"] for w in words[j - k:j]))
                if prev + s > best[i][j]:
                    best[i][j], back[i][j] = prev + s, (i - 1, j - k, (j - k, j, s))
    # trace back
    i, j = L, max(range(W + 1), key=lambda x: best[L][x])
    result = [None] * L
    while i > 0:
        pi, pj, info = back[i][j]
        if info and info != "skip":
            a, b, s = info
            result[i - 1] = (a, b, s)
        i, j = pi, pj
    out = []
    for line, r in zip(lines, result):
        rec = dict(line)
        if r:
            a, b, s = r
            rec.update(start=round(words[a]["t0"], 2), end=round(words[b - 1]["t1"], 2),
                       heard=" ".join(w["w"] for w in words[a:b]),
                       confidence=round(s, 2))
        else:
            rec.update(start=None, end=None, heard="", confidence=0.0)
        rec["status"] = ("ok" if rec["confidence"] >= 0.6 else
                         "check" if rec["confidence"] >= 0.35 else "uncertain")
        out.append(rec)
    return out


def main():
    name = "dtw" if "--dtw" in sys.argv else "hint"
    words = (json.loads((OUT / tname(name)).read_text())
             if "--align" in sys.argv else transcribe(name))
    lines = parse_lyrics()
    res = align(lines, words)
    suffix = "" if name == "hint" else f"_{name}"
    (OUT / f"lyrics_alignment{suffix}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1))
    for r in res:
        t = f"{r['start']:7.2f}-{r['end']:7.2f}" if r["start"] is not None else "   not found   "
        print(f"{t}  {r['confidence']:.2f} {r['status']:9s} [{r['section']}] {r['text']}")
        if r["heard"]:
            print(f"{'':27s}heard: {r['heard']}")


if __name__ == "__main__":
    main()
