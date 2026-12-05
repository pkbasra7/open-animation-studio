#!/usr/bin/env python3
"""
Restore + master the song with free local tools (FFmpeg + numpy). Timing is preserved
sample-for-sample (verified), so the animation timeline stays in sync.

Chain (gentle, no artefacts):
  headroom -> FFT noise reduction (noise tracking) -> 30 Hz rumble filter
  -> corrective EQ (warm bass, de-box low-mids, vocal presence, sparkle, air)
  -> de-esser -> light 2:1 glue compression
  -> two-pass EBU R128 loudness normalisation (-14 LUFS, true peak <= -1 dBTP)

Usage:  python3 pipeline/master_audio.py
Writes: assets/audio/song_mastered.wav (48 kHz, 24-bit)  - song.mp3 is never modified
        analysis/audio_compare/  (A/B clips, spectrum images, report)
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "audio" / "song.mp3"
DST = ROOT / "assets" / "audio" / "song_mastered.wav"
CMP = ROOT / "analysis" / "audio_compare"
SR = 48000
TARGET_I, TARGET_TP, TARGET_LRA = -14.0, -1.5, 7.0       # -1.5 dBTP leaves margin under -1

CHAIN = ",".join([
    "volume=-3dB",                                         # headroom: the source already peaks at +1.2 dBFS
    "afftdn=nr=10:nf=-52:tn=1",                            # gentle broadband de-hiss, tracks the noise floor
    "highpass=f=30:poles=2",                               # rumble / DC
    "equalizer=f=95:t=q:w=0.8:g=3.5",                      # warmth + bass body (source is thin)
    "lowshelf=f=60:g=1.5",                                 # a touch of sub weight
    "equalizer=f=420:t=q:w=1.0:g=-3.0",                    # remove the boxy, muffled low-mid build-up
    "equalizer=f=900:t=q:w=1.2:g=-1.0",                    # nasal 'playback' tone
    "equalizer=f=3200:t=q:w=1.0:g=2.0",                    # vocal presence / consonant intelligibility
    "equalizer=f=7500:t=q:w=1.2:g=1.2",                    # sparkle on voices and percussion
    "highshelf=f=11000:g=2.0",                             # air (source rolls off early)
    "deesser=i=0.35:m=0.5:f=0.5",                          # keep the brighter 's' sounds smooth
    "acompressor=threshold=-20dB:ratio=2:attack=25:release=220:knee=6:makeup=1.5dB",   # gentle glue
])


def ff(args, capture=True):
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", *args], capture_output=capture, text=True,
                          check=True)


def measure(path):
    """Integrated loudness, LRA, true peak (EBU R128)."""
    err = ff(["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
    summ = err[err.rfind("Summary:"):]
    get = lambda k: float(re.search(k + r":\s+(-?[\d.]+)", summ).group(1))
    return {"I": get("I"), "LRA": get("LRA"), "TP": get("Peak")}


def pcm(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def offset(a, b):
    """Sample offset of b relative to a (median over several song sections; 0 = in sync)."""
    lags = []
    for t in (10, 30, 60, 90, 120):
        x, y = a[SR * t:SR * (t + 6), :].mean(1), b[SR * t:SR * (t + 6), :].mean(1)
        c = np.correlate(y, x[3000:-3000], mode="valid")
        lags.append(int(np.argmax(c)) - 3000)
    return int(np.median(lags))


def bands(y):
    m = y.mean(1)
    n, w = 8192, np.hanning(8192)
    S = sum(np.abs(np.fft.rfft(m[i:i + n] * w)) ** 2 for i in range(0, len(m) - n, n * 4))
    f = np.fft.rfftfreq(n, 1 / SR)
    tot = S.sum()
    out = {}
    for lo, hi, name in [(60, 250, "bass"), (250, 800, "low-mid"), (800, 2500, "mid"), (2500, 6000, "presence"),
                         (6000, 10000, "brilliance"), (10000, 16000, "air")]:
        out[name] = round(10 * np.log10(S[(f >= lo) & (f < hi)].sum() / tot), 1)
    return out


def main():
    CMP.mkdir(parents=True, exist_ok=True)
    pre = CMP / "_pre_loudnorm.wav"
    ff(["-i", str(SRC), "-af", CHAIN, "-ar", str(SR), "-c:a", "pcm_f32le", str(pre)])
    # pass 1: measure, pass 2: linear loudness normalisation with true-peak control
    err = ff(["-i", str(pre), "-af", f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json",
              "-f", "null", "-"]).stderr
    m = json.loads(err[err.rfind("{"):err.rfind("}") + 1])
    ln = (f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true")
    ff(["-i", str(pre), "-af", ln, "-ar", str(SR), "-c:a", "pcm_s24le", str(DST)])
    pre.unlink()

    # ---- timing: measure filter latency and remove it (animation sync depends on this) ----
    a = pcm(SRC)
    lag0 = offset(a, pcm(DST))
    if lag0:
        fixed = DST.with_name("_fixed.wav")
        ff(["-i", str(DST), "-af", f"atrim=start_sample={lag0},asetpts=PTS-STARTPTS,apad=whole_len={len(a)}",
            "-ar", str(SR), "-c:a", "pcm_s24le", str(fixed)])
        fixed.replace(DST)
    b = pcm(DST)
    lag = offset(a, b)
    mo, mm = measure(SRC), measure(DST)
    report = {"latency_removed_samples": lag0, "original": {**mo, "samples": len(a), "bands_dB": bands(a)},
              "mastered": {**mm, "samples": len(b), "bands_dB": bands(b)},
              "sample_offset": lag, "same_length": len(a) == len(b)}
    (CMP / "report.json").write_text(json.dumps(report, indent=1))

    # ---- comparison material ----
    for tag, path in (("original", SRC), ("mastered", DST)):
        ff(["-i", str(path), "-lavfi", "showspectrumpic=s=1600x400:legend=1:stop=20000:scale=log",
            str(CMP / f"spectrum_{tag}.png")])
    # loudness-matched A/B (fair: removes 'louder sounds better'): 4 sections x (original, then mastered)
    gain = mo["I"] - mm["I"]
    parts, filt = [], []
    for k, (t0, d) in enumerate(((2.0, 8.0), (22.2, 8.0), (35.1, 8.0), (97.3, 8.0))):
        filt.append(f"[0:a]atrim={t0}:{t0 + d},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st={d - 0.1}:d=0.1[o{k}]")
        filt.append(f"[1:a]atrim={t0}:{t0 + d},asetpts=PTS-STARTPTS,volume={gain:.2f}dB,afade=t=in:d=0.05,"
                    f"afade=t=out:st={d - 0.1}:d=0.1[m{k}]")
        filt.append(f"aevalsrc=0:d=0.6:s={SR}:c=stereo[g{k}]")
        parts += [f"[o{k}]", f"[g{k}]", f"[m{k}]"]
        if k < 3:
            filt.append(f"aevalsrc=0:d=1.2:s={SR}:c=stereo[h{k}]")
            parts.append(f"[h{k}]")
    filt.append("".join(parts) + f"concat=n={len(parts)}:v=0:a=1[out]")
    ff(["-i", str(SRC), "-i", str(DST), "-filter_complex", ";".join(filt), "-map", "[out]", "-ar", str(SR),
        "-c:a", "libmp3lame", "-b:a", "320k", str(CMP / "AB_original_then_mastered_loudness_matched.mp3")])
    ff(["-i", str(DST), "-c:a", "libmp3lame", "-b:a", "320k", str(CMP / "song_mastered_preview.mp3")])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
