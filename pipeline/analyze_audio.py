#!/usr/bin/env python3
"""
Song analysis for the music-driven pipeline (free, local: FFmpeg + numpy).

Measures:
  * tempo (BPM) and every beat time (onset envelope + dynamic-programming
    beat tracker, after Ellis 2007)
  * bar/downbeat grid (4/4) - phase chosen by low-frequency (kick) energy
  * loudness per beat and section boundaries (self-similarity novelty)
  * vocal-likely regions (voice-band energy vs. rest)

Usage:
    python3 pipeline/analyze_audio.py [assets/audio/song.mp3]
Writes:
    analysis/song_analysis.json
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 22050
N_FFT = 2048
HOP = 512                      # 23.2 ms per analysis frame
FPS_A = SR / HOP


def load_audio(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def stft_mag(y):
    win = np.hanning(N_FFT).astype(np.float32)
    n = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = y[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)   # (T, F)


def mel_filterbank(n_mels=40, fmin=30, fmax=8000):
    def hz2mel(h): return 2595 * np.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
    return fb


def onset_envelope(mel_db):
    flux = np.maximum(0, np.diff(mel_db, axis=0)).mean(axis=1)
    flux = np.concatenate([[0], flux])
    # remove slow trend, normalise
    k = int(FPS_A)  # ~1 s moving average
    trend = np.convolve(flux, np.ones(k) / k, mode="same")
    env = np.maximum(0, flux - trend)
    return env / (env.std() + 1e-9)


def estimate_tempo(env, lo=70, hi=180):
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    lags = np.arange(len(ac))
    bpm = 60 * FPS_A / np.maximum(lags, 1)
    mask = (bpm >= lo) & (bpm <= hi)
    # mild preference around 120 BPM (typical for kids' dance songs)
    prior = np.exp(-0.5 * (np.log2(bpm / 120) / 0.9) ** 2)
    score = np.where(mask, ac * prior, -np.inf)
    lag = int(np.argmax(score))
    # parabolic refinement for sub-frame lag precision
    if 1 <= lag < len(ac) - 1:
        a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
        lag = lag + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    return 60 * FPS_A / lag, lag


def track_beats(env, period, tightness=100):
    """Ellis dynamic-programming beat tracker."""
    n = len(env)
    score = env.copy()
    back = -np.ones(n, dtype=int)
    p = period
    for t in range(n):
        lo, hi = int(t - 2 * p), int(t - p / 2)
        if hi < 0:
            continue
        lo = max(lo, 0)
        prev = np.arange(lo, hi + 1)
        pen = -tightness * (np.log((t - prev) / p)) ** 2
        cand = score[prev] + pen
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] += cand[j]
            back[t] = prev[j]
    # start from best-scoring frame in the last period
    t = int(np.argmax(score[-int(2 * p):])) + n - int(2 * p)
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1])
    # extend grid back to the song start if the tracker began late
    while beats[0] - p > 0 and env[max(0, int(beats[0] - p)):].size:
        beats = np.insert(beats, 0, int(round(beats[0] - p)))
    return beats


def novelty_boundaries(feat, kernel=16, min_gap=8, top=14):
    """Checkerboard-kernel novelty on beat-synchronous features."""
    f = (feat - feat.mean(0)) / (feat.std(0) + 1e-9)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    S = f @ f.T
    k = kernel
    g = np.outer(np.hanning(2 * k), np.hanning(2 * k))
    sign = np.ones((2 * k, 2 * k))
    sign[:k, k:] = sign[k:, :k] = -1
    K = g * sign
    n = len(S)
    nov = np.zeros(n)
    Sp = np.pad(S, k, mode="edge")
    for i in range(n):
        nov[i] = np.sum(Sp[i:i + 2 * k, i:i + 2 * k] * K)
    nov = np.maximum(nov, 0)
    nov /= nov.max() + 1e-9
    peaks = [i for i in range(1, n - 1) if nov[i] >= nov[i - 1] and nov[i] > nov[i + 1]
             and nov[i] > 0.15]
    peaks.sort(key=lambda i: -nov[i])
    chosen = []
    for pk in peaks:
        if all(abs(pk - c) >= min_gap for c in chosen):
            chosen.append(pk)
        if len(chosen) >= top:
            break
    return sorted(chosen), nov


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "assets/audio/song.mp3"
    y = load_audio(src)
    duration = len(y) / SR
    M = stft_mag(y)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = mel_filterbank()
    mel = M @ fb.T
    mel_db = 10 * np.log10(mel ** 2 + 1e-10)
    env = onset_envelope(mel_db)

    bpm, period = estimate_tempo(env)
    beat_frames = track_beats(env, period)
    beat_times = beat_frames * HOP / SR

    # downbeat phase: which of 4 positions has strongest low (kick) energy
    low = (M[:, (freqs >= 30) & (freqs < 150)] ** 2).sum(1)
    low_db = 10 * np.log10(low + 1e-10)
    lb = low_db[np.clip(beat_frames, 0, len(low_db) - 1)]
    on = env[np.clip(beat_frames, 0, len(env) - 1)]
    phase_scores = [float(np.mean(lb[ph::4]) + 0.5 * np.mean(on[ph::4]))
                    for ph in range(4)]
    phase = int(np.argmax(phase_scores))
    downbeats = beat_times[phase::4]

    # per-beat features: loudness, voice-band ratio, mel timbre
    rms = np.sqrt(np.convolve(y ** 2, np.ones(HOP) / HOP, mode="same")[::HOP][:len(M)])
    voice = (M[:, (freqs >= 300) & (freqs < 3400)] ** 2).sum(1)
    total = (M ** 2).sum(1) + 1e-10
    edges = np.append(beat_frames, len(M))
    beat_rms, beat_voice, beat_feat = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(b, a + 1)
        beat_rms.append(float(rms[a:b].mean()))
        beat_voice.append(float((voice[a:b] / total[a:b]).mean()))
        beat_feat.append(mel_db[a:b].mean(0))
    beat_rms = np.array(beat_rms)
    beat_db = 20 * np.log10(beat_rms + 1e-9)
    beat_feat = np.array(beat_feat)

    bounds, nov = novelty_boundaries(beat_feat)
    boundary_times = [float(beat_times[b]) for b in bounds]

    # quiet/near-silent stretches
    frame_db = 20 * np.log10(rms + 1e-9)
    quiet = frame_db < (np.percentile(frame_db, 95) - 30)
    silences, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        if (not q or i == len(quiet) - 1) and start is not None:
            if (i - start) / FPS_A > 0.3:
                silences.append([round(start / FPS_A, 2), round(i / FPS_A, 2)])
            start = None

    out = {
        "source": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        "duration": round(duration, 3),
        "tempo_bpm": round(float(bpm), 2),
        "beat_period_s": round(60 / float(bpm), 4),
        "beat_count": int(len(beat_times)),
        "first_beat": round(float(beat_times[0]), 3),
        "downbeat_phase": phase,
        "beats": [round(float(t), 3) for t in beat_times],
        "downbeats": [round(float(t), 3) for t in downbeats],
        "beat_loudness_db": [round(float(v), 1) for v in beat_db],
        "beat_voice_ratio": [round(v, 3) for v in beat_voice],
        "section_boundaries": [round(t, 2) for t in boundary_times],
        "novelty": [round(float(v), 3) for v in nov],
        "silences": silences,
    }
    dest = ROOT / "analysis" / "song_analysis.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))

    print(f"duration {duration:.3f}s  tempo {bpm:.2f} BPM  beats {len(beat_times)}"
          f"  first beat {beat_times[0]:.3f}s  downbeat phase {phase}")
    print("section boundaries (s):", ", ".join(f"{t:.2f}" for t in boundary_times))
    print("silences:", silences)
    # loudness timeline, one row per 2 bars
    print("\n time   loud(dB) voice  novelty")
    per = 8
    for i in range(0, len(beat_times), per):
        seg = slice(i, i + per)
        bar = "#" * int(max(0, beat_db[seg].mean() + 40) / 1.2)
        print(f"{beat_times[i]:6.2f}  {beat_db[seg].mean():6.1f}  "
              f"{np.mean(beat_voice[seg]):.2f}  {nov[seg].max():.2f}  {bar}")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
