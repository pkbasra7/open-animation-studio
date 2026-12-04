#!/usr/bin/env python3
"""
Build timeline.json + STORYBOARD.md from the song analysis.

Inputs (all generated earlier, all editable):
  analysis/song_analysis.json        beats, downbeats, tempo   (analyze_audio.py)
  analysis/lyrics_alignment_dtw.json lyric line timings        (transcribe_lyrics.py --dtw)
  analysis/transcript_dtw.json       word timings              (transcribe_lyrics.py --dtw)
  analysis/lyrics_corrections.json   hand corrections (edit this to fix a time)

Outputs:
  timeline.json    machine-readable plan for the Blender pipeline
  STORYBOARD.md    human-readable storyboard for review

Shots are anchored to lyric lines / words, not to hard-coded seconds, so
correcting a lyric time automatically moves the shots that depend on it.
Cuts are snapped to the nearest beat at or just before the anchor.

Usage:  python3 pipeline/build_timeline.py
"""
import json
import subprocess
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "analysis"

RENDER = {"engine": "BLENDER_EEVEE", "width": 1280, "height": 720, "fps": 24,
          "audio_file": "assets/audio/song.mp3", "audio_offset_s": 0.0,
          "notes": "Song is used unchanged; frame 1 = 0.000 s."}

# Every animal heard in the audio (see 'mentions' in timeline.json).
# Four main characters; the bear is a supporting character (chorus + group dance only).
CAST = {
    "elephant": {"tier": "main", "word": "elephant", "role": "verse lead", "brief":
                 "baby blue, big floppy ears with pink insides, short curved trunk"},
    "monkey": {"tier": "main", "word": "monkey", "role": "verse lead", "brief":
               "warm brown, round face, long curled tail, banana prop"},
    "lion": {"tier": "main", "word": "lion", "role": "verse lead", "brief":
             "golden baby lion, small fluffy orange mane, friendly smile"},
    "bear": {"tier": "supporting", "word": "bear",
             "role": "supporting: appears only in CHORUS and FINAL CHORUS group dance",
             "brief": "cute baby bear - design to be decided in the visual-style phase"},
    "rabbit": {"tier": "main", "word": "rabbit", "role": "verse lead", "brief":
               "fluffy white rabbit, pink inner ears, small orange carrot"},
}

# Words to look for in the transcript. These defaults are neutral English placeholders.
# Put your own song's words in cue_words.json at the repository root (not committed), e.g.
#   {"animals": {"jumbo": "elephant"}, "cues": [["stomp", "splash_stomp"], ["yay", "cheer"]],
#    "la_words": ["la"], "cheer_words": ["yay"]}
ANIMAL_WORDS = {"elephant": "elephant", "monkey": "monkey", "lion": "lion", "bear": "bear",
                "rabbit": "rabbit"}
CUE_WORDS = [
    ("splash", "splash_stomp"), ("stomp", "splash_stomp"), ("hop", "hop"), ("roar", "tiny_roar"),
    ("clap", "clap"), ("hooray", "cheer"), ("up", "up"), ("down", "down"), ("right", "turn_right"),
    ("left", "turn_left"), ("round", "spin"), ("jump", "jump"), ("munch", "chew"), ("wiggle", "wiggle"),
    ("hands", "arms_up"), ("bye", "wave"), ("forward", "step_forward"), ("back", "step_back"),
    ("la", "la_step"),
]
LA_WORDS, CHEER_WORDS = {"la"}, {"hooray"}
_CFG = ROOT / "cue_words.json"
if _CFG.exists():
    _c = json.loads(_CFG.read_text())
    ANIMAL_WORDS = _c.get("animals", ANIMAL_WORDS)
    CUE_WORDS = [tuple(x) for x in _c.get("cues", CUE_WORDS)]
    LA_WORDS = set(_c.get("la_words", LA_WORDS))
    CHEER_WORDS = set(_c.get("cheer_words", CHEER_WORDS))


def cue_match(key, word):
    """Short keys must match the whole word; longer keys may match inside a word."""
    return word == key if len(key) <= 3 else key in word


# --------------------------------------------------------------------------
# Storyboard: scenes -> shots. anchor = ("line", SECTION, n) | ("t", seconds)
# --------------------------------------------------------------------------
SCENES = [
    {"id": "S01", "name": "Jungle wake-up (instrumental lead-in)", "section": "LEAD_IN",
     "cast": [], "shots": [
        (("t", 0.0), "WIDE, crane down through palm leaves into the morning jungle",
         "Leaves sway, butterflies flutter, light rays; title space top-centre", "fade_in"),
     ]},
    {"id": "S02", "name": "Come to the jungle", "section": "INTRO", "cast":
     ["elephant", "monkey", "lion", "rabbit"], "shots": [
        (("line", "INTRO", 1), "Slow dolly forward along a flower-lined path",
         "Flowers bounce on each beat; the path invites the viewer in", "cut"),
        (("line", "INTRO", 2), "MEDIUM, gentle side track",
         "Bushes and flowers wiggle to the beat", "cut"),
        (("line", "INTRO", 3), "MEDIUM-WIDE, locked camera",
         "The four friends peek out from behind trees/bushes, one per beat", "cut"),
        (("line", "INTRO", 4), "WIDE, small push-in",
         "All four hop out into the clearing", "cut"),
        (("line", "INTRO", 5), "MEDIUM group", "Cheeky giggle and shoulder shimmy", "cut"),
        (("line", "INTRO", 6), "HIGH WIDE reveal, crane up",
         "Party clearing with balloons and bunting; everyone jumps on the downbeat", "cut"),
     ]},
    {"id": "S03", "name": "Chorus - dance, clap, meet the friends", "section": "CHORUS",
     "cast": ["elephant", "monkey", "lion", "bear", "rabbit"], "shots": [
        (("line", "CHORUS", 1), "WIDE group, front", "Group sway left-right", "cut"),
        (("line", "CHORUS", 2), "WIDE, slow orbit", "Clap on beat then a small spin", "cut"),
        (("line", "CHORUS", 3), "QUICK CLOSE-UPS on each name word",
         "Each friend waves as their name is sung; the bear makes its entrance on its name (word-timed)", "cut"),
        (("line", "CHORUS", 4), "MEDIUM group", "Friends lean together, big smiles", "cut"),
        (("line", "CHORUS", 5), "WIDE front", "Side-steps on every 'la'", "cut"),
        (("line", "CHORUS", 6), "LOW WIDE", "Big group jump on the last word of the chorus", "cut"),
     ]},
    {"id": "S04", "name": "Elephant verse", "section": "ELEPHANT", "cast": ["elephant"],
     "background_cast": ["monkey", "lion", "rabbit"], "shots": [
        (("line", "ELEPHANT", 1), "MEDIUM, elephant walks to centre", "Proud, cute walk to centre stage", "whip_pan"),
        (("line", "ELEPHANT", 2), "CLOSE-UP", "Trunk swings left-right", "cut"),
        (("line", "ELEPHANT", 3), "MEDIUM by a small pond", "Trunk draws water, stomps on each 'splash' word", "cut"),
        (("line", "ELEPHANT", 4), "WIDE", "Gentle sparkly fountain; friends giggle under the drops (no flashing)", "cut"),
        (("line", "ELEPHANT", 5), "MEDIUM", "Three splash-stomps on the 'splash' words (word-timed)", "cut"),
        (("line", "ELEPHANT", 6), "WIDE", "Elephant dances, friends clap on each cheer", "cut"),
     ]},
    {"id": "S05", "name": "Monkey verse", "section": "MONKEY", "cast": ["monkey"],
     "background_cast": ["elephant", "lion", "rabbit"], "shots": [
        (("line", "MONKEY", 1), "LOW ANGLE up a tree", "Monkey swings safely on a low vine", "whip_pan"),
        (("line", "MONKEY", 2), "MEDIUM", "Lands on soft grass, peels and bites a banana", "cut"),
        (("line", "MONKEY", 3), "SIDE MEDIUM", "One step forward, two steps back (word-timed)", "cut"),
        (("line", "MONKEY", 4), "MEDIUM front", "Bounces down and up on the 'down/up' words", "cut"),
        (("line", "MONKEY", 5), "MEDIUM, camera bobs gently", "Up/down bounces on each 'up' and 'down' word", "cut"),
        (("line", "MONKEY", 6), "WIDE", "Monkey dances backwards, friends follow", "cut"),
     ]},
    {"id": "S06", "name": "Lion verse", "section": "LION", "cast": ["lion"],
     "background_cast": ["elephant", "monkey", "rabbit"], "shots": [
        (("line", "LION", 1), "LOW MEDIUM", "Proud but sweet walk in", "whip_pan"),
        (("line", "LION", 2), "CLOSE-UP", "Tiny cute roar, mane fluffs (no teeth, no scary face)", "cut"),
        (("line", "LION", 3), "MEDIUM", "Two playful mini-roars on the 'roar' words; friends giggle", "cut"),
        (("line", "LION", 4), "WIDE", "Lion beckons friends to dance", "cut"),
        (("line", "LION", 5), "WIDE overhead-ish", "Turn right on 'right', left on 'left' (word-timed)", "cut"),
        (("line", "LION", 6), "WIDE group", "Everyone sways with the lion", "cut"),
     ]},
    {"id": "S07", "name": "Rabbit verse", "section": "RABBIT", "cast": ["rabbit"],
     "background_cast": ["elephant", "monkey", "lion"], "shots": [
        (("line", "RABBIT", 1), "LOW tracking, ground level", "Rabbit hops in on each 'jump' word (word-timed)", "whip_pan"),
        (("line", "RABBIT", 2), "CLOSE-UP", "Munches carrot on the 'munch' words", "cut"),
        (("line", "RABBIT", 3), "CLOSE-UP", "Ears wiggle", "cut"),
        (("line", "RABBIT", 4), "MEDIUM", "Two hops + dance", "cut"),
        (("line", "RABBIT", 5), "WIDE", "Three hops on the 'hop' words, flowers bounce, small turn", "cut"),
        (("line", "RABBIT", 6), "WIDE group", "Friends join the rabbit's fun", "cut"),
     ]},
    {"id": "S08", "name": "Final chorus - everybody dances", "section": "FINAL CHORUS",
     "cast": ["elephant", "monkey", "lion", "bear", "rabbit"], "shots": [
        (("line", "FINAL CHORUS", 1), "QUICK CLOSE-UPS (word-timed)", "Elephant and monkey each pop a dance move as named", "cross_dissolve"),
        (("line", "FINAL CHORUS", 2), "QUICK CLOSE-UPS (word-timed)", "Lion and rabbit dance - the bear joins the group dance", "cut"),
        (("line", "FINAL CHORUS", 3), "WIDE front", "All raise arms/paws", "cut"),
        (("line", "FINAL CHORUS", 4), "TOP-DOWN circle", "Circle dance round and round", "cut"),
        (("line", "FINAL CHORUS", 5), "WIDE", "Clap on 'clap', shake feet on the next line", "cut"),
        (("line", "FINAL CHORUS", 6), "MEDIUM group", "Laughing dance, gentle bubbles", "cut"),
        (("line", "FINAL CHORUS", 7), "WIDE, slow orbit", "Side-steps on 'la'; soft confetti; jump on the last word", "cut"),
        (("line", "FINAL CHORUS", 9), "LOW WIDE", "Sung repeat of the 'la' line - bigger steps, more confetti", "cut"),
        (("line", "FINAL CHORUS", 10), "WIDE", "Final group jump, end facing camera smiling", "cut"),
     ]},
    {"id": "S09", "name": "Goodbye at sunset", "section": "OUTRO",
     "cast": ["elephant", "monkey", "lion", "rabbit"], "shots": [
        (("line", "OUTRO", 1), "MEDIUM group, warm sunset light", "All wave on 'bye-bye'", "cross_dissolve"),
        (("line", "OUTRO", 2), "WIDE, slow pull-back", "Rainbow appears over the clearing", "cut"),
        (("line", "OUTRO", 3), "MEDIUM", "Friends hug and laugh", "cut"),
        (("line", "OUTRO", 4), "WIDE pull-back", "Final wave; centre space for the closing title", "cut"),
     ]},
    {"id": "S10", "name": "End card", "section": "ENDING", "cast":
     ["elephant", "monkey", "lion", "rabbit"], "shots": [
        (("t", None), "WIDE sunset, very slow drift", "Closing title; gentle fade to black after the music", "cross_dissolve"),
     ]},
]

SECTION_ORDER = ["LEAD_IN", "INTRO", "CHORUS", "ELEPHANT", "MONKEY", "LION",
                 "RABBIT", "FINAL CHORUS", "OUTRO", "ENDING"]


def frame(t, fps):
    return int(round(t * fps)) + 1


def main():
    an = json.loads((A / "song_analysis.json").read_text())
    lines = json.loads((A / "lyrics_alignment_dtw.json").read_text())
    words = json.loads((A / "transcript_dtw.json").read_text())
    corr = json.loads((A / "lyrics_corrections.json").read_text())
    fps = RENDER["fps"]
    beats, downbeats = an["beats"], an["downbeats"]
    # container duration from ffprobe (decoded-sample count is ~0.06 s shorter)
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(ROOT / RENDER["audio_file"])], capture_output=True, text=True, check=True).stdout)

    # ---- number lines per section and apply corrections -----------------
    count = {}
    for ln in lines:
        count[ln["section"]] = count.get(ln["section"], 0) + 1
        ln["line"] = count[ln["section"]]
        ln.pop("heard", None)
    for fx in corr["line_fixes"]:
        for ln in lines:
            if ln["section"] == fx["section"] and ln["line"] == fx["line"]:
                for k in ("start", "end", "status"):
                    if k in fx:
                        ln[k] = fx[k]
                ln["note"] = fx["why"]
    for ex in corr["extra_lines"]:
        if ex["section"] == "ENDING":
            continue
        n = count[ex["section"]] = count[ex["section"]] + 1
        lines.append({"section": ex["section"], "line": n, "text": ex["text"],
                      "start": ex["start"], "end": ex["end"], "status": ex["status"],
                      "confidence": None, "note": ex["why"], "repeat": True})
    lines.sort(key=lambda l: (SECTION_ORDER.index(l["section"]), l["line"]))

    def line_start(sec, n):
        for l in lines:
            if l["section"] == sec and l["line"] == n:
                return l["start"]
        raise KeyError((sec, n))

    def snap(t):
        """Nearest beat at or just before t (cuts land on the beat)."""
        i = bisect_right(beats, t + 0.12) - 1
        return beats[i] if i >= 0 and t - beats[i] < 0.45 else t

    # ---- sections ---------------------------------------------------------
    starts = {"LEAD_IN": 0.0}
    for sec in SECTION_ORDER[1:-1]:
        starts[sec] = min(l["start"] for l in lines if l["section"] == sec and l["start"] is not None)
    starts["INTRO"] = corr["vocal_start"]
    starts["ENDING"] = corr["vocal_end"]
    sections = []
    for i, sec in enumerate(SECTION_ORDER):
        s = 0.0 if sec == "LEAD_IN" else snap(starts[sec])
        e = duration if i == len(SECTION_ORDER) - 1 else snap(starts[SECTION_ORDER[i + 1]])
        sections.append({"name": sec, "start": round(s, 3), "end": round(e, 3),
                         "frame_start": frame(s, fps), "frame_end": frame(e, fps) - 1,
                         "bars": round((e - s) / (4 * an["beat_period_s"]), 2)})
    sec_by = {s["name"]: s for s in sections}

    # ---- word cues & animal mentions ---------------------------------------
    def section_at(t):
        for s in sections:
            if s["start"] <= t < s["end"]:
                return s["name"]
        return sections[-1]["name"]

    cues, mentions = [], []
    for w in words:
        txt = w["w"].replace(" ", "")
        if not txt:
            continue
        if txt in ANIMAL_WORDS:
            mentions.append({"t": w["t0"], "frame": frame(w["t0"], fps),
                             "animal": ANIMAL_WORDS[txt], "word": txt,
                             "section": section_at(w["t0"])})
        for key, cue in CUE_WORDS:
            if cue_match(key, txt) and (cue != "la_step" or txt in LA_WORDS) and \
                    (cue != "cheer" or txt in CHEER_WORDS):
                cues.append({"t": round(w["t0"], 3), "frame": frame(w["t0"], fps),
                             "cue": cue, "word": txt, "section": section_at(w["t0"])})
                break
    # la-steps alternate left / right
    side = 0
    for c in cues:
        if c["cue"] == "la_step":
            c["side"] = "left" if side % 2 == 0 else "right"
            side += 1

    # ---- scenes & shots -----------------------------------------------------
    scenes = []
    for sc in SCENES:
        sec = sec_by[sc["section"]]
        shot_starts = []
        for anchor, *_ in sc["shots"]:
            if anchor[0] == "t":
                t = sec["start"] if anchor[1] is None else anchor[1]
            else:
                t = line_start(anchor[1], anchor[2])
                t = sec["start"] if t is None else snap(t)
            shot_starts.append(max(t, sec["start"]))
        shot_starts[0] = sec["start"]
        shots = []
        for k, (anchor, cam, action, trans) in enumerate(sc["shots"]):
            s = shot_starts[k]
            e = shot_starts[k + 1] if k + 1 < len(shot_starts) else sec["end"]
            shots.append({"id": f"{sc['id']}_{k + 1:02d}", "start": round(s, 3), "end": round(e, 3),
                          "frame_start": frame(s, fps), "frame_end": frame(e, fps) - 1,
                          "camera": cam, "action": action, "transition_in": trans,
                          "lyric": None if anchor[0] == "t" else
                          next(l["text"] for l in lines if l["section"] == anchor[1] and l["line"] == anchor[2])})
        scenes.append({"id": sc["id"], "name": sc["name"], "section": sc["section"],
                       "start": sec["start"], "end": sec["end"],
                       "frame_start": sec["frame_start"], "frame_end": sec["frame_end"],
                       "cast": sc["cast"], "background_cast": sc.get("background_cast", []),
                       "shots": shots,
                       "cues": [c for c in cues if c["section"] == sc["section"]]})

    timeline = {
        "title": "Jungle Animal Dance Party",
        "status": "DRAFT - awaiting storyboard approval",
        "render": RENDER,
        "audio": {"file": RENDER["audio_file"], "duration": duration,
                  "vocal_start": corr["vocal_start"], "vocal_end": corr["vocal_end"],
                  "music_end": corr["music_end"]},
        "total_frames": int(round(duration * fps)),
        "tempo_bpm": an["tempo_bpm"], "beat_period_s": an["beat_period_s"],
        "beats": [{"t": b, "frame": frame(b, fps), "downbeat": b in downbeats} for b in beats],
        "cast": CAST,
        "mentions": mentions,
        "sections": sections,
        "lyrics": lines,
        "scenes": scenes,
        "uncertain": [l for l in lines if l["status"] != "ok"] +
                      [e for e in corr["extra_lines"] if e["status"] != "ok"],
    }
    (ROOT / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=1))
    write_storyboard(timeline)
    for s in sections:
        print(f"{s['name']:<13} {s['start']:7.2f}-{s['end']:7.2f}  frames {s['frame_start']:>4}-{s['frame_end']:<4}  {s['bars']:5.2f} bars")
    print(f"{len(scenes)} scenes, {sum(len(s['shots']) for s in scenes)} shots, {len(cues)} word cues, "
          f"{timeline['total_frames']} frames @ {fps} fps")
    print("wrote timeline.json and STORYBOARD.md")


def mmss(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def write_storyboard(tl):
    o = []
    o.append("# Jungle Animal Dance Party — Storyboard (DRAFT, awaiting approval)\n")
    o.append(f"Generated by `pipeline/build_timeline.py` from the actual song. Song is used unchanged.  ")
    o.append(f"Duration **{tl['audio']['duration']:.3f} s** · tempo **{tl['tempo_bpm']} BPM** "
             f"(1 bar = {4 * tl['beat_period_s']:.2f} s) · render plan **{tl['render']['width']}x"
             f"{tl['render']['height']}, {tl['render']['fps']} fps, EEVEE** · {tl['total_frames']} frames.\n")
    o.append("Visual style and character designs are **not final** — this storyboard covers timing, "
             "staging, camera and choreography only.\n")
    o.append("## Cast — every animal heard in the audio\n")
    o.append("| Character | Tier | Word | Heard at (s) | Role |\n|---|---|---|---|---|")
    for k, c in tl["cast"].items():
        ts = ", ".join(f"{m['t']:.1f}" for m in tl["mentions"] if m["animal"] == k)
        o.append(f"| {k} | {c['tier']} | {c['word']} | {ts} | {c['role']} |")
    o.append("\n## Song structure\n")
    o.append("| Section | Time | Frames (24 fps) | Bars |\n|---|---|---|---|")
    for s in tl["sections"]:
        o.append(f"| {s['name']} | {mmss(s['start'])}–{mmss(s['end'])} | {s['frame_start']}–{s['frame_end']} | {s['bars']} |")
    o.append("\n## Scenes and shots\n")
    o.append("Transitions: `cut` on the beat · `whip_pan` (fast camera swish, no flash) between animal verses · "
             "`cross_dissolve` (0.5 s) into the final chorus and goodbye · fades at start and end.\n")
    for sc in tl["scenes"]:
        o.append(f"### {sc['id']} · {sc['name']} — {mmss(sc['start'])}–{mmss(sc['end'])} "
                 f"(frames {sc['frame_start']}–{sc['frame_end']})")
        cast = ", ".join(sc["cast"]) or "—"
        bg = f" · background: {', '.join(sc['background_cast'])}" if sc["background_cast"] else ""
        o.append(f"Cast: {cast}{bg}\n")
        o.append("| Shot | Time | Lyric | Camera | Action | In |\n|---|---|---|---|---|---|")
        for sh in sc["shots"]:
            o.append(f"| {sh['id']} | {sh['start']:.2f}–{sh['end']:.2f} | {sh['lyric'] or '(music)'} | "
                     f"{sh['camera']} | {sh['action']} | {sh['transition_in']} |")
        if sc["cues"]:
            cl = ", ".join(f"{c['cue']}@{c['t']:.2f}" for c in sc["cues"])
            o.append(f"\nWord-synced cues: {cl}\n")
        o.append("")
    o.append("## Lyric timings to confirm\n")
    o.append("| Section | Line | Lyric | Time (s) | Status | Why |\n|---|---|---|---|---|---|")
    for l in tl["uncertain"]:
        t = f"{l['start']:.2f}–{l['end']:.2f}" if l.get("start") is not None else "not heard"
        o.append(f"| {l['section']} | {l.get('line', '')} | {l['text']} | {t} | {l['status']} | "
                 f"{l.get('note') or l.get('why', '')} |")
    o.append("\n## Always-on sync rules (all scenes)\n")
    o.append("- Body bounce on every beat; bigger accent on each bar downbeat.")
    o.append("- Ear/tail/trunk follow-through half a beat after the body.")
    o.append("- Blinks every 3–5 s, never on a cue word; never during close-up lyric words.")
    o.append("- Jumps and stomps land exactly on the cue word frame.")
    o.append("- Background friends always dance lightly so every scene feels like a party.")
    o.append("- The bear (supporting) appears only in the CHORUS and FINAL CHORUS group dances.")
    o.append("- Child-safe: no scary faces or teeth, no flashing lights, no dangerous imitation.")
    (ROOT / "STORYBOARD.md").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
