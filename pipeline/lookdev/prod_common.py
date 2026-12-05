"""
Shared production layer for the full video (scene-by-scene, resumable).

Frames are numbered globally (frame = round(t * 24) + 1, as in timeline.json) and written to
output/production/frames/f_####.png, so any scene range can be (re)rendered and resumed
independently; existing frames are skipped. Assembly uses FFmpeg + the original song named in timeline.json.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animals as A                           # noqa: E402
import animate_elephant_test as AET           # noqa: E402
import animate_group_test as AGT              # noqa: E402
import elephant as E                          # noqa: E402
import environments as ENV                    # noqa: E402
import lib                                    # noqa: E402

ROOT = HERE.parents[1]
FPS = 24
OUT = ROOT / "output" / "production"
FRAMES = OUT / "frames"
TL = json.loads((ROOT / "timeline.json").read_text())
SONG = ROOT / TL["audio"]["file"]             # the song timeline.json was built from (used unchanged)
BEATS = np.array([b["t"] for b in TL["beats"]])
DOWN = set(b["t"] for b in TL["beats"] if b["downbeat"])


def T(f):
    return (f - 1) / FPS


def F(t):
    return int(round(t * FPS)) + 1


def ss(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def pulse(t, t0, a=0.05, d=0.18):
    if t < t0 - a:
        return 0.0
    return ss((t - (t0 - a)) / a) if t < t0 else math.exp(-(t - t0) / d)


def beat(t):
    """(index, phase 0-1, is downbeat, beat length)"""
    i = int(np.searchsorted(BEATS, t, side="right") - 1)
    i = max(0, min(i, len(BEATS) - 2))
    L = BEATS[i + 1] - BEATS[i]
    return i, (t - BEATS[i]) / L, BEATS[i] in DOWN, L


# --------------------------------------------------------------------------
# vocals -> mouth opening
# --------------------------------------------------------------------------
def vocal_envelope():
    """Per-frame 0..1 singing envelope from the voice band of the original song,
    gated to sung lyric lines so instruments don't flap the mouths."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SONG), "-af", "highpass=f=280,lowpass=f=3200",
                          "-ac", "1", "-ar", "24000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32)
    hop = 24000 // FPS
    n = len(y) // hop
    rms = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1))
    env = np.clip((rms / np.percentile(rms, 96) - 0.25) / 0.75, 0, 1)
    sung = np.zeros(n)
    for l in TL["lyrics"]:
        if l.get("start") is not None:
            sung[F(l["start"]) - 1:F(l["end"]) + 1] = 1
    env = env * np.convolve(sung, np.ones(5) / 5, mode="same")[:n]
    sm = np.convolve(env, [0.25, 0.5, 0.25], mode="same")           # soften jitter
    return np.r_[sm, np.zeros(10)]


def add_mouth_key(body):
    """Shape key that drops the lower lip/jaw around the cut mouth (found via mouth material)."""
    me = body.data
    mi = next(i for i, m in enumerate(me.materials) if m and "Mouth" in m.name)
    idx = {v for p in me.polygons if p.material_index == mi for v in p.vertices}
    co = np.array([me.vertices[i].co[:] for i in idx])
    c = co.mean(0)
    rad = max(np.ptp(co[:, 0]) * 0.75, 0.06)
    if not me.shape_keys:
        body.shape_key_add(name="Basis")
    k = body.shape_key_add(name="mouth_open")
    allco = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", allco)
    allco = allco.reshape(-1, 3)
    d = np.linalg.norm((allco - c) / np.array([1.0, 1.4, 1.0]), axis=1)
    below = np.clip((c[2] + 0.01 - allco[:, 2]) / 0.03, 0, 1)
    w = np.clip(1 - d / rad, 0, 1) ** 1.5 * below
    new = allco.copy()
    new[:, 2] -= w * rad * 0.45
    new[:, 1] += w * rad * 0.10
    k.data.foreach_set("co", new.ravel())
    return k


# --------------------------------------------------------------------------
# scene + characters
# --------------------------------------------------------------------------
def setup(name):
    sc = lib.new_scene(name)
    env = lib.collection(sc, "Environment")
    rigc = lib.collection(sc, "CameraLights")
    info = ENV.build_G(sc, env)
    return sc, env, rigc, info


def add_characters(sc, info, start):
    """start: {kind: (x, y)} -> chars dict (root, rig, S, mouth key)."""
    h = lambda x, y: float(info["height_fn"](x, y))
    chars = {}
    for kind, (x, y) in start.items():
        coll = lib.collection(sc, f"C_{kind}")
        loc = (x, y, h(x, y))
        if kind == "elephant":
            ch = E.build_elephant(coll, "F", loc=loc, gaze=(0, -1, 0.08))
            rig = AET.build_rig(sc, ch)
        else:
            ch = A.build_animal(coll, kind, loc=loc, gaze=(0, -1, 0.08))
            rig = AGT.rig_biped(sc, kind, ch, coll)
        chars[kind] = dict(root=ch["root"], rig=rig, S=ch["root"].scale.x, h=h, mouth=add_mouth_key(ch["body"]))
    return chars


def key_root(c, f, pos, yaw, sq=0.0, hop=0.0, visible=True):
    r, S = c["root"], c["S"] if visible else 0.001
    r.location = Vector((pos[0], pos[1], c["h"](pos[0], pos[1]) + hop * c["S"]))
    r.rotation_euler.z = yaw
    r.scale = (S * (1 + 0.5 * sq), S * (1 + 0.5 * sq), S * (1 - sq))
    r.keyframe_insert("location", frame=f)
    r.keyframe_insert("rotation_euler", index=2, frame=f)
    r.keyframe_insert("scale", frame=f)


def key_face(c, f, blink=0.0, squint=0.0, brow=0.0, mouth=0.0):
    for eye in c["rig"]["eyes"]:
        eye.scale = (1, 1, max(0.08, 1 - squint - 0.92 * blink))
        eye.keyframe_insert("scale", index=2, frame=f)
    for b in c["rig"]["brows"]:
        b.location = (0, 0, 0.022 * brow)
        b.keyframe_insert("location", index=2, frame=f)
    c["mouth"].value = min(1.0, mouth)
    c["mouth"].keyframe_insert("value", frame=f)


def key_bones(c, f, **bones):
    """bones: name=(loc or None, rot) in bone local space."""
    pb = c["rig"]["arm"].pose.bones
    for name, (loc, rot) in bones.items():
        if loc is not None:
            pb[name].location = loc
            pb[name].keyframe_insert("location", frame=f)
        pb[name].rotation_euler = rot
        pb[name].keyframe_insert("rotation_euler", frame=f)


def key_arms(c, f, left, right):
    for s, rot in ((-1, left), (1, right)):
        a = c["rig"]["arms"][s]
        a.rotation_euler = rot
        a.keyframe_insert("rotation_euler", frame=f)


def key_ears(c, f, flap, lift=0.0):
    for sgn, ear in c["rig"]["ears"]:
        ear.rotation_euler = (0, -sgn * lift, sgn * flap)
        ear.keyframe_insert("rotation_euler", frame=f)


def face_audience(pos, off=0.0, aud=(0, -7.0)):
    return math.atan2(aud[0] - pos[0], -(aud[1] - pos[1])) + off


# --------------------------------------------------------------------------
# ambient motion + cameras
# --------------------------------------------------------------------------
def ambient(sc, info, f0, f1):
    """Wind sway on grass/flowers/palms and flapping butterflies (reuses the style-F code)."""
    for i in range(3):                                       # let the shared butterfly code find wing materials
        m = bpy.data.materials.get(lib.PREFIX + f"G_Wing{min(i, 1)}")
        if m and not bpy.data.materials.get(lib.PREFIX + f"F_Wing{i}"):
            m.copy().name = lib.PREFIX + f"F_Wing{i}"
    AET.NF = f1
    AET.world_motion(sc, info)
    wind = bpy.data.objects.get(lib.PREFIX + "Wind")
    tex = bpy.data.textures.get(lib.PREFIX + "WindTex")
    h = info["height_fn"]
    for name, strength in (("G_Grass", 0.05), ("G_Daisies", 0.06)):
        ob = sc.objects.get(lib.PREFIX + name)
        if not ob:
            continue
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        w = np.clip((co[:, 2] - h(co[:, 0], co[:, 1])) / 0.25, 0, 1) ** 1.4
        vg = ob.vertex_groups.new(name="wind")
        q = np.round(w * 10) / 10
        for v in np.unique(q):
            if v > 0:
                vg.add(np.nonzero(q == v)[0].tolist(), float(v), "REPLACE")
        for ax, k in (("X", 1.0), ("Y", 0.7)):
            d = ob.modifiers.new("wind" + ax, "DISPLACE")
            d.texture, d.texture_coords, d.texture_coords_object = tex, "OBJECT", wind
            d.direction, d.strength, d.mid_level, d.vertex_group = ax, strength * k, 0.5, "wind"


def cameras(sc, coll, shots):
    """shots: [(t_start, t_end, path, lens, fstop)] -> markers. path = [(pos, target) at start, at end]
    or timed waypoints [(t, pos, target), ...]."""
    first = None
    for n, (a, b, path, lens, fstop) in enumerate(shots):
        fa, fb = F(a), F(b)
        cd = bpy.data.cameras.new(lib.PREFIX + f"Cam{n:02d}")
        cd.lens, cd.clip_start, cd.clip_end = lens, 0.05, 400
        cd.dof.use_dof, cd.dof.aperture_fstop = True, fstop
        cam = lib.link(bpy.data.objects.new(lib.PREFIX + f"Cam{n:02d}", cd), coll)
        tgt = lib.link(bpy.data.objects.new(lib.PREFIX + f"Cam{n:02d}_T", None), coll)
        keys = [(F(k[0]), k[1], k[2]) for k in path] if len(path[0]) == 3 else \
            [(fa, *path[0]), (max(fb - 1, fa + 1), *path[1])]          # timed waypoints or start/end
        for fr, cp, tp in keys:
            cam.location, tgt.location = Vector(cp), Vector(tp)
            cam.keyframe_insert("location", frame=fr)
            tgt.keyframe_insert("location", frame=fr)
        con = cam.constraints.new("TRACK_TO")
        con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
        cd.dof.focus_object = tgt
        sc.timeline_markers.new(f"Cam{n:02d}", frame=fa).camera = cam
        first = first or cam
    sc.camera = first


# --------------------------------------------------------------------------
# render (resumable) + mux
# --------------------------------------------------------------------------
def finish_and_render(sc, info, f0, f1, name, args):
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=24, volumes=False)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    sc.frame_start, sc.frame_end, sc.render.fps = f0, f1, FPS
    AET.T0 = 0.0
    AET.add_song_to_timeline(sc)                       # song aligned: frame 1 = 0.000 s
    FRAMES.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{name}.blend"), copy=True)
    with bpy.context.temp_override(scene=sc):
        if "--frames" in args:
            for fr in [int(x) for x in args[args.index("--frames") + 1].split(",")]:
                sc.frame_set(fr)
                sc.render.filepath = str(OUT / "tests" / f"{name}_f{fr:04d}.png")
                bpy.ops.render.render(write_still=True, scene=sc.name)
        elif "--render" in args:
            sc.render.filepath = str(FRAMES / "f_####")
            sc.render.use_overwrite, sc.render.use_placeholder = False, True   # resumable
            bpy.ops.render.render(animation=True, scene=sc.name)
            print(f"[prod] {name}: frames {f0}-{f1} rendered")


VIDEO_CODECS = {   # final master: libx264 (best quality); previews: Apple VideoToolbox (3.8x faster on M1)
    "final": ["-c:v", "libx264", "-preset", "slow", "-crf", "17"],
    "preview": ["-c:v", "h264_videotoolbox", "-q:v", "70", "-allow_sw", "1"],
}


def push_to_nla(objects, label):
    """Turn each object's keyed action into a named, reusable NLA strip (e.g. 'monkey_chorus_clap')."""
    for ob in objects:
        ad = ob.animation_data
        if not ad or not ad.action:
            continue
        act = ad.action
        act.name = f"{label}_{ob.name.replace(lib.PREFIX, '')}"
        act.use_fake_user = True                      # keep it in the file for reuse in other scenes/songs
        track = ad.nla_tracks.new()
        track.name = label
        track.strips.new(act.name, int(act.frame_range[0]), act)
        ad.action = None


def mux(f0, f1, out, quality="final"):
    """Frames f0..f1 + the matching song segment -> MP4 (plain python). quality: final | preview."""
    t0, dur = T(f0), (f1 - f0 + 1) / FPS
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-start_number", str(f0),
                    "-i", str(FRAMES / "f_%04d.png"), "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(SONG),
                    "-map", "0:v", "-map", "1:a", "-frames:v", str(f1 - f0 + 1), *VIDEO_CODECS[quality],
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    str(out)], check=True)
    print("wrote", out)
