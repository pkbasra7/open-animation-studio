"""
10-second GROUP dance test on the chorus (song 24.404 -> 34.404 s), dance stage G.

Reuses: build_G stage, elephant + rig (animate_elephant_test.build_rig), animals.build_animal,
lib render settings. New: a small biped rig, formations, per-character signature moves,
interactions, 8 camera shots, balloons and falling confetti.

  blender -b --python pipeline/lookdev/animate_group_test.py -- --frames 20,70,110,150,200
  blender -b --python pipeline/lookdev/animate_group_test.py -- --render
  python3 pipeline/lookdev/animate_group_test.py --mux
"""
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W0, DUR, FPS = 24.404, 10.0, 24
NF = int(DUR * FPS)
OUT = ROOT / "output" / "group_test"
CLIP = OUT / "group_dance_chorus_test_720p.mp4"

if "--mux" in sys.argv:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(OUT / "frames" / "f_%04d.png"),
                    "-ss", f"{W0:.3f}", "-t", f"{DUR:.3f}", "-i", str(ROOT / "assets" / "audio" / "song.mp3"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-af", f"afade=t=in:d=0.15,afade=t=out:st={DUR - 0.4:.2f}:d=0.4",
                    "-movflags", "+faststart", "-shortest", str(CLIP)], check=True)
    print("wrote", CLIP)
    sys.exit(0)

sys.path.insert(0, str(HERE))
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animals as A                           # noqa: E402
import animate_elephant_test as AET           # noqa: E402
import elephant as E                          # noqa: E402
import environments as ENV                    # noqa: E402
import lib                                    # noqa: E402

BEATS = AET.BEATS
DOWN = set(AET.DOWN.tolist())
CLAPS = [24.961, 25.496, 26.053]
SPIN = (25.25, 25.85)
NAMES = {"elephant": 26.32, "monkey": 26.75, "lion": 27.33, "bear": 27.98}
HIGH_FIVE, BELLY_BUMP = 29.327, 29.861
LA = [30.64, 30.93, 31.22, 31.51, 31.80, 32.09]
JUMP = (33.45, 33.70, 34.226, 0.34)           # crouch, take-off, land (beat), height
AUD = Vector((0, -7.0, 0))
KINDS = ["elephant", "monkey", "rabbit", "lion", "bear"]
FORM = {   # formation keys (song s, (x, y)): arc -> pairs -> V -> circle
    "elephant": [(24.4, (0, 0.85)), (28.7, (0, 0.85)), (29.0, (0, 1.0)), (30.4, (0, 1.0)), (30.75, (0, 0.15)),
                 (32.2, (0, 0.15)), (32.6, (0, 0.75))],
    "monkey": [(24.4, (-2.05, 0.35)), (28.6, (-2.05, 0.35)), (29.0, (-1.3, 0.0)), (30.4, (-1.3, 0.0)),
               (30.8, (-2.35, 1.45)), (32.2, (-2.35, 1.45)), (32.7, (-1.45, 1.05))],
    "rabbit": [(24.4, (-1.05, -0.15)), (28.6, (-1.05, -0.15)), (29.0, (-0.7, -0.3)), (30.4, (-0.7, -0.3)),
               (30.8, (-1.35, 0.9)), (32.2, (-1.35, 0.9)), (32.7, (-0.85, -0.25))],
    "lion": [(24.4, (1.1, -0.1)), (28.6, (1.1, -0.1)), (29.0, (0.72, -0.25)), (30.4, (0.72, -0.25)),
             (30.8, (1.35, 0.9)), (32.2, (1.35, 0.9)), (32.7, (0.85, -0.25))],
    "bear": [(24.4, (2.1, 0.4)), (28.6, (2.1, 0.4)), (29.0, (1.35, 0.0)), (30.4, (1.35, 0.0)),
             (30.8, (2.35, 1.45)), (32.2, (2.35, 1.45)), (32.7, (1.45, 1.05))],
}
PARTNER = {"monkey": "rabbit", "rabbit": "monkey", "lion": "bear", "bear": "lion"}
BLINKS = {"elephant": [25.0, 29.9], "monkey": [24.7, 28.9, 31.2], "rabbit": [26.0, 30.2],
          "lion": [25.7, 29.5, 32.3], "bear": [24.9, 28.4, 31.6]}


def ss(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def pulse(t, t0, a=0.05, d=0.18):
    if t < t0 - a:
        return 0.0
    return ss((t - (t0 - a)) / a) if t < t0 else math.exp(-(t - t0) / d)


def bump(t, a, b):
    return math.sin(math.pi * (t - a) / (b - a)) if a < t < b else 0.0


def beat_info(t):
    i = int(np.searchsorted(BEATS, t, side="right") - 1)
    return i, (t - BEATS[i]) / (BEATS[i + 1] - BEATS[i]), BEATS[i] in DOWN


def form_pos(kind, t):
    keys = FORM[kind]
    if t <= keys[0][0]:
        p = keys[0][1]
    else:
        p = keys[-1][1]
        for (ta, pa), (tb, pb) in zip(keys, keys[1:]):
            if ta <= t <= tb:
                s = ss((t - ta) / (tb - ta))
                p = (pa[0] + (pb[0] - pa[0]) * s, pa[1] + (pb[1] - pa[1]) * s)
                break
    p = Vector((p[0], p[1], 0))
    if kind in NAMES:                                      # step forward when named
        p += Vector((0, -0.45 * ss((t - (NAMES[kind] - 0.15)) / 0.25) * ss((NAMES[kind] + 0.75 - t) / 0.3), 0))
    if kind in ("lion", "bear"):                           # belly bump: lean in toward each other
        p.x += (0.11 if kind == "lion" else -0.11) * pulse(t, BELLY_BUMP, 0.2, 0.25)
    return p


def moving(kind, t):
    a = form_pos(kind, t - 0.05)
    b = form_pos(kind, t + 0.05)
    return min(1.0, (a - b).length / 0.05)


def hop_height(kind, t):
    i, ph, down = beat_info(t)
    beat = BEATS[i + 1] - BEATS[i]
    h = 0.0
    if JUMP[1] < t < JUMP[2]:
        s = (t - JUMP[1]) / (JUMP[2] - JUMP[1])
        return 4 * JUMP[3] * (0.75 if kind == "elephant" else 1.0) * s * (1 - s)
    if kind == "rabbit" and t < JUMP[0]:
        h = 0.13 * math.sin(math.pi * ph)                  # energetic hop every beat
    if kind == "monkey" and t < JUMP[0]:
        k = (t - BEATS[0]) / (2 * beat) % 1.0              # funny jump every 2 beats
        h = 0.17 * math.sin(math.pi * k)
        if abs(t - NAMES["monkey"]) < 0.35:
            h = 0.32 * math.cos(math.pi * (t - NAMES["monkey"]) / 0.7)
    if kind in ("lion", "bear") and t < JUMP[0]:
        h = 0.035 * math.sin(math.pi * ph)
    if kind != "elephant":
        h = max(h, 0.07 * math.sin(math.pi * ph * 2) * moving(kind, t))   # hop-steps while travelling
    return max(h, 0.0)


def yaw_at(kind, t, base_off):
    p = form_pos(kind, t)
    d = AUD - p
    y = math.atan2(d.x, -d.y) + base_off
    if kind in PARTNER and 29.0 <= t <= 30.45:              # pairs face each other
        q = form_pos(PARTNER[kind], t) - p
        yp = math.atan2(-q.x, q.y)
        w = ss((t - 29.0) / 0.25) * ss((30.45 - t) / 0.25)
        y = y + (math.atan2(math.sin(yp - y), math.cos(yp - y))) * w
    y += 2 * math.pi * ss((t - SPIN[0]) / (SPIN[1] - SPIN[0]))
    return y


# ==========================================================================
# biped rig (monkey, rabbit, lion, bear)
# ==========================================================================
def rig_biped(sc, kind, ani, coll):
    root, body = ani["root"], ani["body"]
    saved = root.matrix_world.copy()
    root.matrix_world = Matrix.Identity(4)
    ad = bpy.data.armatures.new(lib.PREFIX + kind + "Rig")
    arm = bpy.data.objects.new(lib.PREFIX + kind + "Rig", ad)
    coll.objects.link(arm)
    arm.parent = root
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl, active_object=arm, object=arm):
        vl.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = ad.edit_bones
        def bone(n, h, t, par=None):
            b = eb.new(n)
            b.head, b.tail = Vector(h), Vector(t)
            b.align_roll(Vector((0, -1, 0)))
            if par:
                b.parent = eb[par]
        bone("body", (0, 0, 0.25), (0, 0, 0.62))
        bone("head", (0, 0, 0.62), (0, -0.02, 1.35), "body")
        for s, n in ((-1, "L"), (1, "R")):
            bone("leg_" + n, (0.13 * s, 0, 0.30), (0.13 * s, 0, 0.0))
        bpy.ops.object.mode_set(mode="OBJECT")
    P = np.empty(len(body.data.vertices) * 3)
    body.data.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    z, x = P[:, 2], P[:, 0]
    sm = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
    W = {"head": sm((z - 0.58) / 0.14)}
    legw = sm((0.32 - z) / 0.14)
    W["leg_L"], W["leg_R"] = legw * sm((0.03 - x) / 0.06), legw * sm((x + 0.03) / 0.06)
    W["body"] = np.clip(1 - W["head"] - W["leg_L"] - W["leg_R"], 0, 1)
    for n, w in W.items():
        vg = body.vertex_groups.new(name=n)
        q = np.round(w * 20) / 20
        for v in np.unique(q):
            if v > 0:
                vg.add(np.nonzero(q == v)[0].tolist(), float(v), "REPLACE")
    body.modifiers.new("rig", "ARMATURE").object = arm

    def attach(ob, bn):
        b = ad.bones[bn]
        basis = ob.matrix_basis.copy()
        ob.parent, ob.parent_type, ob.parent_bone = arm, "BONE", bn
        ob.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
        ob.matrix_basis = basis

    def offset(name, design, bn, children):
        piv = bpy.data.objects.new(lib.PREFIX + name + "_Pivot", None)
        coll.objects.link(piv)
        piv.matrix_basis = design
        attach(piv, bn)
        an = bpy.data.objects.new(lib.PREFIX + name, None)
        coll.objects.link(an)
        an.parent = piv
        for o in children:
            basis = o.matrix_basis.copy()
            o.parent, o.matrix_parent_inverse = an, Matrix.Identity(4)
            o.matrix_basis = design.inverted() @ basis
        return an

    pre = lib.PREFIX + kind + "_"
    objs = [o for o in coll.objects if o not in (root, body, arm) and o.name.startswith(pre)]
    rig = {"arm": arm, "eyes": [], "brows": [], "arms": {}}
    used = set()
    for sgn in (-1, 1):
        eye = bpy.data.objects[pre + f"Eye_{sgn:+d}"]
        c = eye.matrix_basis.to_translation()
        loc, rot, _ = eye.matrix_basis.decompose()
        grp = [eye] + [o for o in objs if o.name.startswith(pre + "EyeShine") and (o.matrix_basis.to_translation() - c).length < 0.15]
        grp += [o for o in objs if o.name.startswith(pre + f"Lash_{sgn:+d}")]
        rig["eyes"].append(offset(f"{kind}_Blink_{sgn:+d}", Matrix.LocRotScale(loc, rot, None), "head", grp))
        brow = bpy.data.objects[pre + f"Brow_{sgn:+d}"]
        rig["brows"].append(offset(f"{kind}_BrowLift_{sgn:+d}", Matrix.Translation(c + Vector((0, 0, 0.12))), "head", [brow]))
        armo = bpy.data.objects[pre + f"Arm_{sgn:+d}"]
        rig["arms"][sgn] = offset(f"{kind}_Shoulder_{sgn:+d}", Matrix.Translation((0.23 * sgn, -0.02, 0.62)), "body", [armo])
        used.update(grp + [brow, armo])
    for o in objs:
        if o in used or o.type == "EMPTY":
            continue
        attach(o, "body" if "_Tail" in o.name else "head")
    root.matrix_world = saved
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    return rig


# ==========================================================================
# per-frame animation
# ==========================================================================
def animate(sc, chars):
    for f in range(1, NF + 1):
        t = W0 + (f - 1) / FPS
        i, ph, down = beat_info(t)
        beat_hit = math.exp(-ph * 6) * (1.3 if down else 1.0)
        crouch = ss((t - JUMP[0]) / (JUMP[1] - JUMP[0])) if JUMP[0] < t < JUMP[1] else 0.0
        land = pulse(t, JUMP[2], 0.03, 0.14)
        cheer = ss((t - JUMP[2]) / 0.12)
        clap = max(pulse(t, c, 0.08, 0.12) for c in CLAPS)
        for kind, c in chars.items():
            root, rig, S = c["root"], c["rig"], c["S"]
            pb = rig["arm"].pose.bones
            h = hop_height(kind, t)
            named = pulse(t, NAMES.get(kind, -9), 0.12, 0.45)
            p = form_pos(kind, t)
            root.location = Vector((p.x, p.y, c["h"](p.x, p.y) + h * S))
            root.rotation_euler.z = yaw_at(kind, t, c["yaw_off"])
            sq = 0.04 * beat_hit * (h < 0.01) + 0.10 * crouch + 0.12 * land - 0.06 * (h > 0.02)
            root.scale = (S * (1 + 0.5 * sq), S * (1 + 0.5 * sq), S * (1 - sq))
            root.keyframe_insert("location", frame=f)
            root.keyframe_insert("rotation_euler", index=2, frame=f)
            root.keyframe_insert("scale", frame=f)
            sway = math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]))      # one side per beat
            if kind == "elephant":
                animate_elephant(pb, rig, t, ph, beat_hit, sway, named, crouch, h, cheer, f)
            else:
                animate_biped(kind, pb, rig, t, ph, beat_hit, sway, named, crouch, h, clap, cheer, f)
            # face: blinks + joyful squints
            blink = max([pulse(t, b, 0.05, 0.07) for b in BLINKS[kind]] + [0])
            squint = 0.5 * max(named, cheer * 0.8, land)
            for eye in rig["eyes"]:
                eye.scale = (1, 1, max(0.08, 1 - squint - 0.92 * blink))
                eye.keyframe_insert("scale", index=2, frame=f)
            for br in rig["brows"]:
                br.location = (0, 0, 0.02 * max(named, cheer, crouch))
                br.keyframe_insert("location", index=2, frame=f)


def animate_elephant(pb, rig, t, ph, beat_hit, sway, named, crouch, h, cheer, f):
    i = int(np.searchsorted(BEATS, t, side="right") - 1)
    beat = BEATS[i + 1] - BEATS[i]
    for leg in E.LEGS:                                       # rhythmic alternating stomps
        side = 1 if leg[1] == "R" else -1
        front = leg[0] == "F"
        mine = (i % 2 == 0) == (side > 0)
        lift = (0.13 if front else 0.06) * max(0.0, math.sin(math.pi * min(1, (ph + 0.45)))) if mine and ph > 0.55 else 0.0
        lift += 0.10 * crouch * 0 + (0.09 if front else 0.07) * min(1.0, h / 0.12)
        pb["leg_" + leg].location = (0, -lift, 0.03 * lift)
        pb["leg_" + leg].rotation_euler = (2.0 * lift if front else 0.0, 0, 0)
        pb["leg_" + leg].keyframe_insert("location", frame=f)
        pb["leg_" + leg].keyframe_insert("rotation_euler", frame=f)
    pb["body"].location = (0.05 * sway, -0.04 * beat_hit - 0.06 * crouch, 0)
    pb["body"].rotation_euler = (0.08 * crouch, 0.08 * math.sin((t - W0) * 2.5), -0.08 * sway)
    pb["head"].rotation_euler = (0.07 * beat_hit - 0.15 * named - 0.12 * cheer, 0.1 * math.sin((t - W0) * 1.7),
                                 0.08 * sway)
    for b in ("body", "head"):
        pb[b].keyframe_insert("location" if b == "body" else "rotation_euler", frame=f)
        pb[b].keyframe_insert("rotation_euler", frame=f)
    for k in range(5):                                       # big trunk swings (wave, lagging)
        side = (0.22 + 0.06 * k) * math.sin(math.pi * (t - BEATS[0]) / beat - k * 0.5)
        curl = -0.04 + 0.30 * named * (0.5 + 0.1 * k) + 0.18 * cheer + 0.05 * beat_hit
        pb[f"trunk{k}"].rotation_euler = (curl, 0, side)
        pb[f"trunk{k}"].keyframe_insert("rotation_euler", frame=f)
    pb["tail"].rotation_euler = (0, 0, 0.5 * math.sin((t - W0) * 8))
    pb["tail"].keyframe_insert("rotation_euler", frame=f)
    for sgn, ear in rig["ears"]:
        flap = 0.2 * math.sin(2 * math.pi * (ph - 0.3)) + 0.35 * named + 0.35 * cheer
        ear.rotation_euler = (0, -0.2 * sgn * cheer, sgn * flap)
        ear.keyframe_insert("rotation_euler", frame=f)


def animate_biped(kind, pb, rig, t, ph, beat_hit, sway, named, crouch, h, clap, cheer, f):
    air = min(1.0, h / 0.08)
    lean = bodyx = roll = twist = 0.0
    head = [0.06 * beat_hit, 0.0, 0.10 * sway]
    arms = {s: [0.15 * math.sin(math.pi * ph) - 0.2, 0.0, 0.0] for s in (-1, 1)}
    legs = {"L": 0.0, "R": 0.0}
    if kind == "monkey":                                     # funny jumps + clapping
        c = max(clap, pulse(t, BEATS[int(np.searchsorted(BEATS, t)) - 1], 0.04, 0.12) * (28.2 < t < 32.3))
        for s in (-1, 1):
            arms[s] = [-1.25 * max(c, 0.3) - 1.2 * named, 0, -0.38 * s * c]
        legs = {"L": 0.10 * air, "R": 0.10 * air}
        roll = 0.25 * air * math.sin((t - W0) * 9)
        head[2] += 0.2 * math.sin((t - W0) * 6)
    elif kind == "rabbit":                                   # energetic hopping
        for s in (-1, 1):
            arms[s] = [-0.7 - 0.3 * air, 0, -0.15 * s]
        legs = {"L": 0.07 * air, "R": 0.07 * air}
        head[1] = 0.15 * math.sin((t - W0) * 7)
        lean = -0.12 * air
    elif kind == "lion":                                     # playful paws + head shake (mane!)
        for s in (-1, 1):
            k = math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]) + (0 if s > 0 else math.pi))
            arms[s] = [-1.4 - 0.5 * k - 0.8 * named, 0, -0.2 * s]
        shake = max(named, 0.5 * (27.9 < t < 28.6) + 0.4 * (31.0 < t < 32.2))
        head[1] = 0.32 * shake * math.sin((t - W0) * 26)
    elif kind == "bear":                                     # side-to-side belly dance
        bodyx = 0.07 * sway * (1 + named)
        roll = -0.16 * sway * (1 + 0.5 * named)
        twist = 0.18 * math.sin((t - W0) * 5.8)
        for s in (-1, 1):
            arms[s] = [-0.4, -1.0 * s - 0.3 * s * sway * s, 0]
    if clap and kind != "monkey":
        for s in (-1, 1):
            arms[s] = [-1.25 * max(clap, 0.4), 0, -0.36 * s * clap]
    if kind in ("monkey", "rabbit") and abs(t - HIGH_FIVE) < 0.35:   # high five with partner
        w = pulse(t, HIGH_FIVE, 0.2, 0.15)
        arms[1 if kind == "monkey" else -1] = [-2.2 * w, 0, 0]
    if cheer:
        for s in (-1, 1):
            arms[s] = [arms[s][0] * (1 - cheer), -2.4 * s * cheer, 0]
    lean += 0.18 * crouch + (0.25 * pulse(t, BELLY_BUMP, 0.2, 0.2) if kind in ("lion", "bear") else 0)
    pb["body"].location = (bodyx, -0.03 * beat_hit * (1 - air) - 0.05 * crouch, 0)
    pb["body"].rotation_euler = (lean, twist, roll)
    pb["head"].rotation_euler = tuple(head)
    for n, lift in legs.items():
        pb["leg_" + n].location = (0, -lift, 0)
        pb["leg_" + n].rotation_euler = (1.5 * lift, 0, (0.4 if n == "L" else -0.4) * lift * (kind == "monkey"))
    for b in ("body", "head", "leg_L", "leg_R"):
        pb[b].keyframe_insert("rotation_euler", frame=f)
        if b != "head":
            pb[b].keyframe_insert("location", frame=f)
    for s, a in arms.items():
        rig["arms"][s].rotation_euler = a
        rig["arms"][s].keyframe_insert("rotation_euler", frame=f)


# ==========================================================================
# party: balloons + confetti; cameras
# ==========================================================================
def party(sc, coll, h):
    cols = ["#FF4B6E", "#FFC93C", "#3FB8FF", "#7ED957", "#B48CFF", "#FF8A3D"]
    bm_ = [lib.mat(f"Balloon{i}", c, rough=0.3, sss=0.25, sss_radius=(1, 0.5, 0.4), spec=0.5) for i, c in enumerate(cols)]
    string_m = lib.mat("BalloonString", "#FFFFFF", rough=0.7)
    rng = np.random.default_rng(3)
    for ci, (bx, by) in enumerate([(-3.7, 2.5), (3.9, 2.7), (-2.6, 4.3), (2.8, 4.5)]):
        gz = float(h(bx, by))
        for k in range(5):
            top = Vector((bx + rng.uniform(-0.45, 0.45), by + rng.uniform(-0.3, 0.3), gz + rng.uniform(1.7, 2.5)))
            mb = lib.MeshBuilder()
            mb.add(lib.sphere_template(24, 12), lib.mat4((0, 0, 0), scale=(0.2, 0.2, 0.25)), 0)
            mb.add(lib.cyl_template(8, 0.03, 0.012, 0.05), lib.mat4((0, 0, -0.29)), 0)
            mb.add(lib.path_tube_template(lib.catmull([(0, 0, -0.27), (0.05, 0, -0.9),
                                                        (bx - top.x, by - top.y, gz - top.z)], 16),
                                          np.full(16, 0.004), seg=4, caps=False), np.eye(4), 1)
            ob = mb.build(f"Balloon_{ci}_{k}", coll, [bm_[(ci * 5 + k) % len(cols)], string_m])
            ob.location = top
            ph = rng.uniform(0, 6.28)
            ob.driver_add("location", 2).driver.expression = f"{top.z:.3f}+0.05*sin(frame*0.09+{ph:.2f})"
            ob.driver_add("rotation_euler", 1).driver.expression = f"0.06*sin(frame*0.07+{ph:.2f})"
    # confetti: slow-falling, tumbling paper pieces (particles, pre-rolled so it is already falling)
    conf = bpy.data.collections.new(lib.PREFIX + "ConfettiPieces")
    for i, c in enumerate(cols):
        m = lib.mat(f"Confetti{i}", c, rough=0.6, sheen=0.2)
        mb = lib.MeshBuilder()
        mb.add(lib.T([(-0.02, -0.012, 0), (0.02, -0.012, 0), (0.02, 0.012, 0), (-0.02, 0.012, 0)], [(0, 1, 2, 3)]),
               np.eye(4), 0)
        piece = mb.build(f"ConfettiPiece{i}", conf, [m], smooth=False)
        piece.location = (0, 0, -50)
    me = bpy.data.meshes.new(lib.PREFIX + "ConfettiEmitter")
    bm = __import__("bmesh").new()
    __import__("bmesh").ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bm.to_mesh(me)
    bm.free()
    em = lib.link(bpy.data.objects.new(lib.PREFIX + "ConfettiEmitter", me), coll)
    em.location, em.scale = (0, 1.2, 4.6), (5.5, 4.0, 1)
    em.show_instancer_for_render = False
    em.modifiers.new("confetti", "PARTICLE_SYSTEM")
    ps = em.particle_systems[0].settings
    ps.type, ps.count, ps.frame_start, ps.frame_end, ps.lifetime = "EMITTER", 1400, -150, NF, 400
    ps.emit_from, ps.normal_factor, ps.factor_random = "FACE", 0.0, 0.15
    ps.render_type, ps.instance_collection, ps.use_collection_pick_random = "COLLECTION", conf, True
    ps.particle_size, ps.size_random = 1.0, 0.4
    ps.use_rotations, ps.rotation_mode, ps.rotation_factor_random = True, "NOR", 1.0
    ps.angular_velocity_mode, ps.angular_velocity_factor = "RAND", 5.0
    ps.brownian_factor, ps.effector_weights.gravity = 0.35, 0.035
    ps.use_rotation_instance = True


def cameras(sc, coll, chars):
    def head(kind, t):
        p = form_pos(kind, t)
        return Vector((p.x, p.y, chars[kind]["h"](p.x, p.y) + (1.0 if kind == "elephant" else 0.95) * chars[kind]["S"]))

    def cu(kind):
        hp = head(kind, NAMES[kind])
        dist = 2.6 if kind == "elephant" else 2.0           # measured from the head centre
        side = -0.5 if hp.x <= 0 else 0.5
        return [(hp + Vector((side, -dist, 0.05)), hp - Vector((0, 0.3 if kind == "elephant" else 0, 0.06))),
                (hp + Vector((side * 0.8, -dist + 0.25, 0.05)), hp - Vector((0, 0.3 if kind == "elephant" else 0, 0.06)))]

    shots = [  # (start, end, [(cam pos, target) at start, at end], lens, fstop)
        (24.404, 26.053, [(Vector((-3.9, -5.0, 1.9)), Vector((0, 0.45, 0.55))), (Vector((0.9, -6.0, 1.45)), Vector((0, 0.45, 0.6)))], 28, 5.6),
        (26.053, 26.61, cu("elephant"), 35, 2.8),
        (26.61, 27.144, cu("monkey"), 35, 2.8),
        (27.144, 27.701, cu("lion"), 35, 2.8),
        (27.701, 28.235, cu("bear"), 35, 2.8),
        (28.235, 30.418, [(Vector((-2.4, -3.7, 1.15)), Vector((-0.2, 0.2, 0.55))), (Vector((2.2, -3.7, 1.15)), Vector((0.2, 0.2, 0.55)))], 30, 4.0),
        (30.418, 32.044, [(Vector((0.9, -4.6, 0.5)), Vector((0, 0.7, 0.5))), (Vector((-0.9, -4.6, 0.5)), Vector((0, 0.7, 0.5)))], 26, 4.5),
        (32.044, W0 + DUR, [(Vector((0.0, -5.2, 2.0)), Vector((0, 0.45, 0.5))), (Vector((0.7, -6.9, 3.4)), Vector((0, 0.45, 0.4)))], 26, 6.3),
    ]
    first = None
    for n, (a, b, path, lens, fstop) in enumerate(shots):
        fa, fb = 1 + round((a - W0) * FPS), 1 + round((b - W0) * FPS)
        cd = bpy.data.cameras.new(lib.PREFIX + f"Shot{n + 1}")
        cd.lens, cd.clip_start, cd.clip_end = lens, 0.05, 400
        cd.dof.use_dof, cd.dof.aperture_fstop = True, fstop
        cam = lib.link(bpy.data.objects.new(lib.PREFIX + f"Shot{n + 1}", cd), coll)
        tgt = lib.link(bpy.data.objects.new(lib.PREFIX + f"Shot{n + 1}_Target", None), coll)
        for fr, (cp, tp) in ((fa, path[0]), (max(fb - 1, fa + 1), path[1])):
            cam.location, tgt.location = cp, tp
            cam.keyframe_insert("location", frame=fr)
            tgt.keyframe_insert("location", frame=fr)
        con = cam.constraints.new("TRACK_TO")
        con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
        cd.dof.focus_object = tgt
        sc.timeline_markers.new(f"Shot{n + 1}", frame=fa).camera = cam
        first = first or cam
    sc.camera = first


def main():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sc = lib.new_scene("GroupDance")
    env = lib.collection(sc, "G_Environment")
    rigc = lib.collection(sc, "G_CameraLights")
    info = ENV.build_G(sc, env)
    h = lambda x, y: float(info["height_fn"](x, y))
    chars = {}
    for kind in KINDS:
        p = form_pos(kind, W0)
        loc = (p.x, p.y, h(p.x, p.y))
        yaw_off = 0.25 if kind == "elephant" else 0.0
        coll = lib.collection(sc, f"G_{kind}")
        if kind == "elephant":
            ele = E.build_elephant(coll, "F", loc=loc, rot_z=yaw_at(kind, W0, yaw_off), gaze=(0, -1, 0.08))
            rig = AET.build_rig(sc, ele)
        else:
            ele = A.build_animal(coll, kind, loc=loc, rot_z=yaw_at(kind, W0, 0), gaze=(0, -1, 0.08))
            rig = rig_biped(sc, kind, ele, coll)
        chars[kind] = dict(root=ele["root"], rig=rig, S=ele["root"].scale.x, h=h, yaw_off=yaw_off)
    animate(sc, chars)
    party(sc, env, info["height_fn"])
    cameras(sc, rigc, chars)
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=24, volumes=False)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    sc.frame_start, sc.frame_end, sc.render.fps = 1, NF, FPS
    AET.T0 = W0
    AET.add_song_to_timeline(sc)
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "group_dance_test.blend"), copy=True)
    with bpy.context.temp_override(scene=sc):
        if "--frames" in a:
            for fr in [int(x) for x in a[a.index("--frames") + 1].split(",")]:
                sc.frame_set(fr)
                sc.render.filepath = str(OUT / f"test_f{fr:04d}.png")
                bpy.ops.render.render(write_still=True, scene=sc.name)
        elif "--render" in a:
            sc.render.filepath = str(OUT / "frames" / "f_####")
            sc.render.use_overwrite, sc.render.use_placeholder = False, True
            bpy.ops.render.render(animation=True, scene=sc.name)
            print("[group] all frames rendered")


if __name__ == "__main__":
    main()
