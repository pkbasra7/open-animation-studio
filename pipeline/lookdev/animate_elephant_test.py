"""
10-second provisional animation test: elephant verse, final style F.

Reuses the approved style-F scene (render_lookdev.build_scene) and adds:
  * a procedural rig for the elephant (body, head, 5-bone trunk, 4 legs, tail)
  * choreography generated from timeline.json beats + word cues
    (bounce / squash-stretch, alternating stomps on the 'splash' cue words, trunk + ear play,
     blinks, happy squints, hops on the cheer words)
  * 3 camera angles cut on the beat, wind sway, butterflies, pond ripples
Song window: 42.40 s -> 52.40 s (frame 1 = 42.40 s), 1280x720, 24 fps, EEVEE.

Usage (from the project folder):
  blender -b --python pipeline/lookdev/animate_elephant_test.py -- --frames 1,60,150   # test stills
  blender -b --python pipeline/lookdev/animate_elephant_test.py -- --render           # all 240 frames
  then: python3 pipeline/lookdev/animate_elephant_test.py --mux   (plain python, adds the song audio)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output" / "anim_test"
T0, DUR, FPS = 42.40, 10.0, 24
NF = int(DUR * FPS)                       # 240 frames
CLIP = OUT / "elephant_verse_test_720p.mp4"


def mux():
    """Combine rendered frames with the ORIGINAL song segment (plain python, no Blender)."""
    song = ROOT / "assets" / "audio" / "song.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS),
                    "-i", str(OUT / "frames" / "f_%04d.png"),
                    "-ss", f"{T0:.3f}", "-t", f"{DUR:.3f}", "-i", str(song),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-af", f"afade=t=in:d=0.2,afade=t=out:st={DUR - 0.4:.2f}:d=0.4",
                    "-movflags", "+faststart", "-shortest", str(CLIP)], check=True)
    print("wrote", CLIP)


if "--mux" in sys.argv and "bpy" not in sys.modules:
    try:
        import bpy  # noqa: F401
    except ImportError:
        mux()
        sys.exit(0)

sys.path.insert(0, str(HERE))
import bpy                                  # noqa: E402
import numpy as np                          # noqa: E402
from mathutils import Matrix, Vector        # noqa: E402

import elephant as E                        # noqa: E402
import environments as ENV                  # noqa: E402
import lib                                  # noqa: E402
from render_lookdev import build_scene      # noqa: E402

TL = json.loads((ROOT / "timeline.json").read_text())
BEATS = np.array([b["t"] for b in TL["beats"]])
DOWN = np.array([b["t"] for b in TL["beats"] if b["downbeat"]])
STOMPS = [(42.67, "FR", 0.8), (44.048, "FL", 0.35), (45.14, "FR", 0.35), (46.231, "FL", 0.4),
          (47.276, "FR", 0.4), (48.36, "FL", 1.0), (48.90, "FR", 1.0), (49.44, "FL", 1.0),
          (50.573, "FR", 0.5), (51.664, "FL", 0.45)]
CHEERS = [51.24, 51.60, 51.96, 52.36]
LAUGH = (49.50, 49.98)
SPRAY = (43.81, 48.20)                       # verse line 4 - trunk up, playful
BLINKS = [43.15, 45.75, 47.60, 50.35]
CUTS = [42.40, 46.765, 50.039]               # three camera angles, cut on beats


def frame_of(t):
    return 1 + round((t - T0) * FPS)


def time_of(f):
    return T0 + (f - 1) / FPS


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def pulse(t, t0, attack=0.06, decay=0.25):
    """Smooth bump peaking at t0."""
    if t < t0 - attack:
        return 0.0
    if t < t0:
        return float(ss((t - (t0 - attack)) / attack))
    return float(math.exp(-(t - t0) / decay))


def wobble(t, seed, freq=0.7):
    """Organic low-frequency variation (sum of incommensurate sines)."""
    return (math.sin(t * freq * 2.1 + seed) * 0.5 + math.sin(t * freq * 3.37 + seed * 1.7) * 0.3 +
            math.sin(t * freq * 5.13 + seed * 2.3) * 0.2)


def beat_phase(t):
    i = np.searchsorted(BEATS, t, side="right") - 1
    b0, b1 = BEATS[i], BEATS[min(i + 1, len(BEATS) - 1)]
    return (t - b0) / max(b1 - b0, 1e-3), b0, b0 in DOWN


def in_range(t, r, fade=0.25):
    return float(ss((t - r[0]) / fade) * ss((r[1] - t) / fade))


# ==========================================================================
# rig
# ==========================================================================
def build_rig(sc, ele):
    root, body = ele["root"], ele["body"]
    coll = body.users_collection[0]
    saved = root.matrix_world.copy()
    root.matrix_world = Matrix.Identity(4)           # rig in design space

    arm_d = bpy.data.armatures.new(lib.PREFIX + "ElephantRig")
    arm = bpy.data.objects.new(lib.PREFIX + "ElephantRig", arm_d)
    coll.objects.link(arm)
    arm.parent = root
    vl = sc.view_layers[0]
    pts = lib.catmull(E.TRUNK_PATH, 60)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u = seg / seg[-1]
    tb = [pts[np.searchsorted(u, k / 5)] if k < 5 else pts[-1] for k in range(6)]
    with bpy.context.temp_override(scene=sc, view_layer=vl, active_object=arm, object=arm):
        vl.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm_d.edit_bones

        def bone(name, h, t, parent=None, roll_to=(0, -1, 0)):
            b = eb.new(name)
            b.head, b.tail = Vector(h), Vector(t)
            b.align_roll(Vector(roll_to))
            if parent:
                b.parent = eb[parent]
            return b
        bone("body", (0, 0.25, 0.45), (0, 0.25, 0.78))
        bone("head", (0, -0.04, 0.80), (0, -0.22, 1.38), "body")
        prev = "head"
        for k in range(5):
            bone(f"trunk{k}", tuple(tb[k]), tuple(tb[k + 1]), prev, roll_to=(0, 0, 1))
            prev = f"trunk{k}"
        for nm, (x, y) in E.LEGS.items():
            bone("leg_" + nm, (x, y, 0.44), (x, y, 0.02))
        bone("tail", (0, 0.66, 0.62), (0, 0.84, 0.46), "body", roll_to=(0, 0, 1))
        bpy.ops.object.mode_set(mode="OBJECT")

    # ---- skin weights for the clay body (computed, smooth) ----
    me = body.data
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    W = {}
    for nm, (x, y) in E.LEGS.items():
        d = np.hypot(P[:, 0] - x, P[:, 1] - (y - 0.02))
        W["leg_" + nm] = np.clip((0.47 - P[:, 2]) / 0.17, 0, 1) * np.clip((0.31 - d) / 0.08, 0, 1)
    dd = np.linalg.norm(P[:, None, :] - pts[None, :, :], axis=2)
    j = dd.argmin(1)
    dist, uu = dd[np.arange(len(P)), j], u[j]
    rad = E.TRUNK_R[0] + (E.TRUNK_R[1] - E.TRUNK_R[0]) * uu ** 0.85
    wt = np.clip((rad + 0.05 - dist) / 0.05, 0, 1) * np.clip((uu - 0.03) / 0.1, 0, 1)
    pos = np.clip(uu * 5 - 0.5, 0, 4)
    lo = np.floor(pos).astype(int)
    fr = pos - lo
    for k in range(5):
        W[f"trunk{k}"] = wt * ((lo == k) * (1 - fr) + (np.minimum(lo + 1, 4) == k) * (lo < 4) * fr)
    e = np.linalg.norm((P - np.array(E.HEAD)) / np.array([0.66, 0.62, 0.64]), axis=1)
    W["head"] = np.clip((1.04 - e) / 0.2, 0, 1) * (1 - wt)
    legsum = sum(W["leg_" + n] for n in E.LEGS)
    W["head"] *= (1 - legsum)
    W["body"] = np.clip(1 - sum(W.values()), 0, 1)
    tot = sum(W.values()) + 1e-9
    for nm, w in W.items():
        w = w / tot
        vg = body.vertex_groups.new(name=nm)
        q = np.round(w * 20) / 20                       # bucket -> few fast .add() calls
        for val in np.unique(q):
            if val <= 0:
                continue
            vg.add(np.nonzero(q == val)[0].tolist(), float(val), "REPLACE")
    mod = body.modifiers.new("rig", "ARMATURE")
    mod.object = arm

    # ---- attach detail objects to bones (design space; root is identity now) ----
    def attach(ob, bname):
        b = arm_d.bones[bname]
        basis = ob.matrix_basis.copy()
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = bname
        ob.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
        ob.matrix_basis = basis

    def offset_empty(name, mw, bname):
        """Pivot empty (attached to bone) + animatable child with identity local transform."""
        loc, rot, _ = mw.decompose()
        piv = bpy.data.objects.new(lib.PREFIX + name + "_Pivot", None)
        coll.objects.link(piv)
        piv.matrix_basis = Matrix.LocRotScale(loc, rot, None)
        attach(piv, bname)
        anim = bpy.data.objects.new(lib.PREFIX + name, None)
        coll.objects.link(anim)
        anim.parent = piv
        return anim

    objs = [o for o in coll.objects if o not in (root, body, arm)]
    rig = {"arm": arm, "eyes": [], "ears": [], "brows": []}
    eyes = [o for o in objs if o.name.startswith(lib.PREFIX + "Eye_")]
    for eye in eyes:
        sgn = -1 if "_-1" in eye.name else 1
        c = eye.matrix_basis.to_translation()
        mw = eye.matrix_basis.copy()
        loc, rot, _ = mw.decompose()
        design = Matrix.LocRotScale(loc, rot, None)
        anim = offset_empty(f"Blink_{sgn:+d}", design, "head")
        group = [eye] + [o for o in objs if (o.name.startswith(lib.PREFIX + "EyeShine") and
                                             (o.matrix_basis.to_translation() - c).length < 0.2)]
        group += [o for o in objs if o.type == "CURVE" and (o.name.startswith(lib.PREFIX + f"Lash_{sgn:+d}") or
                                                             o.name.startswith(lib.PREFIX + f"LashFlick_{sgn:+d}"))]
        for o in group:
            basis = o.matrix_basis.copy()
            o.parent = anim
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = design.inverted() @ basis
        rig["eyes"].append(anim)
    for o in objs:
        n = o.name
        if n.startswith(lib.PREFIX + "Ear_"):
            sgn = -1 if "_-1" in n else 1
            loc, rot, _ = o.matrix_basis.decompose()
            design = Matrix.LocRotScale(loc, rot, None)
            anim = offset_empty(f"EarFlap_{sgn:+d}", design, "head")
            basis = o.matrix_basis.copy()
            o.parent = anim
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = design.inverted() @ basis
            rig["ears"].append((sgn, anim))
        elif n.startswith(lib.PREFIX + "Brow_"):
            sgn = -1 if "_-1" in n else 1
            c = Vector(np.mean([p.co[:3] for p in o.data.splines[0].bezier_points], axis=0)) if o.data.splines else Vector()
            design = Matrix.Translation(o.matrix_basis @ c)
            anim = offset_empty(f"BrowLift_{sgn:+d}", design, "head")
            basis = o.matrix_basis.copy()
            o.parent = anim
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = design.inverted() @ basis
            rig["brows"].append(anim)
        elif n.startswith((lib.PREFIX + "Tuft_", lib.PREFIX + "Tongue")):
            attach(o, "head")
        elif n.startswith((lib.PREFIX + "Tail", lib.PREFIX + "TailTuft")):
            attach(o, "tail")
        elif n.startswith(lib.PREFIX + "Nail"):
            p = o.matrix_basis.to_translation()
            leg = min(E.LEGS, key=lambda k: (E.LEGS[k][0] - p.x) ** 2 + (E.LEGS[k][1] - p.y) ** 2)
            attach(o, "leg_" + leg)
    focus = offset_empty("HeadFocus", Matrix.Translation(E.HEAD), "head")
    rig["focus"] = focus
    root.matrix_world = saved
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    return rig


# ==========================================================================
# choreography (sampled every frame -> smooth, never mechanically repeating)
# ==========================================================================
def animate(sc, ele, rig):
    arm, root = rig["arm"], ele["root"]
    pb = arm.pose.bones
    base_loc = root.location.copy()
    base_rot = root.rotation_euler.z
    base_scale = root.scale.copy()
    S = base_scale.x
    for f in range(1, NF + 1):
        t = time_of(f)
        ph, b0, down = beat_phase(t)
        acc = 1.3 if down else 1.0
        energy = 0.75 + 0.25 * ss((t - 46.5) / 2.0) + 0.2 * in_range(t, (49.9, 52.5))
        # --- bounce + squash/stretch: squash on the beat, stretch on the way up
        hit = math.exp(-ph * 6.0) * acc
        up = math.sin(math.pi * ph) * 0.5
        stomp_hit = sum(w * pulse(t, ts, 0.04, 0.16) for ts, _, w in STOMPS)
        cheer_hop = sum(math.sin(math.pi * np.clip((t - (c - 0.22)) / 0.30, 0, 1)) for c in CHEERS)
        sq = (0.045 * hit + 0.05 * stomp_hit) * energy - 0.02 * up * energy - 0.035 * cheer_hop
        root.scale = (S * (1 + sq * 0.6), S * (1 + sq * 0.6), S * (1 - sq))
        sway = 0.035 * math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]) / 2) * energy
        yaw = (0.10 * math.sin((t - T0) * 1.45) + 0.04 * wobble(t, 1.0)) * (0.5 + 0.5 * in_range(t, (49.9, 52.6)))
        hop = 0.09 * cheer_hop * S
        R = Matrix.Rotation(base_rot, 3, "Z")
        root.location = base_loc + R @ Vector((sway, 0, 0)) + Vector((0, 0, hop))
        root.rotation_euler.z = base_rot + yaw
        for path, idx in (("scale", None), ("location", None)):
            root.keyframe_insert(path, frame=f)
        root.keyframe_insert("rotation_euler", index=2, frame=f)

        # --- body: lean into the sway, twist a little with the music
        pb["body"].rotation_euler = (0.04 * stomp_hit - 0.02 * up,
                                     0.06 * math.sin((t - T0) * 2.9) * energy,
                                     -0.07 * math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]) / 2) * energy)
        # --- head: nod on beats, tilt on bars, look up laughing
        laugh = in_range(t, LAUGH, 0.12)
        cheer = sum(pulse(t, c, 0.08, 0.3) for c in CHEERS)
        nod = 0.07 * hit * energy - 0.03 * up
        pb["head"].rotation_euler = (nod + 0.05 * stomp_hit - 0.10 * laugh - 0.10 * cheer,
                                     0.10 * math.sin((t - T0) * 1.45 + 0.6) + 0.03 * wobble(t, 4.0),
                                     0.09 * math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]) / 2 + 0.9)
                                     + 0.05 * math.sin(laugh * 40 * (t - LAUGH[0])) * laugh)
        # --- trunk: travelling wave; lifts & plays during verse line 4, flicks up on stomps/cheers
        spray = in_range(t, SPRAY, 0.4)
        for k in range(5):
            w = 1 + 0.35 * k
            side = (0.14 + 0.12 * spray) * math.sin((t - T0) * (3.1 + 1.2 * spray) - k * 0.75) * w * energy
            curl = (-0.06 + 0.05 * math.sin((t - T0) * 2.3 - k * 0.6) +
                    0.08 * spray * (1 + 0.6 * math.sin((t - T0) * 5 - k)) +
                    0.06 * stomp_hit + 0.12 * cheer + 0.05 * laugh) * (0.6 + 0.4 * k / 4)
            pb[f"trunk{k}"].rotation_euler = (curl, 0.04 * wobble(t, k), side)
        # --- legs: alternating stomps (lift, then plant exactly on the word)
        for nm in E.LEGS:
            ang = 0.0
            for ts, leg, wgt in STOMPS:
                if leg != nm:
                    continue
                lift = 0.32
                if ts - lift <= t <= ts:
                    ang += (0.30 + 0.25 * wgt) * max(0.0, math.sin(math.pi * (t - (ts - lift)) / lift)) ** 1.4
            if nm[0] == "B":
                ang = -0.10 * cheer_hop
            elif cheer_hop:
                ang += 0.18 * cheer_hop
            pb["leg_" + nm].rotation_euler = (ang, 0, 0)
        pb["tail"].rotation_euler = (0.1 * up, 0, 0.45 * math.sin((t - T0) * 7.0) + 0.1 * wobble(t, 9))
        for b in ["body", "head", "tail"] + [f"trunk{k}" for k in range(5)] + ["leg_" + n for n in E.LEGS]:
            pb[b].keyframe_insert("rotation_euler", frame=f)

        # --- ears: flap with follow-through (half-beat lag), flare on stomps/cheers
        for sgn, ear in rig["ears"]:
            lag = math.sin(2 * math.pi * (ph - 0.35)) * 0.16 * energy
            flare = 0.22 * stomp_hit + 0.3 * cheer + 0.12 * laugh
            ear.rotation_euler = (0.0, -sgn * (0.10 * flare), sgn * (lag + 0.05 * wobble(t, 2 + sgn) + flare))
            ear.keyframe_insert("rotation_euler", frame=f)
        # --- eyes: natural blinks + happy squints; brows lift with joy
        squint = max(laugh, min(1.0, cheer)) * 0.55
        blink = max([pulse(t, bt, 0.05, 0.07) for bt in BLINKS] + [0])
        open_ = max(0.08, 1 - squint - 0.92 * blink)
        for eye in rig["eyes"]:
            eye.scale = (1, 1, open_)
            eye.keyframe_insert("scale", index=2, frame=f)
        for brow in rig["brows"]:
            brow.location = (0, 0, 0.022 * (laugh + min(1.0, cheer)) + 0.01 * stomp_hit)
            brow.keyframe_insert("location", index=2, frame=f)


# ==========================================================================
# world motion: wind, butterflies, ripples, sparkles; cameras
# ==========================================================================
def world_motion(sc, info):
    env = next(c for c in sc.collection.children if c.name.endswith("_Environment"))
    h = info["height_fn"]
    wind = bpy.data.objects.new(lib.PREFIX + "Wind", None)
    env.objects.link(wind)
    wind.location = (0, 0, 0)
    wind.keyframe_insert("location", frame=1)
    wind.location = (2.6, 1.2, 0)
    wind.keyframe_insert("location", frame=NF)
    tex = bpy.data.textures.new(lib.PREFIX + "WindTex", "CLOUDS")
    tex.noise_scale = 1.2

    def sway(ob, weights, strength):
        vg = ob.vertex_groups.new(name="wind")
        q = np.round(np.clip(weights, 0, 1) * 10) / 10
        for val in np.unique(q):
            if val > 0:
                vg.add(np.nonzero(q == val)[0].tolist(), float(val), "REPLACE")
        for axis, s_ in (("X", 1.0), ("Y", 0.7)):
            d = ob.modifiers.new("wind" + axis, "DISPLACE")
            d.texture, d.texture_coords, d.texture_coords_object = tex, "OBJECT", wind
            d.direction, d.strength, d.mid_level, d.vertex_group = axis, strength * s_, 0.5, "wind"

    def attr(ob, name):
        a = ob.data.attributes.get(name)
        v = np.empty(len(ob.data.vertices), np.float32)
        a.data.foreach_get("value", v)
        return v

    for name, strength in (("F_Grass", 0.05), ("F_Ferns", 0.06), ("F_TropicalLeaves", 0.07)):
        ob = sc.objects.get(lib.PREFIX + name)
        if ob:
            sway(ob, attr(ob, "t") ** 1.5, strength)
    for ob in [o for o in sc.objects if o.name.startswith(lib.PREFIX + "F_Palm_") and o.name.endswith("_Crown")]:
        sway(ob, attr(ob, "t") ** 1.2, 0.06)
    dz = sc.objects.get(lib.PREFIX + "F_Daisies")
    if dz:
        co = np.empty(len(dz.data.vertices) * 3)
        dz.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        sway(dz, np.clip((co[:, 2] - h(co[:, 0], co[:, 1])) / 0.3, 0, 1) ** 1.3, 0.06)

    # pond ripples: animate the water noise through 4D
    wm = bpy.data.materials.get(lib.PREFIX + "F_Water")
    if wm:
        nz = next(n for n in wm.node_tree.nodes if n.type == "TEX_NOISE")
        nz.noise_dimensions = "4D"
        w_in = nz.inputs["W"]
        w_in.default_value = 0.0
        w_in.keyframe_insert("default_value", frame=1)
        w_in.default_value = 2.2
        w_in.keyframe_insert("default_value", frame=NF)
    for nm, amp in (("F_Lotus", 0.006), ("F_LilyPads", 0.004)):
        ob = sc.objects.get(lib.PREFIX + nm)
        if ob:
            fc = ob.driver_add("location", 2)
            fc.driver.expression = f"{amp}*sin(frame*0.13)"
    sp = sc.objects.get(lib.PREFIX + "F_Sparkles")
    if sp:
        for i, expr in ((0, "0.25*sin(frame*0.017)"), (1, "0.18*sin(frame*0.011+1)"), (2, "0.12*sin(frame*0.023+2)")):
            sp.driver_add("location", i).driver.expression = expr

    # butterflies: replace static ones with flapping, fluttering ones
    for ob in [o for o in sc.objects if o.name.startswith(lib.PREFIX + "Butterfly_")]:
        bpy.data.objects.remove(ob)
    wt = ENV.wing_template()
    wing_ms = [bpy.data.materials.get(lib.PREFIX + f"F_Wing{i}") for i in range(3)]
    body_m = lib.mat("BugBodyAnim", "#2B1A10", rough=0.5)
    specs = [((-2.3, -1.3, 1.45), 0.12, 0.0, 0), ((2.5, -0.6, 1.75), 0.11, 2.0, 1), ((-3.0, 2.0, 1.9), 0.10, 4.0, 2)]
    for i, (loc, s, ph, mi) in enumerate(specs):
        rootb = bpy.data.objects.new(lib.PREFIX + f"BFly_{i}", None)
        env.objects.link(rootb)
        for k, (ax, amp, fr) in enumerate(((0, 0.9, 0.031), (1, 0.6, 0.023), (2, 0.35, 0.047))):
            rootb.driver_add("location", ax).driver.expression = \
                f"{loc[ax]}+{amp}*sin(frame*{fr}+{ph + k})"
        rootb.driver_add("rotation_euler", 2).driver.expression = f"0.6*sin(frame*0.03+{ph})"
        rootb.rotation_euler = (1.0, 0, 0)
        for side in (1, -1):
            mb = lib.MeshBuilder()
            M = np.diag([s, s, s, 1.0])
            mb.add(wt, M, 0)
            w = mb.build(f"BFlyWing_{i}_{side}", env, [wing_ms[mi]])
            w.parent = rootb
            w.rotation_euler = (0, 0, 0 if side > 0 else math.pi)
            w.scale = (1, 1 if side > 0 else -1, 1)
            w.driver_add("rotation_euler", 1).driver.expression = f"{-1}*(0.2+0.85*sin(frame*1.25+{ph}))"
        bd = lib.MeshBuilder()
        bd.add(lib.sphere_template(10, 6), lib.mat4((0, 0, 0), scale=(0.1 * s, 0.42 * s, 0.1 * s)), 0)
        bo = bd.build(f"BFlyBody_{i}", env, [body_m])
        bo.parent = rootb


def warm_light(sc):
    sun = sc.objects.get(lib.PREFIX + "F_Sun")
    if sun:
        sun.data.energy = 5.0
        sun.data.color = (1.0, 0.86, 0.66)
        sun.data.angle = math.radians(5.5)          # softer shadow edges
    fill = sc.objects.get(lib.PREFIX + "F_Fill")
    if fill:
        fill.data.color = (1.0, 0.93, 0.84)


def cameras(sc, ele, rig, info):
    rigc = next(c for c in sc.collection.children if c.name.endswith("_CameraLights"))
    old = sc.camera
    old_cam_data = old.data
    root = ele["root"]
    Ew = root.matrix_world.to_translation()
    yaw = root.rotation_euler.z
    R = Matrix.Rotation(yaw, 3, "Z")

    def rel(v):              # elephant-relative (x right, -y toward face) -> world
        return Ew + R @ Vector(v)

    tgt = bpy.data.objects.new(lib.PREFIX + "CamTarget", None)
    rigc.objects.link(tgt)
    tgt.parent = rig["focus"]
    tgt.location = (0, 0, -0.28)
    specs = [  # (name, start frame, path [(frame, elephant-relative pos)], lens, fstop)
        ("Cam_Medium", 1, [(1, (-0.75, -4.6, 1.05)), (105, (-0.5, -4.0, 1.0))], 40, 2.4),
        ("Cam_LowSide", frame_of(CUTS[1]), [(106, (2.7, -2.7, 0.62)), (184, (2.35, -2.95, 0.6))], 32, 2.8),
        ("Cam_WideHero", frame_of(CUTS[2]), [(185, (-1.8, -4.5, 1.5)), (240, (-0.6, -4.9, 1.35))], 30, 3.2),
    ]
    for name, start, path, lens, fstop in specs:
        cd = bpy.data.cameras.new(lib.PREFIX + name)
        cd.lens, cd.sensor_width = lens, 36
        cd.clip_start, cd.clip_end = 0.05, 400
        cd.dof.use_dof, cd.dof.aperture_fstop, cd.dof.focus_object = True, fstop, rig["focus"]
        cam = bpy.data.objects.new(lib.PREFIX + name, cd)
        rigc.objects.link(cam)
        for fr_, p in path:
            cam.location = rel(p)
            cam.keyframe_insert("location", frame=fr_)
        con = cam.constraints.new("TRACK_TO")
        con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
        sc.timeline_markers.new(name, frame=start).camera = cam
        if start == 1:
            sc.camera = cam
    bpy.data.objects.remove(old)
    bpy.data.cameras.remove(old_cam_data)


def add_song_to_timeline(sc):
    """Put the original song in the .blend's timeline, aligned so frame 1 = 42.40 s."""
    try:
        se = sc.sequence_editor_create()
        coll = se.strips if hasattr(se, "strips") else se.sequences
        st = coll.new_sound("song", str(ROOT / "assets" / "audio" / "song.mp3"), 1,
                            1 - round(T0 * FPS))
        return st is not None
    except Exception as ex:                       # non-fatal
        print("[anim] could not add audio strip:", ex)
        return False


def main():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sc, ele, info = build_scene("F")
    rig = build_rig(sc, ele)
    animate(sc, ele, rig)
    world_motion(sc, info)
    warm_light(sc)
    cameras(sc, ele, rig, info)
    sc.frame_start, sc.frame_end = 1, NF
    sc.render.fps = FPS
    sc.eevee.taa_render_samples = 28
    spk = bpy.data.materials.get(lib.PREFIX + "F_Sparkle")
    if spk:
        lib.setin(lib.bsdf_of(spk), "Emission Strength", 4.0)
    audio_ok = add_song_to_timeline(sc)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "elephant_verse_test.blend"), copy=True)
    print(f"[anim] scene ready: {len(sc.objects)} objects, audio strip: {audio_ok}")
    with bpy.context.temp_override(scene=sc):
        if "--frames" in a:
            for f in [int(x) for x in a[a.index("--frames") + 1].split(",")]:
                sc.frame_set(f)
                sc.render.filepath = str(OUT / f"test_f{f:04d}.png")
                bpy.ops.render.render(write_still=True, scene=sc.name)
        elif "--render" in a:
            sc.render.filepath = str(OUT / "frames" / "f_####")
            sc.render.use_overwrite = False            # resumable
            sc.render.use_placeholder = True
            bpy.ops.render.render(animation=True, scene=sc.name)
            print("[anim] all frames rendered")


if __name__ == "__main__":
    main()
