"""
5-second character-animation test (47.40 -> 52.40 s of the song): a real dance.

Reuses the approved style-F scene, the elephant rig (build_rig), wind/butterflies/
ripples (world_motion) and lighting from animate_elephant_test.py. Only the
choreography is new:
  * per-foot ground targets -> independent leg lifts, side steps, stomps; planted
    feet stay planted while the body shifts weight over them
  * anticipation crouch -> jump -> squash landing; cheer hops; giggle bounce
  * trunk / ears / head driven by damped springs (follow-through, overlap)
  * everything timed to the real beats and word cues in timeline.json

Usage (project folder):
  blender -b --python pipeline/lookdev/animate_dance_test.py -- --frames 20,50,80
  blender -b --python pipeline/lookdev/animate_dance_test.py -- --render
  python3 pipeline/lookdev/animate_dance_test.py --mux      # adds the original song audio
"""
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T0, DUR, FPS = 47.40, 5.0, 24
NF = int(DUR * FPS)
OUT = ROOT / "output" / "dance_test"
CLIP = OUT / "elephant_dance_test_5s_720p.mp4"

if "--mux" in sys.argv:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(OUT / "frames" / "f_%04d.png"),
                    "-ss", f"{T0:.3f}", "-t", f"{DUR:.3f}", "-i", str(ROOT / "assets" / "audio" / "song.mp3"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-af", f"afade=t=in:d=0.15,afade=t=out:st={DUR - 0.3:.2f}:d=0.3",
                    "-movflags", "+faststart", "-shortest", str(CLIP)], check=True)
    print("wrote", CLIP)
    sys.exit(0)

sys.path.insert(0, str(HERE))
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animate_elephant_test as AET           # noqa: E402
import elephant as E                          # noqa: E402
import lib                                    # noqa: E402
from render_lookdev import build_scene        # noqa: E402

AET.T0, AET.DUR, AET.NF = T0, DUR, NF         # reused helpers read these
BEATS, DOWN = AET.BEATS, set(AET.DOWN.tolist())

# ---------------- choreography (song seconds) ----------------
# step = (leg, start, end, dx sideways, lift height, forward swing)
STEPS = []
def both(side, t0, t1, dx, hgt, lag=0.07, fwd=0.15):
    STEPS.append(("F" + side, t0, t1, dx, hgt, fwd))
    STEPS.append(("B" + side, t0 + lag, t1 + lag * 0.6, dx, hgt * 0.8, fwd * 0.6))
both("R", 47.50, 47.84, 0.10, 0.07)                  # step-touch right ...
both("L", 47.78, 48.05, 0.10, 0.05)                  # ... feet gather
STEPS += [("FL", 48.08, 48.36, -0.03, 0.17, 0.35),   # stomp cue word (big stomp, plant on the word)
          ("FR", 48.62, 48.90, 0.00, 0.17, 0.35),    # stomp cue word
          ("FL", 49.16, 49.44, 0.03, 0.17, 0.35)]    # stomp cue word
both("R", 50.66, 50.98, 0.15, 0.09)                  # after the jump: side steps right ...
both("L", 50.92, 51.13, 0.15, 0.07)
both("L", 51.30, 51.58, -0.15, 0.09)                 # ... and back left
both("R", 51.50, 51.66, -0.15, 0.07)
JUMP = (49.98, 50.21, 50.573, 0.27)                  # crouch start, take-off, land (on beat), height
HOPS = [(51.96, 0.20, 0.10), (52.36, 0.20, 0.12)]    # (land time, air time, height) on the cheer words
STOMP_T = [48.36, 48.90, 49.44]
CHEERS = [51.24, 51.60, 51.96, 52.36]
LAUGH = (49.48, 49.96)
BLINKS = [47.70, 50.95]


def ss(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def bump(t, a, b):
    """0 -> 1 -> 0 over [a, b] (lift curve)."""
    if t <= a or t >= b:
        return 0.0
    return math.sin(math.pi * (t - a) / (b - a)) ** 1.2


def pulse(t, t0, attack=0.05, decay=0.18):
    if t < t0 - attack:
        return 0.0
    return ss((t - (t0 - attack)) / attack) if t < t0 else math.exp(-(t - t0) / decay)


def air(t):
    """root height: jump + hops (parabolas)."""
    _, to, land, H = JUMP
    z = 4 * H * ((t - to) / (land - to)) * (1 - (t - to) / (land - to)) if to < t < land else 0.0
    for land_t, dur, h in HOPS:
        s = (t - (land_t - dur)) / dur
        if 0 < s < 1:
            z += 4 * h * s * (1 - s)
    return z


def landings():
    return [JUMP[2]] + [h[0] for h in HOPS]


class Spring:
    """Damped spring for secondary motion (follow-through / overlap)."""
    def __init__(self, k=120.0, c=9.0):
        self.k, self.c, self.x, self.v = k, c, 0.0, 0.0

    def step(self, target, dt):
        for _ in range(4):
            h = dt / 4
            a = self.k * (target - self.x) - self.c * self.v
            self.v += a * h
            self.x += self.v * h
        return self.x


def animate_dance(sc, ele, rig):
    arm, root = rig["arm"], ele["root"]
    pb = arm.pose.bones
    base_loc, base_rot, S = root.location.copy(), root.rotation_euler.z, root.scale.x
    Rz = Matrix.Rotation(base_rot, 3, "Z")
    dt = 1.0 / FPS
    legs = list(E.LEGS)
    springs = {k: Spring(*v) for k, v in {
        "head_roll": (90, 8), "head_nod": (110, 9), "ear": (70, 5.5), "tail": (60, 4),
        **{f"tr_side{k}": (80 - 10 * k, 6 - 0.6 * k) for k in range(5)},
        **{f"tr_curl{k}": (90 - 10 * k, 7 - 0.6 * k) for k in range(5)}}.items()}
    prev_bx = prev_vx = prev_z = prev_vz = 0.0
    for f in range(1, NF + 1):
        t = T0 + (f - 1) / FPS
        i = np.searchsorted(BEATS, t, side="right") - 1
        ph = (t - BEATS[i]) / (BEATS[i + 1] - BEATS[i])
        down = BEATS[i] in DOWN
        # ---------- feet: ground targets (x) + lift ----------
        foot_x, lift, swing = {}, {}, {}
        for leg in legs:
            x = h = sw = 0.0
            for (lg, a, b, dx, hgt, fwd) in STEPS:
                if lg != leg:
                    continue
                x += dx * ss((t - a) / (b - a))
                h += hgt * bump(t, a, b)
                sw += fwd * bump(t, a, b)
            foot_x[leg], lift[leg], swing[leg] = x, h, sw
        # tuck all legs while airborne
        z_air = air(t)
        tuck = min(1.0, z_air / 0.12)
        centre = sum(foot_x.values()) / 4
        # ---------- weight shift: body moves over the planted side ----------
        side_lift = sum((1 if l[1] == "R" else -1) * lift[l] for l in legs)
        shift = -0.55 * side_lift + 0.035 * math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]))
        anticip = ss((t - JUMP[0]) / (JUMP[1] - JUMP[0])) if t < JUMP[1] else 0.0
        land_sq = sum(pulse(t, L, 0.03, 0.13) for L in landings())
        stomp_sq = sum(pulse(t, s_, 0.03, 0.12) for s_ in STOMP_T)
        beat_dip = math.exp(-ph * 6) * (1.3 if down else 1.0)
        laugh = ss((t - LAUGH[0]) / 0.1) * ss((LAUGH[1] - t) / 0.1)
        giggle = laugh * abs(math.sin((t - LAUGH[0]) * math.pi / 0.16))
        # ---------- root: travels with the feet, jumps, twists ----------
        root.location = base_loc + Rz @ Vector((centre * S, 0, 0)) + Vector((0, 0, z_air * S))
        cheer_twist = sum(((-1) ** n) * 0.22 * pulse(t, c, 0.12, 0.35) for n, c in enumerate(CHEERS))
        root.rotation_euler.z = base_rot + cheer_twist + 0.06 * math.sin((t - T0) * 2.4)
        sq = 0.03 * beat_dip + 0.06 * stomp_sq + 0.12 * land_sq + 0.09 * anticip - 0.07 * tuck * (z_air > 0)
        root.scale = (S * (1 + 0.5 * sq), S * (1 + 0.5 * sq), S * (1 - sq))
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", index=2, frame=f)
        root.keyframe_insert("scale", frame=f)
        # ---------- body bone: weight shift, bounce, roll, twist ----------
        bx = shift
        by = -0.035 * beat_dip - 0.06 * anticip - 0.04 * stomp_sq + 0.03 * giggle
        pb["body"].location = (bx, by, 0)
        roll = -1.6 * side_lift + 0.05 * math.sin(math.pi * (t - BEATS[0]) / (BEATS[1] - BEATS[0]))
        pb["body"].rotation_euler = (0.10 * stomp_sq + 0.12 * anticip - 0.05 * tuck,
                                     0.10 * math.sin((t - T0) * 2.9) + 0.5 * cheer_twist,
                                     roll)
        # ---------- legs: independent lift / side travel / forward swing ----------
        for leg in legs:
            off = foot_x[leg] - centre - bx * (0.0 if lift[leg] else 0.0)
            lz = lift[leg] + 0.10 * tuck
            # bone local axes: X = -world X, Y = down the leg, Z = forward
            pb["leg_" + leg].location = (-off, -lz, 0.04 * swing[leg])
            pb["leg_" + leg].rotation_euler = (swing[leg] + (0.25 if leg[0] == "F" else -0.2) * tuck, 0,
                                               -0.6 * off)
            pb["leg_" + leg].keyframe_insert("location", frame=f)
            pb["leg_" + leg].keyframe_insert("rotation_euler", frame=f)
        pb["body"].keyframe_insert("location", frame=f)
        pb["body"].keyframe_insert("rotation_euler", frame=f)
        # ---------- secondary motion from body velocity / vertical acceleration ----------
        vx = (bx + centre - prev_bx) / dt
        z_tot = z_air + by
        vz = (z_tot - prev_z) / dt
        az = (vz - prev_vz) / dt
        prev_bx, prev_z, prev_vz = bx + centre, z_tot, vz
        cheer = min(1.0, sum(pulse(t, c, 0.08, 0.3) for c in CHEERS))
        hr = springs["head_roll"].step(-0.9 * roll + 0.06 * math.sin(giggle * 6), dt)
        hn = springs["head_nod"].step(0.08 * beat_dip + 0.12 * stomp_sq - 0.004 * az - 0.12 * laugh
                                      - 0.14 * cheer, dt)
        pb["head"].rotation_euler = (hn, 0.12 * math.sin((t - T0) * 1.7 + 0.6) - 0.4 * cheer_twist, hr)
        pb["head"].keyframe_insert("rotation_euler", frame=f)
        for k in range(5):
            side = springs[f"tr_side{k}"].step(-0.35 * vx * (1 + 0.4 * k) +
                                              0.12 * math.sin((t - T0) * 4.2 - k * 0.8), dt)
            curl = springs[f"tr_curl{k}"].step(-0.05 + 0.0025 * az * (0.5 + 0.2 * k) + 0.10 * stomp_sq +
                                              0.16 * cheer + 0.12 * anticip, dt)
            pb[f"trunk{k}"].rotation_euler = (curl, 0, side)
            pb[f"trunk{k}"].keyframe_insert("rotation_euler", frame=f)
        tw = springs["tail"].step(0.6 * math.sin((t - T0) * 8) * (0.6 + 0.4 * cheer) - 0.3 * vx, dt)
        pb["tail"].rotation_euler = (0.2 * tuck, 0, tw)
        pb["tail"].keyframe_insert("rotation_euler", frame=f)
        flap = springs["ear"].step(-0.006 * az + 0.25 * math.sin(2 * math.pi * (ph - 0.3)) +
                                   0.35 * stomp_sq + 0.4 * cheer + 0.3 * tuck, dt)
        for sgn, ear in rig["ears"]:
            ear.rotation_euler = (0, -sgn * 0.25 * (stomp_sq + cheer + tuck), sgn * flap)
            ear.keyframe_insert("rotation_euler", frame=f)
        # ---------- face: blinks, joyful squints, brows ----------
        blink = max([pulse(t, b_, 0.05, 0.07) for b_ in BLINKS] + [0])
        squint = 0.55 * max(laugh, cheer, 0.6 * land_sq)
        for eye in rig["eyes"]:
            eye.scale = (1, 1, max(0.08, 1 - squint - 0.92 * blink))
            eye.keyframe_insert("scale", index=2, frame=f)
        for brow in rig["brows"]:
            brow.location = (0, 0, 0.025 * max(laugh, cheer, tuck) + 0.012 * stomp_sq)
            brow.keyframe_insert("location", index=2, frame=f)


def trim_dance_floor(sc, info, ele):
    """Short (trampled) grass where the elephant dances so the feet stay visible."""
    g = sc.objects.get(lib.PREFIX + "F_Grass")
    if not g:
        return
    h = info["height_fn"]
    ex, ey, _ = info["elephant"]
    co = np.empty(len(g.data.vertices) * 3)
    g.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    d = np.hypot(co[:, 0] - ex, co[:, 1] - ey)
    k = np.clip((d - 0.75) / 0.6, 0, 1) * 0.75 + 0.25        # 25% height inside, full outside
    gz = h(co[:, 0], co[:, 1])
    co[:, 2] = gz + (co[:, 2] - gz) * k
    g.data.vertices.foreach_set("co", co.ravel())
    g.data.update()


def cameras(sc, ele, rig):
    rigc = next(c for c in sc.collection.children if c.name.endswith("_CameraLights"))
    old = sc.camera
    root = ele["root"]
    Ew, R = root.matrix_world.to_translation(), Matrix.Rotation(root.rotation_euler.z, 3, "Z")
    tgt = bpy.data.objects.new(lib.PREFIX + "DanceTarget", None)
    rigc.objects.link(tgt)
    tgt.location = Ew + Vector((0, 0, 0.72))               # body centre: feet + head (and jump) in frame
    cut = 1 + round((49.98 - T0) * FPS)                    # cut on the "dance" line
    for name, start, path, lens in (("Cam_DanceFront", 1, [(1, (-0.9, -4.7, 1.25)), (cut - 1, (-0.6, -4.3, 1.2))], 36),
                                    ("Cam_DanceSide", cut, [(cut, (2.8, -3.9, 1.15)), (NF, (2.3, -4.2, 1.1))], 30)):
        cd = bpy.data.cameras.new(lib.PREFIX + name)
        cd.lens, cd.clip_start, cd.clip_end = lens, 0.05, 400
        cd.dof.use_dof, cd.dof.aperture_fstop, cd.dof.focus_object = True, 3.2, rig["focus"]
        cam = bpy.data.objects.new(lib.PREFIX + name, cd)
        rigc.objects.link(cam)
        for fr_, p in path:
            cam.location = Ew + R @ Vector(p)
            cam.keyframe_insert("location", frame=fr_)
        con = cam.constraints.new("TRACK_TO")
        con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
        sc.timeline_markers.new(name, frame=start).camera = cam
        if start == 1:
            sc.camera = cam
    bpy.data.objects.remove(old)


def main():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sc, ele, info = build_scene("F")
    rig = AET.build_rig(sc, ele)
    animate_dance(sc, ele, rig)
    trim_dance_floor(sc, info, ele)
    AET.world_motion(sc, info)
    AET.warm_light(sc)
    cameras(sc, ele, rig)
    sc.frame_start, sc.frame_end, sc.render.fps = 1, NF, FPS
    sc.eevee.taa_render_samples = 28
    AET.add_song_to_timeline(sc)
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "elephant_dance_test.blend"), copy=True)
    with bpy.context.temp_override(scene=sc):
        if "--frames" in a:
            for f in [int(x) for x in a[a.index("--frames") + 1].split(",")]:
                sc.frame_set(f)
                sc.render.filepath = str(OUT / f"test_f{f:04d}.png")
                bpy.ops.render.render(write_still=True, scene=sc.name)
        elif "--render" in a:
            sc.render.filepath = str(OUT / "frames" / "f_####")
            sc.render.use_overwrite, sc.render.use_placeholder = False, True
            bpy.ops.render.render(animation=True, scene=sc.name)
            print("[dance] all frames rendered")


if __name__ == "__main__":
    main()
