"""
Production: S01 (lead-in) + S02 (intro) - storyboard shots S01_01..S02_06.
Shot times and choreography are tuned to the reference song; adjust them to your own timeline.json.

  blender -b --python pipeline/lookdev/produce_S01_S02.py -- --frames 30,150,320,400,460
  blender -b --python pipeline/lookdev/produce_S01_S02.py -- --render [--range 1-480]
  python3 pipeline/lookdev/produce_S01_S02.py --mux 1-480        # approval clip with original song
"""
import json
import math
import subprocess
import sys
from pathlib import Path

if "--mux" in sys.argv:                                   # plain python: frames + original song
    ROOT = Path(__file__).resolve().parents[2]
    f0, f1 = map(int, sys.argv[sys.argv.index("--mux") + 1].split("-"))
    out = ROOT / "output" / "production" / f"opening_{(f1 - f0 + 1) // 24}s_for_approval.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "24", "-start_number", str(f0),
                    "-i", str(ROOT / "output/production/frames/f_%04d.png"), "-ss", f"{(f0 - 1) / 24:.3f}",
                    "-t", f"{(f1 - f0 + 1) / 24:.3f}", "-i", str(ROOT / json.loads((ROOT / "timeline.json").read_text())["audio"]["file"]),
                    "-map", "0:v", "-map", "1:a", "-frames:v", str(f1 - f0 + 1), "-c:v", "libx264", "-preset", "slow",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-af", f"afade=t=out:st={(f1 - f0 + 1) / 24 - 0.4:.2f}:d=0.4", "-movflags", "+faststart",
                    str(out)], check=True)
    print("wrote", out)
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402

import prod_common as P                       # noqa: E402
from prod_common import F, pulse, ss          # noqa: E402

F0, F1 = 1, 533                               # S01 + S02 (0.000 - 22.221 s)
HIDE = {"elephant": (5.9, 3.7), "monkey": (-5.8, 3.3), "lion": (4.2, 6.9), "rabbit": (-4.0, 6.5)}
PEEK_DX = {"elephant": -0.95, "monkey": 0.8, "lion": -0.8, "rabbit": 0.8}
PEEK_T = {"elephant": 12.423, "monkey": 12.98, "lion": 13.514, "rabbit": 14.071}   # one friend per beat
ARC = {"elephant": (0.0, 0.9), "monkey": (-1.8, 0.35), "rabbit": (-0.9, -0.15), "lion": (1.2, 0.1)}
ORDER = {"elephant": 0, "monkey": 1, "lion": 2, "rabbit": 3}
GIGGLE = (16.231, 17.345)
JUMP = (17.95, 18.15, 18.68, 0.30)            # crouch, take-off, land, height (downbeat at the end of the intro line)
BLINKS = {"elephant": [15.1, 19.6, 21.4], "monkey": [14.9, 18.9, 21.0], "lion": [15.4, 19.9],
          "rabbit": [16.0, 20.3]}


def position(kind, t):
    hide = HIDE[kind]
    peek = (hide[0] + PEEK_DX[kind], hide[1])
    pk = PEEK_T[kind]
    if t < 14.605:
        s = ss((t - (pk - 0.3)) / 0.3)
        return (hide[0] + PEEK_DX[kind] * s, hide[1]), 0.0
    ts = 14.605 + 0.08 * ORDER[kind]
    te = 16.12 + 0.03 * ORDER[kind]
    u = min(1.0, max(0.0, (t - ts) / (te - ts)))
    s = ss(u)
    x, y = peek[0] + (ARC[kind][0] - peek[0]) * s, peek[1] + (ARC[kind][1] - peek[1]) * s
    hops = 4 if kind == "elephant" else 5
    hop = (0.08 if kind == "elephant" else 0.13) * abs(math.sin(math.pi * u * hops)) * (0 < u < 1)
    return (x, y), hop


def animate(chars, env_v):
    for f in range(F0, F1 + 1):
        t = P.T(f)
        i, ph, down, L = P.beat(t)
        hit = math.exp(-ph * 6) * (1.3 if down else 1.0)
        sway = math.sin(math.pi * (t - P.BEATS[0]) / L)
        giggle = ss((t - GIGGLE[0]) / 0.1) * ss((GIGGLE[1] - t) / 0.1)
        groove = ss((t - 17.345) / 0.3)
        crouch = ss((t - JUMP[0]) / (JUMP[1] - JUMP[0])) if JUMP[0] < t < JUMP[1] else 0.0
        air_u = (t - JUMP[1]) / (JUMP[2] - JUMP[1])
        land = pulse(t, JUMP[2], 0.03, 0.14)
        for kind, c in chars.items():
            pk = PEEK_T[kind]
            visible = t >= pk - 0.45
            (x, y), hop = position(kind, t)
            if 0 < air_u < 1:
                hop += 4 * JUMP[3] * (0.75 if kind == "elephant" else 1.0) * air_u * (1 - air_u)
            if kind == "rabbit" and groove and not 0 < air_u < 1:
                hop += 0.12 * math.sin(math.pi * ph) * groove                    # rabbit: hops every beat
            peeking = ss((t - (pk - 0.3)) / 0.3) * (t < 14.7)
            yaw = P.face_audience((x, y), 0.25 if kind == "elephant" else 0.0)
            yaw += (-0.35 if HIDE[kind][0] > 0 else 0.35) * peeking                # lean round the bush
            sq = 0.04 * hit * groove * (hop < 0.01) + 0.10 * crouch + 0.12 * land - 0.06 * (hop > 0.03)
            P.key_root(c, f, (x, y), yaw, sq, hop, visible)
            air = min(1.0, hop / 0.1)
            wave = math.sin((t - pk) * 9) * peeking
            if kind == "elephant":
                legs = {}
                for leg in ("FL", "FR", "BL", "BR"):
                    mine = (i % 2 == 0) == (leg[1] == "R")
                    lift = 0.12 * max(0.0, math.sin(math.pi * (ph - 0.5) * 2)) * mine * groove * (leg[0] == "F")
                    lift += 0.08 * air
                    legs["leg_" + leg] = ((0, -lift, 0.03 * lift), (2.0 * lift if leg[0] == "F" else 0, 0, 0))
                trunk = {f"trunk{k}": (None, (0.25 * peeking + 0.2 * giggle + 0.1 * groove * hit + 0.15 * land - 0.04,
                                              0, (0.22 + 0.06 * k) * math.sin(math.pi * (t - P.BEATS[0]) / L - 0.5 * k)
                                              * (0.4 + 0.6 * groove) + 0.25 * wave))
                         for k in range(5)}
                P.key_bones(c, f, body=((0.05 * sway * groove, -0.04 * hit * groove - 0.06 * crouch, 0),
                                        (0.08 * crouch, 0.06 * math.sin(t * 2.4), -0.08 * sway * groove + 0.1 * peeking)),
                            head=(None, (0.07 * hit * groove - 0.12 * giggle, 0.1 * math.sin(t * 1.7),
                                         0.15 * giggle * math.sin(t * 40) + 0.08 * sway * groove)),
                            tail=(None, (0, 0, 0.5 * math.sin(t * 8))), **trunk, **legs)
                P.key_ears(c, f, 0.2 * math.sin(2 * math.pi * (ph - 0.3)) + 0.3 * peeking + 0.3 * land,
                           0.2 * land)
            else:
                arm_up = lambda s: (-0.3, -2.1 * s - 0.25 * s * math.sin((t - pk) * 8), 0.0)
                rest = (0.15 * math.sin(math.pi * ph) - 0.2, 0.0, 0.0)
                center_side = 1 if HIDE[kind][0] < 0 else -1                       # arm nearest the stage waves
                la = ra = rest
                if peeking:
                    la, ra = (arm_up(-1), rest) if center_side < 0 else (rest, arm_up(1))
                if giggle:
                    la = ra = (-0.55, 0.0, 0.3)                                    # hands on tummy, giggling
                    la = (-0.55, 0.0, 0.3)
                    ra = (-0.55, 0.0, -0.3)
                if groove:
                    if kind == "monkey":                                           # claps on every beat
                        c_ = pulse(t, P.BEATS[i], 0.05, 0.12)
                        la, ra = (-1.25 * max(c_, 0.35), 0, 0.38 * c_), (-1.25 * max(c_, 0.35), 0, -0.38 * c_)
                    elif kind == "lion":                                           # playful paw swipes
                        k_ = math.sin(math.pi * (t - P.BEATS[0]) / L)
                        la, ra = (-1.4 + 0.5 * k_, 0, 0.2), (-1.4 - 0.5 * k_, 0, -0.2)
                    else:                                                          # rabbit: happy arms
                        la, ra = (-0.8 - 0.3 * air, 0, 0.15), (-0.8 - 0.3 * air, 0, -0.15)
                if land or 0 < air_u < 1:
                    up = max(land, 0.8 * (0 < air_u < 1))
                    la, ra = (la[0] * (1 - up), 2.4 * up, 0), (ra[0] * (1 - up), -2.4 * up, 0)
                roll = 0.14 * giggle * math.sin(t * 38) - 0.12 * sway * groove + 0.25 * peeking * center_side
                P.key_bones(c, f, body=((0.05 * sway * groove * (kind == "lion"), -0.03 * hit * groove - 0.05 * crouch, 0),
                                        (0.15 * crouch - 0.1 * air * (kind == "rabbit"), 0.0, roll)),
                            head=(None, (0.06 * hit * groove, 0.3 * math.sin(t * 26) * groove * (kind == "lion") * 0.5,
                                         0.12 * sway * groove + 0.15 * giggle * math.sin(t * 30) + 0.2 * peeking * center_side)),
                            leg_L=((0, -0.08 * air, 0), (1.4 * 0.08 * air, 0, 0)),
                            leg_R=((0, -0.08 * air, 0), (1.4 * 0.08 * air, 0, 0)))
                P.key_arms(c, f, la, ra)
            blink = max([pulse(t, b, 0.05, 0.07) for b in BLINKS[kind]] + [0])
            joy = max(giggle, land, 0.6 * peeking)
            P.key_face(c, f, blink=blink, squint=0.5 * joy, brow=max(joy, groove * 0.3),
                       mouth=env_v[f - 1] * (0.85 + 0.15 * math.sin(t * 3 + ORDER[kind])) + 0.6 * giggle)


def bush_wiggle(sc):
    """Bushes and blooms jiggle on every beat of the second intro line (10.24-12.42 s)."""
    tex = bpy.data.textures.new(P.lib.PREFIX + "BushWiggle", "CLOUDS")
    tex.noise_scale = 0.35
    for name in ("G_Bushes", "G_HibiscusBlooms"):
        ob = sc.objects.get(P.lib.PREFIX + name)
        d = ob.modifiers.new("wiggle", "DISPLACE")
        d.texture, d.texture_coords, d.mid_level = tex, "GLOBAL", 0.5
        d.strength = 0.0
        d.keyframe_insert("strength", frame=F(10.0))
        for b in [b for b in P.BEATS if 10.2 < b < 12.5]:
            d.strength = 0.14
            d.keyframe_insert("strength", frame=F(b))
            d.strength = 0.02
            d.keyframe_insert("strength", frame=F(b) + 6)
        d.strength = 0.0
        d.keyframe_insert("strength", frame=F(12.8))


SHOTS = [
    # S01_01 crane down into the jungle -> S02_01 dolly along the flower path (one continuous move)
    (0.0, 10.24, [(0.0, (0.2, -12.0, 6.2), (0, 0.6, 0.6)), (1.974, (0.45, -15.2, 1.15), (0.2, -6.0, 0.9)),
                  (10.24, (-0.25, -8.6, 1.2), (0, 1.0, 0.85))], 28, 5.6),
    (10.24, 12.423, [((-1.6, -3.3, 1.4), (-4.8, 2.0, 0.9)), ((-0.2, -3.7, 1.4), (-4.2, 2.5, 0.9))], 30, 4.0),   # S02_02
    (12.423, 14.605, [((0, -5.3, 0.85), (0, 3.4, 1.35)), ((0, -4.9, 0.85), (0, 3.4, 1.35))], 24, 6.3),       # S02_03
    (14.605, 16.231, [((0, -6.6, 1.45), (0, 0.4, 0.75)), ((0, -5.8, 1.35), (0, 0.4, 0.75))], 26, 5.0),       # S02_04
    (16.231, 17.345, [((0.2, -4.3, 1.15), (-0.25, 0.35, 0.78)), ((-0.1, -4.0, 1.1), (-0.25, 0.35, 0.78))], 30, 3.2),
    (17.345, 22.3, [((0, -5.0, 1.4), (0, 0.5, 0.7)), ((0, -8.6, 3.8), (0, 0.6, 0.6))], 24, 5.6),             # S02_06
]


def main():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    global F1
    f0, f1 = (map(int, a[a.index("--range") + 1].split("-")) if "--range" in a else (F0, F1))
    sc, env, rigc, info = P.setup("Prod_S01_S02")
    chars = P.add_characters(sc, info, {k: HIDE[k] for k in ("elephant", "monkey", "lion", "rabbit")})
    animate(chars, P.vocal_envelope())
    bush_wiggle(sc)
    P.ambient(sc, info, F0, F1)
    P.cameras(sc, rigc, SHOTS)
    P.finish_and_render(sc, info, f0, f1, "S01_S02", a)


if __name__ == "__main__":
    main()
