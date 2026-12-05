"""
Character lineup v2 (redesigned animals + unchanged elephant) on the dance stage.
Usage: blender -b --python pipeline/lookdev/render_lineup_v2.py  -> output/lookdev/character_lineup_v2.png
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy                                    # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animals_v2 as A2                       # noqa: E402
import elephant                               # noqa: E402
import environments                           # noqa: E402
import lib                                    # noqa: E402

CAST = [("monkey", -2.15, 0.25), ("rabbit", -1.05, -0.2), ("elephant", 0.0, 0.75), ("lion", 1.15, -0.15),
        ("bear", 2.3, 0.35)]


def main():
    sc = lib.new_scene("LineupV2")
    env, rig = lib.collection(sc, "Env"), lib.collection(sc, "CamLights")
    info = environments.build_G(sc, env)
    h, cam = info["height_fn"], Vector((0.0, -6.4, 1.45))
    for kind, x, y in CAST:
        loc = Vector((x, y, float(h(x, y))))
        d = cam - loc
        yaw = math.atan2(d.x, -d.y) + (0.30 if kind == "elephant" else 0.18 * (1 if x < 0 else -1))
        head = loc + Vector((0, 0, 1.0))
        gaze = Matrix.Rotation(-yaw, 3, "Z") @ (cam - head).normalized()
        coll = lib.collection(sc, f"V2_{kind}")
        if kind == "elephant":
            elephant.build_elephant(coll, "F", loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
        else:
            A2.BUILDERS[kind](coll, loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
    lib.camera(sc, rig, tuple(cam), (0.0, 0.3, 0.72), lens=33, fstop=5.0, focus=(cam - Vector((0, 0.3, 0.8))).length)
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=80, volumes=False)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    out = lib.ROOT / "output" / "lookdev"
    sc.render.filepath = str(out / "character_lineup_v2.png")
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(write_still=True, scene=sc.name)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "character_lineup_v2.blend"), copy=True)
    print("[lineup] done")


main()
