"""
Full cast lineup: 5 redesigned animals (back row) + 6 human children (front row).
Usage: blender -b --python pipeline/lookdev/render_lineup_11.py [-- --preview]
       -> output/lookdev/cast_lineup_11.png
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "archive"))
import bpy                                    # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animals_v2 as A2                       # noqa: E402
import elephant                               # noqa: E402
import environments                           # noqa: E402
import humans_v1_six_children as humans       # noqa: E402  (the six v1 children this lineup was made for)
import lib                                    # noqa: E402

# one gentle arc, alternating animals and children (children a step forward) - nobody hides anybody
CAST = [("monkey", -3.75, 0.55), ("baby_crawler", -3.0, -0.35), ("rabbit", -2.3, 0.45), ("baby_girl", -1.65, -0.45),
        ("toddler_boy", -1.0, -0.35), ("elephant", 0.0, 0.75), ("toddler_girl", 0.95, -0.35), ("lion", 1.75, 0.45),
        ("boy_dancer", 2.5, -0.2), ("bear", 3.3, 0.55), ("girl_leader", 4.05, -0.05)]


def main():
    preview = "--preview" in sys.argv
    sc = lib.new_scene("Cast11")
    env, rig = lib.collection(sc, "Env"), lib.collection(sc, "CamLights")
    info = environments.build_G(sc, env)
    h, cam = info["height_fn"], Vector((0.15, -6.0, 1.25))
    for kind, x, y in CAST:
        loc = Vector((x, y, float(h(x, y))))
        d = cam - loc
        yaw = math.atan2(d.x, -d.y) + (0.30 if kind == "elephant" else 0.12 * (1 if x < 0 else -1))
        if kind == "baby_crawler":
            yaw += 0.6
        head = loc + Vector((0, 0, 0.8))
        gaze = Matrix.Rotation(-yaw, 3, "Z") @ (cam - head).normalized()
        coll = lib.collection(sc, f"C_{kind}")
        if kind == "elephant":
            elephant.build_elephant(coll, "F", loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
        elif kind in A2.BUILDERS:
            A2.BUILDERS[kind](coll, loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
        else:
            humans.build_child(coll, kind, loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
    lib.camera(sc, rig, tuple(cam), (0.15, 0.2, 0.58), lens=26, fstop=7.1, focus=6.3)
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=80, volumes=False, preview=preview)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    out = lib.ROOT / "output" / "lookdev"
    sc.render.filepath = str(out / ("cast_lineup_11_preview.png" if preview else "cast_lineup_11.png"))
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(write_still=True, scene=sc.name)
    if not preview:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "cast_lineup_11.blend"), copy=True)
    print("[cast] done")


main()
