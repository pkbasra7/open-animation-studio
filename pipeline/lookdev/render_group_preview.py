"""
Group character preview: elephant + monkey, lion, rabbit, bear on the jungle dance stage.
Usage: blender -b --python pipeline/lookdev/render_group_preview.py   -> output/lookdev/group_preview.png
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy                                    # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import animals                                # noqa: E402
import elephant                               # noqa: E402
import environments                           # noqa: E402
import lib                                    # noqa: E402

# (kind, x, y, scale): elephant centre, friends in a gentle arc, all on the short lawn
CAST = [("elephant", 0.0, 0.85, 1.0), ("monkey", -2.05, 0.35, 1.0), ("rabbit", -1.05, -0.15, 1.0),
        ("lion", 1.1, -0.1, 1.0), ("bear", 2.1, 0.4, 1.02)]


def main():
    sc = lib.new_scene("GroupPreview")
    env, chars, rig = (lib.collection(sc, n) for n in ("G_Environment", "G_Characters", "G_CameraLights"))
    info = environments.build_G(sc, env)
    h, cam = info["height_fn"], Vector(info["camera"])
    for kind, x, y, s in CAST:
        loc = Vector((x, y, float(h(x, y))))
        head = loc + Vector((0, 0, (elephant.HEAD.z if kind == "elephant" else animals.H.z) * s))
        d = cam - loc
        yaw = math.atan2(d.x, -d.y) + (0.30 if kind == "elephant" else 0.12 * (1 if x < 0 else -1))
        gaze = Matrix.Rotation(-yaw, 3, "Z") @ (cam - head).normalized()
        if kind == "elephant":
            elephant.build_elephant(chars, "F", loc=tuple(loc), rot_z=yaw, scale=s, gaze=tuple(gaze))
        else:
            sub = lib.collection(sc, f"G_{kind}")
            animals.build_animal(sub, kind, loc=tuple(loc), rot_z=yaw, scale=s, gaze=tuple(gaze))
    lib.camera(sc, rig, info["camera"], info["target"], lens=info["lens"], fstop=info["fstop"],
               focus=(cam - Vector((0, 0.3, 0.8))).length)
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=info["samples"], volumes=False)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    out = lib.ROOT / "output" / "lookdev"
    out.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(out / "group_preview.png")
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(write_still=True, scene=sc.name)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "group_preview.blend"), copy=True)
    print("[group] done")


main()
