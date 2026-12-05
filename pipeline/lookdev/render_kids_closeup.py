"""
Close-up preview of the three premium children on the dance stage.
Usage: blender -b --python pipeline/lookdev/render_kids_closeup.py [-- --preview]
       -> output/lookdev/kids_closeup.png
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy                                    # noqa: E402
from mathutils import Matrix, Vector          # noqa: E402

import environments                           # noqa: E402
import humans                                 # noqa: E402
import lib                                    # noqa: E402

CAST = [("baby", -0.62, -0.30, 0.55), ("boy", 0.02, 0.18, 0.0), ("girl", 0.68, 0.10, -0.15)]   # kind, x, y, extra yaw


def main():
    preview = "--preview" in sys.argv
    sc = lib.new_scene("KidsCloseup")
    env, rig = lib.collection(sc, "Env"), lib.collection(sc, "CamLights")
    info = environments.build_G(sc, env)
    h, cam = info["height_fn"], Vector((0.05, -3.15, 0.74))
    for kind, x, y, yo in CAST:
        loc = Vector((x, y, float(h(x, y))))
        d = cam - loc
        yaw = math.atan2(d.x, -d.y) + yo
        head = loc + Vector(humans.CHILDREN[kind]["head"][0])
        gaze = Matrix.Rotation(-yaw, 3, "Z") @ (cam - head).normalized()
        humans.build_child(lib.collection(sc, f"K_{kind}"), kind, loc=tuple(loc), rot_z=yaw, gaze=tuple(gaze))
    lib.camera(sc, rig, tuple(cam), (0.05, 0.1, 0.62), lens=42, fstop=2.8, focus=3.25)
    lib.light("KidsKey", rig, "AREA", (-1.6, -2.4, 2.0), 160, color=(1.0, 0.95, 0.88), size=2.5, target=(0.05, 0.1, 0.6))
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"], samples=96, volumes=False, preview=preview)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    out = lib.ROOT / "output" / "lookdev"
    sc.render.filepath = str(out / ("kids_closeup_preview.png" if preview else "kids_closeup.png"))
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(write_still=True, scene=sc.name)
    if not preview:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "kids_closeup.blend"), copy=True)
    print("[kids] done")


main()
