"""
Render the static look-development previews (one image per style).

Render size / engine come from timeline.json (1280x720, EEVEE) - the
outdated config.json is not used.

Usage (from the project folder):
    blender -b --python pipeline/lookdev/render_lookdev.py -- --style A
    blender -b --python pipeline/lookdev/render_lookdev.py -- --style all --save
    add --preview for a fast half-resolution test
Outputs: output/lookdev/style_<X>_*.png  (+ .blend with --save)
"""
import math
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy                                     # noqa: E402
from mathutils import Matrix, Vector           # noqa: E402

import elephant                                # noqa: E402
import environments                            # noqa: E402
import lib                                     # noqa: E402

OUT = lib.ROOT / "output" / "lookdev"


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    style = a[a.index("--style") + 1] if "--style" in a else "all"
    return (["A", "B", "C"] if style == "all" else [style.upper()]), "--preview" in a, "--save" in a


def build_scene(style, preview=False):
    """Build environment + elephant + camera + render settings (no render). Reused by animation."""
    sc = lib.new_scene(f"LookDev_{style}")
    env = lib.collection(sc, f"{style}_Environment")
    chars = lib.collection(sc, f"{style}_Characters")
    rig = lib.collection(sc, f"{style}_CameraLights")
    info = environments.BUILDERS[style](sc, env)

    # elephant faces the camera in 3/4 view, eyes looking into the lens
    eloc = Vector(info["elephant"])
    cam = Vector(info["camera"])
    d = cam - eloc
    yaw = math.atan2(d.x, -d.y) + info.get("angle_offset", 0.3)
    s = info.get("scale", 1.0)
    head = eloc + Matrix.Rotation(yaw, 3, "Z") @ (elephant.HEAD * s)
    gaze_world = (cam - head).normalized()
    gaze_local = Matrix.Rotation(-yaw, 3, "Z") @ gaze_world
    ele = elephant.build_elephant(chars, style, loc=tuple(eloc), rot_z=yaw, scale=s,
                                  gaze=tuple(gaze_local))

    focus = (cam - head).length
    lib.camera(sc, rig, info["camera"], info["target"], lens=info["lens"], fstop=info["fstop"],
               focus=focus)
    lib.configure_render(sc, look=info["look"], exposure=info["exposure"],
                         samples=info.get("samples", 64), volumes=info["volumes"], preview=preview)
    lib.compositor(sc, bloom=info["bloom"], bloom_threshold=info["bloom_threshold"])
    return sc, ele, info


def build_and_render(style, preview, save):
    t0 = time.time()
    sc, ele, info = build_scene(style, preview)
    t_env = time.time() - t0

    OUT.mkdir(parents=True, exist_ok=True)
    name = environments.NAMES[style] + ("_preview" if preview else "")
    sc.render.filepath = str(OUT / f"{name}.png")
    t1 = time.time()
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(write_still=True, scene=sc.name)
    t_render = time.time() - t1
    if save:
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{name}.blend"), copy=True)
    tris = sum(len(o.data.polygons) for o in sc.objects if o.type == "MESH")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3   # macOS: bytes
    print(f"[lookdev] {style}: build {t_env:.1f}s, render {t_render:.1f}s, objects {len(sc.objects)}, "
          f"faces {tris:,}, peak RAM {peak:.2f} GB -> {sc.render.filepath}")


def main():
    styles, preview, save = args()
    for st in styles:
        build_and_render(st, preview, save)


if __name__ == "__main__":
    main()
