"""
Jungle Animal Dance Party - Baby Elephant test scene (Blender 5.x, EEVEE)
=========================================================================

Builds an original, cute blue baby elephant in a colourful tropical jungle,
with soft lighting and a 5-second (150 frames @ 30 fps) dance loop.

Safe to re-run: everything is built inside its own scene called
"JungleElephant" and every datablock is prefixed "JE_". Re-running replaces
only that scene; nothing else in your .blend file is touched.

Tuned for Apple M1 / 8 GB RAM:
  * EEVEE (Metal GPU), ray tracing off, 256 MB shadow pool
  * shared (instanced) meshes - one sphere mesh reused by ~300 objects
  * moderate sample counts; a half-resolution "preview" render mode

USAGE (run from the project folder)
-----------------------------------
Open in Blender and preview interactively:
    blender --python create_jungle_elephant.py
    (then press SPACE in the viewport to play the dance)

Headless (no window):
    blender -b --python create_jungle_elephant.py -- --render still     # 1 PNG frame
    blender -b --python create_jungle_elephant.py -- --render preview   # 960x540 MP4
    blender -b --python create_jungle_elephant.py -- --render final     # 1920x1080 MP4
Add  --save  to also save output/elephant/jungle_elephant.blend
Add  --frame N  to choose the still frame (default 75).
"""

import bpy
import bmesh
import math
import random
import sys
import time
import warnings
from pathlib import Path

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
SCENE_NAME = "JungleElephant"
PREFIX = "JE_"
FPS = 30                 # matches config.json
FRAME_START, FRAME_END = 1, 150   # 5 seconds
BEAT = 15                # 120 BPM -> one beat every 15 frames


def project_root():
    try:
        here = Path(__file__).resolve().parent
        if (here / "config.json").exists():
            return here
    except NameError:
        pass
    if bpy.data.filepath:
        return Path(bpy.data.filepath).resolve().parent
    return Path.cwd()


ROOT = project_root()
OUT_DIR = ROOT / "output" / "elephant"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = {"render": None, "save": False, "frame": 75}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--render" and i + 1 < len(argv):
            opts["render"] = argv[i + 1]
            i += 1
        elif a == "--save":
            opts["save"] = True
        elif a == "--frame" and i + 1 < len(argv):
            opts["frame"] = int(argv[i + 1])
            i += 1
        i += 1
    if opts["render"] not in (None, "still", "preview", "final"):
        sys.exit("--render must be one of: still, preview, final")
    return opts


# --------------------------------------------------------------------------
# Scene setup / cleanup (only touches our own scene and JE_ datablocks)
# --------------------------------------------------------------------------
def fresh_scene():
    old = bpy.data.scenes.get(SCENE_NAME)
    if old:
        for ob in list(old.objects):
            if ob.name.startswith(PREFIX):
                bpy.data.objects.remove(ob, do_unlink=True)
        for coll in list(old.collection.children_recursive):
            if coll.name.startswith(PREFIX):
                bpy.data.collections.remove(coll)
        if len(bpy.data.scenes) > 1:
            bpy.data.scenes.remove(old)
        else:  # never leave the file with zero scenes
            old.name = SCENE_NAME + "_old"
    # purge unused JE_ datablocks from earlier runs
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.cameras, bpy.data.lights, bpy.data.worlds):
        for block in list(coll):
            if block.name.startswith(PREFIX) and block.users == 0:
                coll.remove(block)

    scene = bpy.data.scenes.new(SCENE_NAME)
    if bpy.context.window is not None:
        bpy.context.window.scene = scene
    main = bpy.data.collections.new(PREFIX + "Elephant")
    jungle = bpy.data.collections.new(PREFIX + "Jungle")
    rig = bpy.data.collections.new(PREFIX + "Camera_Lights")
    for c in (main, jungle, rig):
        scene.collection.children.link(c)
    return scene, main, jungle, rig


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def _principled(mat):
    if mat.node_tree is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mat.use_nodes = True
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    n = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    out = next(o for o in mat.node_tree.nodes if o.type == "OUTPUT_MATERIAL")
    mat.node_tree.links.new(n.outputs[0], out.inputs[0])
    return n


def _set(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def make_mat(name, color, rough=0.5, sss=0.0, sheen=0.0, coat=0.0,
             emit=0.0, spec=0.5):
    mat = bpy.data.materials.new(PREFIX + name)
    b = _principled(mat)
    rgba = (*color, 1.0)
    _set(b, "Base Color", rgba)
    _set(b, "Roughness", rough)
    _set(b, "Specular IOR Level", spec)
    if sss:
        _set(b, "Subsurface Weight", sss)
        _set(b, "Subsurface Radius", (0.9, 0.5, 0.35))
        _set(b, "Subsurface Scale", 0.05)
    if sheen:
        _set(b, "Sheen Weight", sheen)
        _set(b, "Sheen Roughness", 0.4)
    if coat:
        _set(b, "Coat Weight", coat)
        _set(b, "Coat Roughness", 0.05)
    if emit:
        _set(b, "Emission Color", rgba)
        _set(b, "Emission Strength", emit)
    mat.diffuse_color = rgba          # solid-mode viewport colour
    return mat


def ramp_mat(name, stops, coord="Generated", noise_scale=None,
             wave_scale=None, rough=0.8):
    """Principled material whose colour comes from a noise or wave texture."""
    mat = bpy.data.materials.new(PREFIX + name)
    b = _principled(mat)
    nt = mat.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    if wave_scale:
        tex = nt.nodes.new("ShaderNodeTexWave")
        tex.wave_type = "BANDS"
        tex.bands_direction = "Z"
        tex.inputs["Scale"].default_value = wave_scale
        tex.inputs["Distortion"].default_value = 2.0
    else:
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise_scale or 5.0
        tex.inputs["Detail"].default_value = 3.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = stops[0][0], (*stops[0][1], 1)
    els[1].position, els[1].color = stops[-1][0], (*stops[-1][1], 1)
    for pos, col in stops[1:-1]:
        e = els.new(pos)
        e.color = (*col, 1)
    nt.links.new(tc.outputs[coord], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    _set(b, "Roughness", rough)
    _set(b, "Specular IOR Level", 0.3)
    mat.diffuse_color = (*stops[len(stops) // 2][1], 1)
    return mat


# --------------------------------------------------------------------------
# Shared meshes (memory friendly: one mesh, many objects)
# --------------------------------------------------------------------------
_MESH_CACHE = {}


def _finish_mesh(me, bm):
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(None)       # one slot; material is set per object


def sphere_mesh(res="hi"):
    key = "sphere_" + res
    if key not in _MESH_CACHE:
        u, v = {"hi": (48, 24), "mid": (32, 16), "lo": (20, 10)}[res]
        me = bpy.data.meshes.new(PREFIX + "Sphere_" + res)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
        _finish_mesh(me, bm)
        _MESH_CACHE[key] = me
    return _MESH_CACHE[key]


def cylinder_mesh():
    if "cyl" not in _MESH_CACHE:
        me = bpy.data.meshes.new(PREFIX + "Cylinder")
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12,
                              radius1=1.0, radius2=1.0, depth=1.0)
        _finish_mesh(me, bm)
        _MESH_CACHE["cyl"] = me
    return _MESH_CACHE["cyl"]


def leaf_mesh():
    """Pointed tropical leaf, base at origin, 2 units long along +X,
    with a gentle droop baked in."""
    if "leaf" not in _MESH_CACHE:
        me = bpy.data.meshes.new(PREFIX + "Leaf")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
        for vtx in bm.verts:
            x, y, z = vtx.co
            t = (x + 1.0) / 2.0                       # 0 at base, 1 at tip
            taper = 1.0 - 0.55 * max(x, 0.0)          # pointier tip
            ny = y * 0.30 * taper
            nz = z * 0.035 - 0.45 * t * t + 0.25 * ny * ny  # droop + cupped
            vtx.co = (x + 1.0, ny, nz)
        _finish_mesh(me, bm)
        _MESH_CACHE["leaf"] = me
    return _MESH_CACHE["leaf"]


# --------------------------------------------------------------------------
# Object helpers
# --------------------------------------------------------------------------
def empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, size=0.2):
    ob = bpy.data.objects.new(PREFIX + name, None)
    ob.empty_display_size = size
    coll.objects.link(ob)
    ob.parent = parent
    ob.location, ob.rotation_euler = loc, rot
    return ob


def part(name, coll, mesh, mat, loc=(0, 0, 0), scale=(1, 1, 1),
         rot=(0, 0, 0), parent=None):
    ob = bpy.data.objects.new(PREFIX + name, mesh)
    coll.objects.link(ob)
    ob.parent = parent
    ob.location, ob.rotation_euler = loc, rot
    ob.scale = scale if hasattr(scale, "__len__") else (scale,) * 3
    if mat is not None:
        slot = ob.material_slots[0]
        slot.link = "OBJECT"
        slot.material = mat
    return ob


def ball(name, coll, mat, loc, scale, rot=(0, 0, 0), parent=None, res="hi"):
    return part(name, coll, sphere_mesh(res), mat, loc, scale, rot, parent)


def tube(name, coll, mat, points, radii, bevel, parent=None,
         loc=(0, 0, 0), rot=(0, 0, 0)):
    """Smooth bevelled Bezier curve - used for trunk, smile, brows, palms."""
    cu = bpy.data.curves.new(PREFIX + name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 12
    cu.bevel_depth = bevel
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    sp.use_smooth = True
    for bp, co, r in zip(sp.bezier_points, points, radii):
        bp.co = co
        bp.handle_left_type = bp.handle_right_type = "AUTO"
        bp.radius = r
    cu.materials.append(mat)
    ob = bpy.data.objects.new(PREFIX + name, cu)
    coll.objects.link(ob)
    ob.parent = parent
    ob.location, ob.rotation_euler = loc, rot
    return ob


def on_surface(center, radii, x, z, inset=0.0):
    """Front (-Y) surface point of an ellipsoid at given x/z offsets."""
    k = 1.0 - (x / radii[0]) ** 2 - (z / radii[2]) ** 2
    y = -radii[1] * math.sqrt(max(k, 0.0)) + inset
    return (center[0] + x, center[1] + y, center[2] + z)


def add_driver(ob, path, index, expression):
    """Simple-expression driver (runs without Python auto-exec)."""
    fc = ob.driver_add(path, index)
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = expression
    return fc


def key(ob, path, index, frames_values):
    """Insert keyframes [(frame, value), ...] on one channel."""
    for f, v in frames_values:
        getattr(ob, path)[index] = v
        ob.keyframe_insert(path, index=index, frame=f)


def key_vec(ob, path, frames_values):
    for f, v in frames_values:
        setattr(ob, path, v)
        ob.keyframe_insert(path, frame=f)


R = math.radians


# --------------------------------------------------------------------------
# The baby elephant
# --------------------------------------------------------------------------
def build_elephant(coll):
    skin = make_mat("Skin_BabyBlue", (0.16, 0.42, 0.90), rough=0.45,
                    sss=0.12, sheen=0.35, spec=0.4)
    belly = make_mat("Skin_Belly", (0.42, 0.66, 1.00), rough=0.5,
                     sss=0.10, sheen=0.35, spec=0.4)
    tuft_m = make_mat("Tuft_Blue", (0.07, 0.24, 0.70), rough=0.6, sheen=0.6)
    ear_pink = make_mat("Ear_Pink", (1.00, 0.36, 0.52), rough=0.55,
                        sss=0.2, sheen=0.3)
    cheek = make_mat("Cheek_Pink", (1.00, 0.30, 0.45), rough=0.7)
    white = make_mat("Eye_White", (0.95, 0.95, 0.95), rough=0.15, coat=0.6)
    iris = make_mat("Eye_Iris", (0.16, 0.07, 0.03), rough=0.2, coat=1.0)
    pupil = make_mat("Eye_Pupil", (0.005, 0.005, 0.01), rough=0.15, coat=1.0)
    shine = make_mat("Eye_Highlight", (1.0, 1.0, 1.0), emit=3.0)
    mouth = make_mat("Mouth", (0.14, 0.02, 0.05), rough=0.5)
    brow = make_mat("Brow", (0.04, 0.12, 0.42), rough=0.6)
    nail = make_mat("Toenail", (0.96, 0.90, 0.78), rough=0.35, coat=0.3)

    # --- hierarchy ---------------------------------------------------------
    root = empty("Elephant_Root", coll, size=0.6)          # sway / hop / twist
    bodyc = empty("Body_Ctrl", coll, parent=root, size=0.5)  # bounce / roll / squash

    # --- body --------------------------------------------------------------
    ball("Body", coll, skin, (0, 0.12, 0.92), (0.70, 0.75, 0.62), parent=bodyc)
    ball("Belly", coll, belly, (0, -0.36, 0.86), (0.42, 0.30, 0.42),
         parent=bodyc)
    tail = empty("Tail_Pivot", coll, (0, 0.84, 1.0), (R(-35), 0, 0), bodyc)
    ball("Tail", coll, skin, (0, 0.0, -0.14), (0.04, 0.04, 0.16), parent=tail)
    ball("Tail_Tuft", coll, tuft_m, (0, 0.0, -0.30), (0.06, 0.06, 0.07),
         parent=tail)
    add_driver(tail, "rotation_euler", 1, "0.45*sin(frame*0.4)")

    # --- short chubby legs (on root so they stay planted while body bounces)
    legs = {}
    for name, x, y in (("FL", -0.33, -0.22), ("FR", 0.33, -0.22),
                       ("BL", -0.33, 0.42), ("BR", 0.33, 0.42)):
        piv = empty("Leg_" + name, coll, (x, y, 0.55), parent=root, size=0.15)
        ball("Leg_" + name + "_Mesh", coll, skin, (0, 0, -0.26),
             (0.21, 0.21, 0.31), parent=piv)
        ball("Foot_" + name, coll, belly, (0, 0, -0.52), (0.19, 0.19, 0.05),
             parent=piv, res="mid")
        for j, dx in enumerate((-0.08, 0.0, 0.08)):
            ball(f"Nail_{name}_{j}", coll, nail, (dx, -0.155, -0.47),
                 (0.05, 0.03, 0.045), parent=piv, res="lo")
        legs[name] = piv

    # --- head --------------------------------------------------------------
    neck = empty("Head_Pivot", coll, (0, -0.30, 1.25), parent=bodyc, size=0.3)
    H = (0, -0.15, 0.45)
    HR = (0.68, 0.62, 0.62)
    head = ball("Head", coll, skin, H, HR, parent=neck)

    for i, (dx, dz) in enumerate(((-0.07, 0.59), (0.0, 0.63), (0.07, 0.59))):
        ball(f"Head_Tuft_{i}", coll, tuft_m, (H[0] + dx, H[1] + 0.02, H[2] + dz),
             (0.075, 0.075, 0.085), parent=neck, res="mid")

    # eyes: each eye is grouped under a pivot (used for blinking)
    eyes = []
    for side in (-1, 1):
        loc = on_surface(H, HR, 0.25 * side, 0.08, inset=0.08)
        ep = empty(f"Eye_{'L' if side < 0 else 'R'}", coll, loc,
                   (0, 0, R(12) * side), parent=neck, size=0.1)
        s = "L" if side < 0 else "R"
        ball("Eye_White_" + s, coll, white, (0, 0, 0), (0.15, 0.12, 0.18),
             parent=ep)
        ball("Eye_Iris_" + s, coll, iris, (0, -0.095, -0.01),
             (0.10, 0.04, 0.12), parent=ep)
        ball("Eye_Pupil_" + s, coll, pupil, (0, -0.118, -0.01),
             (0.065, 0.03, 0.08), parent=ep)
        ball("Eye_Shine_" + s, coll, shine, (0.035, -0.148, 0.05),
             (0.034, 0.012, 0.034), parent=ep, res="lo")
        ball("Eye_Shine2_" + s, coll, shine, (-0.03, -0.142, -0.055),
             (0.017, 0.008, 0.017), parent=ep, res="lo")
        eyes.append(ep)

        # friendly raised eyebrow
        bl = on_surface(H, HR, 0.25 * side, 0.31, inset=-0.01)
        tube("Brow_" + s, coll, brow,
             [(-0.07, 0.01, -0.01), (0, 0, 0.022), (0.07, 0.01, -0.01)],
             [1, 1, 1], 0.016, parent=neck, loc=bl, rot=(0, R(-8) * side, 0))

        # rosy cheek
        cl = on_surface(H, HR, 0.41 * side, -0.13, inset=0.035)
        ball("Cheek_" + s, coll, cheek, cl, (0.10, 0.04, 0.07),
             (0, 0, R(38) * side), parent=neck, res="mid")

    # smile (corners peek out either side of the trunk)
    ml = on_surface(H, HR, 0.0, -0.30, inset=0.01)
    tube("Smile", coll, mouth,
         [(-0.30, 0.075, 0.10), (-0.18, 0.02, -0.01), (0, -0.01, -0.05),
          (0.18, 0.02, -0.01), (0.30, 0.075, 0.10)],
         [0.8, 1, 1, 1, 0.8], 0.026, parent=neck, loc=ml)

    # curved trunk (bevelled curve, tapering, tip curls up and out)
    tl = on_surface(H, HR, 0.0, -0.12, inset=0.12)
    trunk = empty("Trunk_Pivot", coll, tl, parent=neck, size=0.15)
    tube("Trunk", coll, skin,
         [(0, 0, 0), (0, -0.18, -0.12), (0, -0.26, -0.32), (0.03, -0.30, -0.50),
          (0.14, -0.34, -0.60), (0.25, -0.38, -0.52)],
         [1.0, 0.88, 0.74, 0.64, 0.58, 0.56], 0.15, parent=trunk)
    # little trunk rings
    for i, (y, z, s_) in enumerate(((-0.255, -0.30, 0.115), (-0.27, -0.40, 0.10))):
        ring = ball(f"Trunk_Ring_{i}", coll, belly, (0, y - 0.005, z),
                    (s_, s_ * 0.9, 0.012), parent=trunk, res="mid")
        ring.rotation_euler = (R(-12), 0, 0)

    # big floppy ears with pink insides
    ears = {}
    for side in (-1, 1):
        s = "L" if side < 0 else "R"
        piv = empty("Ear_" + s, coll, (H[0] + 0.55 * side, H[1] + 0.05, H[2] + 0.12),
                    (0, R(10) * side, R(15) * side), parent=neck, size=0.2)
        ball("Ear_Outer_" + s, coll, skin, (0.42 * side, 0.05, -0.05),
             (0.50, 0.08, 0.56), parent=piv)
        ball("Ear_Inner_" + s, coll, ear_pink, (0.43 * side, -0.02, -0.08),
             (0.37, 0.05, 0.42), parent=piv)
        ears[side] = piv

    return dict(root=root, body=bodyc, neck=neck, head=head, trunk=trunk,
                eyes=eyes, ears=ears, legs=legs)


# --------------------------------------------------------------------------
# 5-second dance (keyframes - editable in the Dope Sheet / Graph Editor)
# --------------------------------------------------------------------------
def animate_elephant(e):
    root, body, neck, trunk = e["root"], e["body"], e["neck"], e["trunk"]

    # Part 1 (frames 1-60): side sway with bounce, head + trunk follow-through
    sway = [(1, 0), (8, 0.13), (23, -0.13), (38, 0.13), (53, -0.13), (60, 0)]
    key(root, "location", 0, sway)
    key(body, "rotation_euler", 1,
        [(f, v * 0.7) for f, v in sway])                       # lean into sway
    key(neck, "rotation_euler", 1,
        [(f, -v * 1.1) for f, v in sway] + [(90, 0), (97, 0.12), (105, -0.12),
                                            (112, 0.12), (120, 0)])

    # continuous little bounce on every half-beat until the hop
    bounce = []
    for f in range(1, 121, BEAT):
        bounce += [(f, 0.0), (f + 7, -0.07)]
    bounce.append((120, 0.0))
    key(body, "location", 2, bounce)

    # Trunk: swing side to side (part 1), wave up during taps (part 2),
    # swing with twist (part 3), lift on the hop (part 4)
    key(trunk, "rotation_euler", 1,
        [(1, 0), (8, -0.45), (23, 0.45), (38, -0.45), (53, 0.45), (60, 0),
         (68, 0.55), (76, -0.55), (84, 0.55), (90, 0),
         (97, -0.4), (105, 0.4), (112, -0.4), (120, 0), (150, 0)])
    key(trunk, "rotation_euler", 0,
        [(1, 0), (60, 0), (68, -0.75), (76, -0.65), (84, -0.75), (90, 0),
         (120, 0), (129, -0.7), (139, 0.18), (146, 0), (150, 0)])

    # Part 2 (frames 60-90): alternating front-leg taps + happy head nods
    key(e["legs"]["FL"], "rotation_euler", 0,
        [(60, 0), (64, -0.55), (68, 0), (76, 0), (80, -0.55), (84, 0),
         (120, 0), (131, -0.35), (139, 0)])
    key(e["legs"]["FR"], "rotation_euler", 0,
        [(68, 0), (72, -0.55), (76, 0), (82, 0), (86, -0.55), (90, 0),
         (120, 0), (131, -0.35), (139, 0)])
    for b in ("BL", "BR"):
        key(e["legs"][b], "rotation_euler", 0,
            [(120, 0), (131, 0.35), (139, 0)])
    key(neck, "rotation_euler", 0,
        [(60, 0), (66, 0.10), (72, -0.04), (78, 0.10), (84, -0.04), (90, 0),
         (120, 0), (129, -0.12), (139, 0.08), (146, 0)])

    # Part 3 (frames 90-120): cheeky hip twist
    key(root, "rotation_euler", 2,
        [(90, 0), (97, 0.32), (105, -0.32), (112, 0.32), (120, 0)])

    # Part 4 (frames 120-150): squash, hop, land, settle (ends = start pose)
    key(root, "location", 2,
        [(1, 0), (124, 0), (133, 0.38), (140, 0), (150, 0)])
    key_vec(body, "scale",
            [(1, (1, 1, 1)), (120, (1, 1, 1)), (125, (1.07, 1.07, 0.88)),
             (131, (0.95, 0.95, 1.08)), (140, (1.08, 1.08, 0.88)),
             (146, (1, 1, 1)), (150, (1, 1, 1))])

    # Ears flap the whole time (bigger flap during the hop)
    flap = []
    for i, f in enumerate(range(1, 146, 8)):
        amp = 0.6 if 124 <= f <= 140 else 0.42
        flap.append((f, amp if i % 2 else 0.0))
    flap.append((150, 0.0))
    for side, ear in e["ears"].items():
        base = R(15) * side
        key(ear, "rotation_euler", 2, [(f, base - v * side) for f, v in flap])

    # Two friendly blinks
    for ep in e["eyes"]:
        key(ep, "scale", 2, [(1, 1), (38, 1), (40, 0.1), (43, 1),
                             (106, 1), (108, 0.1), (111, 1)])


# --------------------------------------------------------------------------
# Tropical jungle set
# --------------------------------------------------------------------------
def build_jungle(coll, rng):
    grass = ramp_mat("Grass", [(0.0, (0.05, 0.30, 0.02)), (0.5, (0.12, 0.45, 0.04)),
                               (1.0, (0.22, 0.55, 0.05))], noise_scale=0.35)
    clearing = ramp_mat("Clearing", [(0.0, (0.25, 0.55, 0.06)),
                                     (1.0, (0.40, 0.65, 0.10))], noise_scale=1.5)
    bark = ramp_mat("Palm_Bark", [(0.0, (0.22, 0.11, 0.04)),
                                  (0.5, (0.42, 0.24, 0.09)),
                                  (1.0, (0.30, 0.16, 0.06))],
                    coord="Object", wave_scale=3.0)
    leaf_mats = [make_mat(f"Leaf_{i}", c, rough=0.45, sheen=0.2)
                 for i, c in enumerate([(0.05, 0.45, 0.06), (0.10, 0.55, 0.05),
                                        (0.02, 0.35, 0.10), (0.18, 0.60, 0.08)])]
    bush_mats = [make_mat(f"Bush_{i}", c, rough=0.6, sheen=0.3)
                 for i, c in enumerate([(0.06, 0.38, 0.05), (0.12, 0.50, 0.08),
                                        (0.04, 0.30, 0.12)])]
    hill_mats = [make_mat(f"Hill_{i}", c, rough=0.8)
                 for i, c in enumerate([(0.12, 0.45, 0.15), (0.20, 0.55, 0.20),
                                        (0.30, 0.60, 0.30)])]
    coconut = make_mat("Coconut", (0.25, 0.13, 0.05), rough=0.6)
    rock = make_mat("Rock", (0.40, 0.38, 0.36), rough=0.8)
    stem_m = make_mat("Stem", (0.10, 0.45, 0.06), rough=0.6)
    cloud = make_mat("Cloud", (1.0, 1.0, 1.0), rough=0.9, emit=0.4)
    petal_mats = [make_mat(f"Petal_{i}", c, rough=0.4, sss=0.15)
                  for i, c in enumerate([(1.0, 0.15, 0.45), (1.0, 0.45, 0.02),
                                         (0.55, 0.15, 0.95), (1.0, 0.05, 0.08),
                                         (1.0, 0.85, 0.05), (0.15, 0.55, 1.0)])]
    flower_mid = make_mat("Flower_Center", (1.0, 0.75, 0.05), rough=0.5)
    wing_mats = [make_mat(f"Wing_{i}", c, rough=0.4, emit=0.15)
                 for i, c in enumerate([(1.0, 0.45, 0.02), (1.0, 0.2, 0.6),
                                        (0.3, 0.5, 1.0)])]
    bug_body = make_mat("Butterfly_Body", (0.05, 0.03, 0.02), rough=0.5)

    # ground + soft clearing
    me = bpy.data.meshes.new(PREFIX + "Ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=60.0)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(grass)
    g = bpy.data.objects.new(PREFIX + "Ground", me)
    coll.objects.link(g)

    me = bpy.data.meshes.new(PREFIX + "Clearing")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=64, radius=3.2)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(clearing)
    c = bpy.data.objects.new(PREFIX + "Clearing", me)
    c.location = (0, 0.8, 0.004)
    c.scale = (1.25, 1.0, 1.0)
    coll.objects.link(c)

    # distant rolling hills
    for i, (x, y, sx, sz) in enumerate([(-16, 30, 12, 6), (2, 34, 14, 7.5),
                                        (18, 30, 11, 6.5), (-6, 26, 9, 4.0),
                                        (11, 24, 8, 3.6)]):
        ball(f"Hill_{i}", coll, hill_mats[i % 3], (x, y, -1.0),
             (sx, 6, sz), res="mid")

    # fluffy clouds
    for i, (x, z) in enumerate([(-14, 9.5), (3, 11.5), (16, 9.0)]):
        cp = empty(f"Cloud_{i}", coll, (x, 45, z), size=1)
        for j in range(5):
            ball(f"Cloud_{i}_{j}", coll, cloud,
                 ((j - 2) * 1.3, 0, -abs(j - 2) * 0.35),
                 (1.6 - abs(j - 2) * 0.3,) * 3, parent=cp, res="lo")
        add_driver(cp, "location", 0, f"{x}+0.01*frame")

    # palm trees
    def palm(name, x, y, h, lean, turn):
        top = (lean, 0.0, h)
        trunk = tube(name + "_Trunk", coll, bark,
                     [(0, 0, 0), (lean * 0.25, 0, h * 0.45), top],
                     [1.0, 0.82, 0.68], 0.20, loc=(x, y, 0),
                     rot=(0, 0, turn))
        crown = empty(name + "_Crown", coll, top, parent=trunk, size=0.4)
        n = 8
        for i in range(n):
            a = 2 * math.pi * i / n + rng.uniform(-0.2, 0.2)
            fp = empty(f"{name}_FrondPivot_{i}", coll, (0, 0, 0),
                       (0, rng.uniform(-0.35, 0.05), a), parent=crown, size=0.1)
            part(f"{name}_Frond_{i}", coll, leaf_mesh(),
                 leaf_mats[i % len(leaf_mats)], scale=rng.uniform(1.0, 1.35),
                 parent=fp)
        for i in range(3):
            a = 2 * math.pi * i / 3
            ball(f"{name}_Coconut_{i}", coll, coconut,
                 (0.16 * math.cos(a), 0.16 * math.sin(a), -0.15), (0.13,) * 3,
                 parent=crown, res="lo")
        ph = rng.uniform(0, 6.28)
        add_driver(crown, "rotation_euler", 0,
                   f"0.035*sin(frame*0.06+{ph:.2f})")
        add_driver(crown, "rotation_euler", 1,
                   f"0.03*sin(frame*0.05+{ph + 1:.2f})")

    for i, (x, y, h, lean) in enumerate([(-4.4, 5.0, 3.5, 0.7), (4.8, 6.0, 3.8, -0.8),
                                         (-8.0, 10.0, 4.6, 0.6), (8.6, 11.0, 4.8, -0.5),
                                         (-2.4, 15.0, 5.2, 0.3), (2.9, 17.0, 5.4, -0.4),
                                         (-12.5, 15.0, 5.4, 0.8), (13.0, 16.0, 5.2, -0.7)]):
        palm(f"Palm_{i}", x, y, h, lean, rng.uniform(-0.3, 0.3))

    # leafy bushes (clusters of soft balls)
    def bush(name, x, y, size):
        bp = empty(name, coll, (x, y, 0), size=0.5)
        for j in range(rng.randint(5, 8)):
            r = size * rng.uniform(0.45, 0.8)
            ball(f"{name}_{j}", coll, rng.choice(bush_mats),
                 (rng.uniform(-size, size), rng.uniform(-0.4, 0.4) * size,
                  r * 0.55 + rng.uniform(0, 0.3) * size),
                 (r, r * 0.9, r * 0.8), parent=bp, res="mid")

    spots = [(-3.6, 1.5, 1.0), (3.8, 1.8, 1.1), (-6.0, 5.5, 1.5), (6.4, 6.0, 1.5),
             (-1.5, 7.5, 1.3), (1.8, 8.0, 1.4), (-9.5, 11, 2.0), (9.8, 12, 2.0),
             (0.2, 12.0, 1.8), (-4.5, 9.5, 1.4), (5.0, 10.5, 1.6)]
    for i, (x, y, s) in enumerate(spots):
        bush(f"Bush_{i}", x, y, s)

    # big tropical leaf fans framing the foreground corners
    def leaf_fan(name, x, y, facing, count=6, size=0.6):
        fp = empty(name, coll, (x, y, 0), (0, 0, facing), size=0.3)
        for j in range(count):
            spread = (j - (count - 1) / 2) * 0.32
            lp = empty(f"{name}_P{j}", coll, (0, 0, 0.02),
                       (0, R(-rng.uniform(45, 70)), spread), parent=fp, size=0.1)
            part(f"{name}_Leaf{j}", coll, leaf_mesh(), rng.choice(leaf_mats),
                 scale=size * rng.uniform(0.8, 1.15), parent=lp)
        ph = rng.uniform(0, 6.28)
        add_driver(fp, "rotation_euler", 0, f"0.04*sin(frame*0.08+{ph:.2f})")

    leaf_fan("LeafFan_L", -2.8, -3.4, R(20))
    leaf_fan("LeafFan_R", 2.8, -3.4, R(160))
    leaf_fan("LeafFan_BL", -3.2, 0.2, R(-10), 5, 1.0)
    leaf_fan("LeafFan_BR", 3.4, 0.4, R(190), 5, 1.0)

    # colourful flowers
    def flower(name, x, y, s):
        root = empty(name, coll, (x, y, 0), size=0.1)
        root.scale = (s, s, s)
        h = rng.uniform(0.35, 0.6)
        part(name + "_Stem", coll, cylinder_mesh(), stem_m, (0, 0, h / 2),
             (0.018, 0.018, h), parent=root)
        head = empty(name + "_Head", coll, (0, 0, h), (R(55), 0, 0),
                     parent=root, size=0.1)
        pm = rng.choice(petal_mats)
        for k in range(6):
            a = 2 * math.pi * k / 6
            ball(f"{name}_Petal{k}", coll, pm,
                 (0.085 * math.cos(a), 0.085 * math.sin(a), 0),
                 (0.08, 0.045, 0.02), (0, 0, a), parent=head, res="lo")
        ball(name + "_Center", coll, flower_mid, (0, 0, 0.012),
             (0.05, 0.05, 0.03), parent=head, res="lo")
        add_driver(root, "rotation_euler", 1,
                   f"0.08*sin(frame*0.1+{rng.uniform(0, 6.28):.2f})")

    n = 0
    for _ in range(140):
        if n >= 34:
            break
        x, y = rng.uniform(-5.5, 5.5), rng.uniform(-3.8, 6.0)
        if abs(x) < 1.9 and y < 2.6:            # keep the dance floor clear
            continue
        flower(f"Flower_{n}", x, y, rng.uniform(1.0, 1.8))
        n += 1

    # a few rocks
    for i, (x, y, s) in enumerate([(-2.3, 2.6, 0.35), (2.6, 3.0, 0.28),
                                   (-1.9, -2.2, 0.18)]):
        ball(f"Rock_{i}", coll, rock, (x, y, s * 0.25), (s * 1.3, s, s * 0.8),
             (0, 0, rng.uniform(0, 3)), res="lo")

    # butterflies (wings flap via drivers; gentle looping flight paths)
    for i, (x0, y0, z0, ph) in enumerate([(-2.4, -0.4, 2.0, 0.0),
                                          (2.5, 0.0, 2.3, 2.0),
                                          (-1.9, 1.5, 2.7, 4.0)]):
        bp = empty(f"Butterfly_{i}", coll, (x0, y0, z0), (R(20), 0, R(30)),
                   size=0.1)
        bp.scale = (1.3, 1.3, 1.3)
        add_driver(bp, "location", 0, f"{x0}+0.45*sin(frame*0.045+{ph})")
        add_driver(bp, "location", 1, f"{y0}+0.35*cos(frame*0.045+{ph})")
        add_driver(bp, "location", 2, f"{z0}+0.18*sin(frame*0.11+{ph})")
        ball(f"Butterfly_{i}_Body", coll, bug_body, (0, 0, 0),
             (0.018, 0.075, 0.018), parent=bp, res="lo")
        wm = wing_mats[i % len(wing_mats)]
        for side in (-1, 1):
            wp = empty(f"Butterfly_{i}_Wing{side}", coll, parent=bp, size=0.05)
            ball(f"Butterfly_{i}_FWing{side}", coll, wm, (0.1 * side, -0.03, 0),
                 (0.1, 0.075, 0.008), parent=wp, res="lo")
            ball(f"Butterfly_{i}_HWing{side}", coll, wm, (0.07 * side, 0.06, 0),
                 (0.065, 0.05, 0.008), parent=wp, res="lo")
            add_driver(wp, "rotation_euler", 1,
                       f"{-side}*(0.25+0.75*sin(frame*0.9+{ph}))")


# --------------------------------------------------------------------------
# Sky, lights, camera
# --------------------------------------------------------------------------
def build_world(scene):
    w = bpy.data.worlds.new(PREFIX + "Sky")
    if w.node_tree is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w.use_nodes = True
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.85, 0.93, 0.80, 1)   # soft horizon
    els[1].position, els[1].color = 0.30, (0.05, 0.28, 0.95, 1)  # deep sky
    mid = els.new(0.06)
    mid.color = (0.25, 0.62, 1.0, 1)
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    scene.world = w


def build_camera_lights(scene, coll, elephant):
    target = empty("Cam_Target", coll, (0, -0.2, 1.15), size=0.2)

    def track(ob, tgt):
        con = ob.constraints.new("TRACK_TO")
        con.target = tgt
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"

    cam_data = bpy.data.cameras.new(PREFIX + "Camera")
    cam_data.lens = 45
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = elephant["head"]
    cam_data.dof.aperture_fstop = 5.6
    cam = bpy.data.objects.new(PREFIX + "Camera", cam_data)
    coll.objects.link(cam)
    track(cam, target)
    # slow, gentle push-in
    key(cam, "location", 0, [(1, 0.0)])
    key(cam, "location", 1, [(1, -9.2), (150, -8.4)])
    key(cam, "location", 2, [(1, 1.75), (150, 1.70)])
    scene.camera = cam

    def light(name, kind, loc, energy, color, size=None, rot=None, tgt=None):
        ld = bpy.data.lights.new(PREFIX + name, kind)
        ld.energy = energy
        ld.color = color
        if size is not None:
            if kind == "SUN":
                ld.angle = size
            else:
                ld.size = size
        ob = bpy.data.objects.new(PREFIX + name, ld)
        coll.objects.link(ob)
        ob.location = loc
        if rot:
            ob.rotation_euler = rot
        if tgt:
            track(ob, tgt)
        return ob

    light("Sun_Key", "SUN", (0, 0, 10), 3.2, (1.0, 0.95, 0.85),
          size=R(8), rot=(R(48), 0, R(-32)))
    light("Fill_Area", "AREA", (4.5, -5.0, 3.0), 450, (0.85, 0.92, 1.0),
          size=5.0, tgt=target)
    light("Rim_Area", "AREA", (-2.5, 4.0, 4.0), 350, (1.0, 0.88, 0.80),
          size=3.0, tgt=target)


# --------------------------------------------------------------------------
# Render settings tuned for Apple M1 / 8 GB
# --------------------------------------------------------------------------
def configure_render(scene, mode):
    r = scene.render
    r.engine = "BLENDER_EEVEE"
    r.fps = FPS
    scene.frame_start, scene.frame_end = FRAME_START, FRAME_END
    scene.frame_set(FRAME_START)
    r.resolution_x, r.resolution_y = 1920, 1080
    r.resolution_percentage = 50 if mode == "preview" else 100
    r.film_transparent = False
    r.use_motion_blur = False

    ee = scene.eevee
    ee.taa_samples = 16                                   # viewport
    ee.taa_render_samples = 16 if mode == "preview" else 48
    for attr, val in (("use_raytracing", False), ("use_shadows", True),
                      ("shadow_pool_size", "256"),
                      ("shadow_resolution_scale", 0.5 if mode == "preview" else 1.0),
                      ("use_shadow_jitter_viewport", False),
                      ("use_fast_gi", True)):
        if hasattr(ee, attr):
            try:
                setattr(ee, attr, val)
            except (TypeError, ValueError):
                pass

    vs = scene.view_settings
    try:
        vs.view_transform = "AgX"
        vs.exposure = -0.15
        for look in ("AgX - Punchy", "AgX - Medium High Contrast"):
            try:
                vs.look = look
                break
            except TypeError:
                continue
    except TypeError:
        pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    im = r.image_settings
    if mode in ("preview", "final"):
        if hasattr(im, "media_type"):
            im.media_type = "VIDEO"
        im.file_format = "FFMPEG"
        r.ffmpeg.format = "MPEG4"
        r.ffmpeg.codec = "H264"
        r.ffmpeg.constant_rate_factor = "HIGH"
        r.ffmpeg.ffmpeg_preset = "GOOD"
        r.ffmpeg.audio_codec = "NONE"
        name = "jungle_elephant_preview" if mode == "preview" else "jungle_elephant_dance"
        r.filepath = str(OUT_DIR / name) + "_"
    else:
        if hasattr(im, "media_type"):
            im.media_type = "IMAGE"
        im.file_format = "PNG"
        r.filepath = str(OUT_DIR / "still")


def setup_viewport(scene):
    """When run with the Blender window open: look through the camera with
    Material Preview shading so the scene looks right immediately."""
    wm = bpy.context.window_manager
    if not wm or not wm.windows:
        return
    for win in wm.windows:
        win.scene = scene
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.overlay.show_relationship_lines = False
                        space.region_3d.view_perspective = "CAMERA"


# --------------------------------------------------------------------------
def main():
    opts = parse_args()
    t0 = time.time()
    rng = random.Random(7)          # fixed seed -> identical jungle each run
    _MESH_CACHE.clear()

    scene, c_ele, c_jungle, c_rig = fresh_scene()
    build_world(scene)
    ele = build_elephant(c_ele)
    animate_elephant(ele)
    build_jungle(c_jungle, rng)
    build_camera_lights(scene, c_rig, ele)
    configure_render(scene, opts["render"] or "final")
    setup_viewport(scene)

    n_obj = len(scene.objects)
    print(f"[JungleElephant] built {n_obj} objects in {time.time() - t0:.1f}s "
          f"(frames {FRAME_START}-{FRAME_END} @ {FPS} fps)")

    if opts["save"]:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / "jungle_elephant.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
        print(f"[JungleElephant] saved {path}")

    mode = opts["render"]
    if mode:
        t1 = time.time()
        with bpy.context.temp_override(scene=scene):
            if mode == "still":
                scene.frame_set(opts["frame"])
                scene.render.filepath = str(OUT_DIR / f"still_frame_{opts['frame']:03d}.png")
                bpy.ops.render.render(write_still=True, scene=scene.name)
            else:
                bpy.ops.render.render(animation=True, scene=scene.name)
        print(f"[JungleElephant] {mode} render finished in {time.time() - t1:.1f}s "
              f"-> {OUT_DIR}")


if __name__ == "__main__":
    main()
