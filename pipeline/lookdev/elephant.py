"""
Premium baby elephant - original design, built procedurally (Blender 5.x).

One continuous "clay" body (metaballs -> smoothed mesh): head, chubby cheeks,
body, belly, stubby legs and an S-curved trunk blend organically.
Details are ray-cast onto the real surface so they always sit flush:
oversized glossy eyes with procedural irises + catchlights, lash lines,
brows, an open smile with tongue, toenails, hair tuft, tail.

Style presets change materials/colours only - the character design (shape,
proportions, face) stays identical across scenes.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from lib import (PREFIX, _tree, apply_modifiers, bsdf_of, catmull, link, mat, metaball_mesh,
                 node, ramp, setin, srgb, tube)

K = 1.49          # metaball radius needed for a given visible radius (threshold .6)

# ---- canonical design (local space: facing -Y, Z up, feet on z=0) -------------
HEAD = Vector((0.0, -0.22, 1.00))
# trunk: out of the muzzle, a little down, then sweeps to the side and curls up
TRUNK_PATH = [(0, -0.63, 0.90), (0.02, -0.79, 0.82), (0.08, -0.89, 0.76), (0.17, -0.93, 0.75),
              (0.27, -0.94, 0.80), (0.37, -0.93, 0.88), (0.44, -0.89, 0.99), (0.47, -0.84, 1.11),
              (0.45, -0.79, 1.19), (0.40, -0.77, 1.21)]
TRUNK_R = (0.115, 0.062)       # visible radius base -> tip
LEGS = {"FL": (-0.21, -0.12), "FR": (0.21, -0.12), "BL": (-0.24, 0.52), "BR": (0.24, 0.52)}

STYLES = {
    "A": dict(skin="#5FB8F5", belly="#A9DEFF", blush="#FF7DAA", ear_in="#FF9DC2",
              brow="#1F4E8C", mouth="#7A1435", tongue="#FF6F91", tuft="#2E7FD0",
              iris=("#2A1406", "#7A3E12", "#C98A3A"), nail="#FFF3DE", mode="velvet"),
    "B": dict(skin="#6FA3D8", belly="#B4D3F0", blush="#F08FAE", ear_in="#F3A0B9",
              brow="#24476E", mouth="#5E1028", tongue="#E86585", tuft="#3B6FA8",
              iris=("#10202A", "#1D5E6B", "#5FC6C4"), nail="#F4EBDD", mode="cinematic"),
    "F": dict(skin="#6DB9EE", belly="#B8E0FA", blush="#FF8FB2", ear_in="#FFA9C6",
              brow="#2A5A94", mouth="#7A1A3A", tongue="#FF7898", tuft="#3D86CC",
              iris=("#24140A", "#6B3A16", "#C08A4C"), nail="#FFF5E6", mode="soft",
              shine=2.2, eye_rough=0.14, eye_coat=0.5, eye_coat_rough=0.12, shine_scale=0.75),
    "C": dict(skin="#3EA6F2", belly="#9ED8FF", blush="#FF6FA0", ear_in="#FF8DB8",
              brow="#123E7A", mouth="#8A1238", tongue="#FF5C86", tuft="#1E73C8",
              iris=("#05070C", "#151C2B", "#2B3A55"), nail="#FFFFFF", mode="toy"),
}


def _skin_material(name, st, cheeks):
    mode = st["mode"]
    if mode == "toy":
        m = mat(name, st["skin"], rough=0.28, coat=1.0, coat_rough=0.12, spec=0.6)
    elif mode == "soft":            # soft matte skin, subtle subsurface, no gloss
        m = mat(name, st["skin"], rough=0.6, sss=0.16, sss_radius=(1.0, 0.55, 0.4), sheen=0.3,
                spec=0.32)
    elif mode == "cinematic":
        m = mat(name, st["skin"], rough=0.5, sss=0.12, sss_radius=(1.0, 0.45, 0.3), sheen=0.25,
                spec=0.45)
    else:
        m = mat(name, st["skin"], rough=0.55, sss=0.07, sheen=0.55, spec=0.4)
    nt = _tree(m)
    b = bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")

    def ellip_mask(center, radii, soft=0.45, strength=1.0):
        sub = node(nt, "ShaderNodeVectorMath", operation="SUBTRACT")
        nt.links.new(tc.outputs["Object"], sub.inputs[0])
        sub.inputs[1].default_value = center
        div = node(nt, "ShaderNodeVectorMath", operation="DIVIDE")
        nt.links.new(sub.outputs[0], div.inputs[0])
        div.inputs[1].default_value = radii
        ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
        nt.links.new(div.outputs[0], ln.inputs[0])
        mr = node(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 1.0 - soft
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = strength
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
        return mr.outputs[0]

    def mix(fac, a, col):
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(fac, mx.inputs["Factor"])
        if isinstance(a, tuple):
            mx.inputs[6].default_value = a
        else:
            nt.links.new(a, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb(col), 1)
        return mx.outputs[2]

    base = (*srgb(st["skin"]), 1)
    c = mix(ellip_mask((0, -0.30, 0.46), (0.30, 0.22, 0.30), 0.6), base, st["belly"])
    for p in cheeks:
        c = mix(ellip_mask(tuple(p), (0.10, 0.10, 0.08), 0.75, 0.75), c, st["blush"])
    # gentle form gradient: slightly deeper colour toward the feet
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.0, 0.7
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.78, 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    mul = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(c, mul.inputs[6])
    comb = node(nt, "ShaderNodeCombineXYZ")
    for ax in "XYZ":
        nt.links.new(mr.outputs[0], comb.inputs[ax])
    nt.links.new(comb.outputs[0], mul.inputs[7])
    nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    if mode == "cinematic":
        # fine skin texture: soft wrinkles + pores
        n1 = node(nt, "ShaderNodeTexNoise", Scale=55.0, Detail=6.0)
        n1.inputs["Roughness"].default_value = 0.6
        bn = node(nt, "ShaderNodeBump", Strength=0.035, Distance=0.01)
        nt.links.new(n1.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    elif mode in ("velvet", "soft"):
        n1 = node(nt, "ShaderNodeTexNoise", Scale=120.0, Detail=2.0)
        bn = node(nt, "ShaderNodeBump", Strength=0.025, Distance=0.01)
        nt.links.new(n1.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def _eye_material(name, st):
    toy = st["mode"] == "toy"
    m = mat(name, "#FFFFFF", rough=st.get("eye_rough", 0.04 if toy else 0.06), coat=st.get("eye_coat", 1.0),
            coat_rough=st.get("eye_coat_rough", 0.02), spec=0.6 if "eye_rough" in st else 0.8)
    nt = _tree(m)
    b = bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    nrm = node(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    nt.links.new(tc.outputs["Object"], nrm.inputs[0])
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(nrm.outputs[0], sep.inputs[0])
    c = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    c.inputs[1].default_value = -1.0
    nt.links.new(sep.outputs["Y"], c.inputs[0])          # cos(angle from gaze)
    iris_edge, pupil_edge = (0.60, 0.86) if toy else (0.70, 0.905)
    # iris colour: dark limbal ring -> mid -> light near pupil, lighter at bottom
    span = node(nt, "ShaderNodeMapRange")
    span.inputs["From Min"].default_value, span.inputs["From Max"].default_value = iris_edge, pupil_edge
    nt.links.new(c.outputs[0], span.inputs["Value"])
    nz = node(nt, "ShaderNodeTexNoise", Scale=26.0, Detail=3.0)
    nt.links.new(nrm.outputs[0], nz.inputs["Vector"])
    jit = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    jit.inputs[1].default_value = 0.25
    nt.links.new(nz.outputs["Fac"], jit.inputs[0])
    nt.links.new(span.outputs[0], jit.inputs[2])
    dark, mid, light = st["iris"]
    r = ramp(nt, [(0.0, dark), (0.18, mid), (0.75, light), (1.0, mid)])
    nt.links.new(jit.outputs[0], r.inputs["Fac"])
    sclera = (*srgb("#F7FAFF"), 1)
    pupil = (0.004, 0.004, 0.008, 1)

    def step(edge, width=0.012):
        mr = node(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = edge - width
        mr.inputs["From Max"].default_value = edge + width
        nt.links.new(c.outputs[0], mr.inputs["Value"])
        return mr.outputs[0]

    m1 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(step(iris_edge), m1.inputs["Factor"])
    m1.inputs[6].default_value = sclera
    nt.links.new(r.outputs["Color"], m1.inputs[7])
    m2 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(step(pupil_edge, 0.008), m2.inputs["Factor"])
    nt.links.new(m1.outputs[2], m2.inputs[6])
    m2.inputs[7].default_value = pupil
    nt.links.new(m2.outputs[2], b.inputs["Base Color"])
    return m


def _align(direction, up=Vector((0, 0, 1)), axis="-Y"):
    return Vector(direction).to_track_quat(axis, "Y" if "Z" in axis else "Z").to_matrix().to_4x4()


def _ear_mesh(name, side, mats):
    """Big floppy ear with a wavy organic outline, cupped forward."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0)
    C = (0.36, -0.08)                   # (x, z) centre of the ear fan
    for v in bm.verts:
        sx, sy, sz = v.co
        phi = math.atan2(sz, sx)
        rho = min(1.0, math.hypot(sx, sz))
        wob = 1 + 0.05 * math.sin(3 * phi + 0.6) + 0.025 * math.sin(5 * phi + 1.3)
        rx = 0.37 * wob
        rz = (0.46 if sz < 0 else 0.40) * wob       # lower lobe hangs lower
        X = C[0] + rx * sx
        Z = C[1] + rz * sz
        Y = sy * (0.035 + 0.02 * (1 - rho)) - 0.13 * rho ** 2.2 * (0.6 + 0.4 * max(sx, 0))
        v.co = (X * side, Y, Z)
    if side < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    me = bpy.data.meshes.new(PREFIX + name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    for m in mats:
        me.materials.append(m)
    return me


def _ear_material(name, st, skin):
    m = skin.copy()
    m.name = PREFIX + name
    nt = _tree(m)
    b = bsdf_of(m)
    base_link = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].links else None
    tc = node(nt, "ShaderNodeTexCoord")
    # inner pink: front-facing side (object normal -Y) inside the rim
    sepn = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Normal"], sepn.inputs[0])
    front = node(nt, "ShaderNodeMapRange")
    front.inputs["From Min"].default_value, front.inputs["From Max"].default_value = -0.1, -0.5
    nt.links.new(sepn.outputs["Y"], front.inputs["Value"])
    seppo = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], seppo.inputs[0])
    ax = node(nt, "ShaderNodeMath", operation="ABSOLUTE")
    nt.links.new(seppo.outputs["X"], ax.inputs[0])
    dx = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    dx.inputs[1].default_value = 0.38
    nt.links.new(ax.outputs[0], dx.inputs[0])
    dz = node(nt, "ShaderNodeMath", operation="ADD")
    dz.inputs[1].default_value = 0.10
    nt.links.new(seppo.outputs["Z"], dz.inputs[0])
    comb = node(nt, "ShaderNodeCombineXYZ")
    nt.links.new(dx.outputs[0], comb.inputs["X"])
    nt.links.new(dz.outputs[0], comb.inputs["Y"])
    sc = node(nt, "ShaderNodeVectorMath", operation="DIVIDE")
    nt.links.new(comb.outputs[0], sc.inputs[0])
    sc.inputs[1].default_value = (0.28, 0.34, 1.0)
    ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(sc.outputs[0], ln.inputs[0])
    rim = node(nt, "ShaderNodeMapRange")
    rim.inputs["From Min"].default_value, rim.inputs["From Max"].default_value = 0.85, 1.0
    rim.inputs["To Min"].default_value, rim.inputs["To Max"].default_value = 1.0, 0.0
    nt.links.new(ln.outputs["Value"], rim.inputs["Value"])
    f = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(front.outputs[0], f.inputs[0])
    nt.links.new(rim.outputs[0], f.inputs[1])
    mx = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(f.outputs[0], mx.inputs["Factor"])
    if base_link:
        nt.links.new(base_link, mx.inputs[6])
    else:
        mx.inputs[6].default_value = b.inputs["Base Color"].default_value
    mx.inputs[7].default_value = (*srgb(st["ear_in"]), 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    return m


def build_elephant(coll, style="A", loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    st = STYLES[style]
    root = bpy.data.objects.new(PREFIX + "Elephant", None)
    link(root, coll)

    # ---------------- clay body ----------------
    E = []
    def ball(co, r, **kw):
        E.append(dict(co=co, radius=r * K, **kw))
    def ell(co, r, size, **kw):
        E.append(dict(type="ELLIPSOID", co=co, radius=r * K, size=size, **kw))

    ell((0, 0.24, 0.52), 0.42, (1.02, 1.22, 1.0))      # body (round, quadruped)
    ball((0, -0.06, 0.46), 0.32)                       # belly / chest
    ball((0, 0.02, 0.74), 0.28)                        # shoulders
    ell(tuple(HEAD), 0.56, (1.08, 0.96, 1.0))          # big round head
    ball((0, HEAD.y - 0.24, HEAD.z + 0.19), 0.29)      # forehead dome
    for s in (-1, 1):
        ball((0.27 * s, -0.53, 0.85), 0.22)            # chubby cheeks
    ball((0, -0.60, 0.88), 0.15)                       # muzzle/trunk root
    for name, (x, y) in LEGS.items():
        back = name[0] == "B"
        ell((x, y, 0.22), 0.17 if not back else 0.185, (1.0, 1.0, 1.45))
        ball((x * 1.02, y - 0.03, 0.10), 0.165 if not back else 0.175)   # round feet
    pts = catmull(TRUNK_PATH, 60)
    seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = seglen[-1]
    s = 0.0
    while s <= total:
        i = min(np.searchsorted(seglen, s), len(pts) - 1)
        t = s / total
        r = TRUNK_R[0] + (TRUNK_R[1] - TRUNK_R[0]) * t ** 0.85
        ball(tuple(pts[i]), r, stiffness=2.4)
        s += r * 0.35
    skin_tmp = mat("tmp", st["skin"])
    body = metaball_mesh("Elephant_Body", E, coll, resolution=0.018, smooth_iter=8,
                         mats=[skin_tmp], floor=0.0)
    body.parent = root
    apply_modifiers(body)

    bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())

    def hit(origin, direction):
        o = Vector(origin)
        d = Vector(direction).normalized()
        p, n, _, _ = bvh.ray_cast(o + d * 2.0, -d)     # from outside, inward
        return p, n

    # cheeks (for blush) + final skin
    cheeks = []
    for sgn in (-1, 1):
        p, n = hit(HEAD, (0.62 * sgn, -0.72, -0.28))
        cheeks.append(tuple(p))
    skin = _skin_material("Elephant_Skin_" + style, st, cheeks)
    body.data.materials[0] = skin
    bpy.data.materials.remove(skin_tmp)

    # ---------------- mouth: open happy smile with tongue -----------------
    mouth_m = mat("Elephant_Mouth_" + style, st["mouth"], rough=0.55)
    tongue_m = mat("Elephant_Tongue_" + style, st["tongue"], rough=0.35, sss=0.2,
                   coat=0.3 if st["mode"] != "toy" else 0.8)
    mp, mn = hit(HEAD + Vector((0, 0, -0.12)), (0, -0.70, -0.62))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        z = min(z, 0.15 - 0.45 * x * x)          # upper lip line curves up at the corners (joyful)
        v.co = (x, y, z)
    cme = bpy.data.meshes.new(PREFIX + "MouthCutter")
    bm.to_mesh(cme)
    bm.free()
    cme.materials.append(mouth_m)
    cutter = link(bpy.data.objects.new(PREFIX + "MouthCutter", cme), coll)
    cutter.matrix_world = Matrix.Translation(mp - mn * 0.035) @ _align(-mn) @ \
        Matrix.Diagonal((0.19, 0.11, 0.14, 1))
    cutter.hide_render = True
    body.data.materials.append(mouth_m)
    bo = body.modifiers.new("mouth", "BOOLEAN")
    bo.operation = "DIFFERENCE"
    bo.object = cutter
    bo.solver = "EXACT"
    if hasattr(bo, "material_mode"):
        bo.material_mode = "TRANSFER"
    apply_modifiers(body)
    bpy.data.objects.remove(cutter)
    tongue = link(bpy.data.objects.new(PREFIX + "Tongue", _sphere_mesh("Tongue", tongue_m)), coll)
    tongue.matrix_world = Matrix.Translation(mp - mn * 0.06 + Vector((0, 0, -0.045))) @ \
        _align(-mn) @ Matrix.Diagonal((0.10, 0.07, 0.05, 1))
    tongue.parent = root
    tongue.matrix_parent_inverse = root.matrix_world.inverted()

    # ---------------- eyes -----------------
    eye_m = _eye_material("Elephant_Eye_" + style, st)
    shine_m = mat("Elephant_EyeShine_" + style, "#FFFFFF", emit=st.get("shine", 6.0), rough=0.2)
    lash_m = mat("Elephant_Lash_" + style, "#0E1630", rough=0.45)
    brow_m = mat("Elephant_Brow_" + style, st["brow"], rough=0.6)
    RE = 0.155
    gz = Vector(gaze).normalized()
    eye_objs = []
    for sgn in (-1, 1):
        p, n = hit(HEAD, (0.39 * sgn, -0.84, 0.30))
        c = p - n * RE * 0.42
        fwd = (n * 0.35 + gz * 0.65).normalized()
        R = _align(fwd)
        eye = link(bpy.data.objects.new(PREFIX + f"Eye_{sgn:+d}", _sphere_mesh("Eye", eye_m, 64, 32)), coll)
        eye.matrix_world = Matrix.Translation(c) @ R @ Matrix.Diagonal((RE, RE, RE * 1.12, 1))
        eye_objs.append(eye)
        # catchlights (same light direction for both eyes)
        ss = st.get("shine_scale", 1.0)
        for d, rad in (((-0.26, -0.90, 0.30), 0.036 * ss), ((0.20, -0.95, -0.20), 0.016 * ss)):
            dv = (R.to_3x3() @ Vector(d)).normalized()
            pos = c + Vector((dv.x * RE, dv.y * RE, dv.z * RE * 1.12)) * 1.004
            sh = link(bpy.data.objects.new(PREFIX + "EyeShine", _sphere_mesh("Shine", shine_m, 16, 8)), coll)
            sh.matrix_world = Matrix.Translation(pos) @ _align(-dv, axis="Z") @ \
                Matrix.Diagonal((rad, rad * 1.15, rad * 0.25, 1))
        # lash line hugging the top of the eye + outer flick
        Rm = R.to_3x3()
        pts = []
        for a in np.linspace(-1, 1, 11):
            psi = a * math.radians(78)
            th = math.radians(64 - 6 * (1 - a * a))
            d = Vector((math.sin(th) * math.sin(psi), -math.cos(th), math.sin(th) * math.cos(psi)))
            d = Rm @ d
            pts.append(c + Vector((d.x, d.y, d.z * 1.12)) * RE * 1.04)
        outward = 1 if sgn > 0 else 0
        radii = [0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 10)) for i in range(11)]
        lash = tube(f"Lash_{sgn:+d}", coll, pts, radii, 0.013, lash_m)
        lash.parent = None
        end = pts[-1] if outward else pts[0]
        prev = pts[-2] if outward else pts[1]
        dirv = (end - prev).normalized()
        for k, (up, ln) in enumerate(((0.9, 0.055), (0.5, 0.045))):
            q0 = end - dirv * 0.012 * k
            q1 = q0 + dirv * ln * 0.6 + Vector((0, 0, up * ln))
            q2 = q1 + dirv * ln * 0.5 + Vector((0, -0.01, up * ln * 0.2))
            tube(f"LashFlick_{sgn:+d}_{k}", coll, [q0, q1, q2], [1.0, 0.6, 0.15], 0.009, lash_m)
        # brow
        bpts = []
        for a in np.linspace(-1, 1, 5):
            bp, bn = hit(HEAD, (0.37 * sgn + 0.12 * a, -0.74, 0.62 + 0.05 * (1 - a * a)))
            bpts.append(bp + bn * 0.012)
        tube(f"Brow_{sgn:+d}", coll, bpts, [0.4, 0.9, 1.0, 0.9, 0.4], 0.017, brow_m)

    # ---------------- ears -----------------
    ear_m = _ear_material("Elephant_Ear_" + style, st, skin)
    for sgn in (-1, 1):
        p, n = hit(HEAD, (0.95 * sgn, 0.15, 0.22))
        ear = link(bpy.data.objects.new(PREFIX + f"Ear_{sgn:+d}", _ear_mesh(f"Ear_{sgn:+d}", sgn, [ear_m])), coll)
        from mathutils import Euler
        ear.matrix_world = Matrix.LocRotScale(
            p - n * 0.10 + Vector((0, 0.02, 0)),
            Euler((math.radians(-8), math.radians(14) * sgn, math.radians(30) * sgn)), None)

    # ---------------- toenails -----------------
    nail_m = mat("Elephant_Nail_" + style, st["nail"], rough=0.4 if st["mode"] == "soft" else 0.25,
                 coat=0.0 if st["mode"] == "soft" else 0.6)
    for name, (x, y) in LEGS.items():
        for a in (-32, 0, 32):
            ar = math.radians(a)
            p, n = hit((x, y - 0.03, 0.07), (math.sin(ar), -math.cos(ar), -0.15))
            nl = link(bpy.data.objects.new(PREFIX + "Nail", _sphere_mesh("Nail", nail_m, 20, 10)), coll)
            nl.matrix_world = Matrix.Translation(p - n * 0.012) @ _align(-n) @ \
                Matrix.Diagonal((0.05, 0.028, 0.042, 1))

    # ---------------- hair tuft & tail -----------------
    tuft_m = mat("Elephant_Tuft_" + style, st["tuft"], rough=0.6, sheen=0.4,
                 coat=0.6 if st["mode"] == "toy" else 0.0)
    p, n = hit(HEAD, (0.0, -0.18, 1.0))
    for k, (dx, h, curl) in enumerate(((-0.045, 0.09, 0.05), (0.0, 0.12, 0.07), (0.045, 0.085, 0.05),
                                        (0.02, 0.105, -0.02))):
        q0 = p - n * 0.02 + Vector((dx, 0, 0))
        q1 = q0 + Vector((dx * 0.6, -0.02, h * 0.6))
        q2 = q0 + Vector((dx * 1.2, -0.06 - curl, h))
        q3 = q0 + Vector((dx * 1.3, -0.10 - curl, h * 0.82))
        tube(f"Tuft_{k}", coll, [q0, q1, q2, q3], [1.0, 0.85, 0.5, 0.12], 0.022, tuft_m)
    p, n = hit((0, 0.1, 0.62), (0, 1, 0.25))
    t0 = p - n * 0.02
    tail_pts = [t0, t0 + Vector((0.02, 0.10, -0.03)), t0 + Vector((0.05, 0.16, -0.12)),
                t0 + Vector((0.04, 0.17, -0.22))]
    tube("Tail", coll, tail_pts, [1.0, 0.85, 0.7, 0.6], 0.028, skin)
    for k in range(4):
        a = k * 1.6
        e = tail_pts[-1]
        tube(f"TailTuft_{k}", coll, [e, e + Vector((0.03 * math.cos(a), 0.03 * math.sin(a), -0.05)),
                                     e + Vector((0.05 * math.cos(a), 0.05 * math.sin(a), -0.08))],
             [1.0, 0.7, 0.15], 0.018, tuft_m)

    # parent everything to the root, then place
    for ob in list(coll.objects):
        if ob is not root and ob.parent is None and ob.name.startswith(PREFIX) and \
                ob.type in ("MESH", "CURVE"):
            mw = ob.matrix_world.copy()
            ob.parent = root
            ob.matrix_world = mw
    root.location = loc
    root.rotation_euler = (0, 0, rot_z)
    root.scale = (scale,) * 3
    return {"root": root, "body": body, "eyes": eye_objs,
            "head_world": lambda: root.matrix_world @ HEAD}


def _sphere_mesh(name, m, u=32, v=16):
    key = f"{PREFIX}{name}_{m.name}_{u}"
    me = bpy.data.meshes.get(key)
    if me:
        return me
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    me = bpy.data.meshes.new(key)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(m)
    return me
