"""
Character redesign v2 - genuinely distinct anatomy per species (animals.py is kept as v1).

Each animal has its own body plan, head shape, eye design, mouth, nose, ears, limbs and
fur shader, so it reads from its silhouette alone:
  monkey  tall + slim, long arms, long feet, spiral tail, big side ears, lopsided grin
  lion    stocky, broad head, layered tuft mane, broad toed paws, almond eyes, feline muzzle
  rabbit  pear body, big haunches, long hind feet, long ears (one flopped), glossy eyes, teeth
  bear    huge round belly, thick limbs, padded paws, small bead eyes, wide goofy grin
Lightweight procedural fur (noise/voronoi bump, colour variation, soft rim) - no hair systems.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

import elephant as E
from lib import (MeshBuilder, PREFIX, _tree, apply_modifiers, attr_color_mat, bsdf_of, catmull, link, mat,
                 metaball_mesh, node, path_tube_template, srgb, tube)

K = E.K


# ==========================================================================
# shared helpers (style-consistent, but every species chooses its own parts)
# ==========================================================================
def fur(name, base, masks=(), bump=0.05, scale=260.0, clump=0.0, rim="#FFFFFF", rim_amt=0.3, sheen=0.8,
        sss=0.12, rough=0.7):
    """Lightweight fur: colour masks + colour variation + soft fuzzy rim + fine/clumped bump."""
    m = mat(name, base, rough=rough, sss=sss, sss_radius=(1.0, 0.6, 0.45), sheen=sheen, spec=0.28)
    nt, b = _tree(m), bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    cur = None
    for center, radii, soft, col, amt in masks:
        sub = node(nt, "ShaderNodeVectorMath", operation="SUBTRACT")
        nt.links.new(tc.outputs["Object"], sub.inputs[0])
        sub.inputs[1].default_value = center
        div = node(nt, "ShaderNodeVectorMath", operation="DIVIDE")
        nt.links.new(sub.outputs[0], div.inputs[0])
        div.inputs[1].default_value = radii
        ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
        nt.links.new(div.outputs[0], ln.inputs[0])
        mr = node(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 1 - soft, 1.0
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = amt, 0.0
        nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(mr.outputs[0], mx.inputs["Factor"])
        if cur is None:
            mx.inputs[6].default_value = (*srgb(base), 1)
        else:
            nt.links.new(cur, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb(col), 1)
        cur = mx.outputs[2]
    # colour variation
    nz = node(nt, "ShaderNodeTexNoise", Scale=9.0, Detail=3.0)
    var = node(nt, "ShaderNodeMapRange")
    var.inputs["To Min"].default_value, var.inputs["To Max"].default_value = 0.9, 1.08
    nt.links.new(nz.outputs["Fac"], var.inputs["Value"])
    mul = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mul.inputs["Factor"].default_value = 1.0
    if cur is None:
        mul.inputs[6].default_value = (*srgb(base), 1)
    else:
        nt.links.new(cur, mul.inputs[6])
    comb = node(nt, "ShaderNodeCombineXYZ")
    for ax in "XYZ":
        nt.links.new(var.outputs[0], comb.inputs[ax])
    nt.links.new(comb.outputs[0], mul.inputs[7])
    # soft fuzzy rim (light catches the fur tips at grazing angles)
    lw = node(nt, "ShaderNodeLayerWeight", Blend=0.4)
    rr = node(nt, "ShaderNodeMapRange")
    rr.inputs["From Min"].default_value, rr.inputs["From Max"].default_value = 0.55, 1.0
    rr.inputs["To Max"].default_value = rim_amt
    nt.links.new(lw.outputs["Facing"], rr.inputs["Value"])
    rmx = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="SCREEN")
    nt.links.new(rr.outputs[0], rmx.inputs["Factor"])
    nt.links.new(mul.outputs[2], rmx.inputs[6])
    rmx.inputs[7].default_value = (*srgb(rim), 1)
    nt.links.new(rmx.outputs[2], b.inputs["Base Color"])
    # bump: fine strands (+ clumps for fluffy fur)
    fine = node(nt, "ShaderNodeTexNoise", Scale=scale, Detail=4.0)
    fine.inputs["Roughness"].default_value = 0.7
    h = fine.outputs["Fac"]
    if clump:
        vor = node(nt, "ShaderNodeTexVoronoi", Scale=scale / 14)
        add = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        add.inputs[1].default_value = clump
        nt.links.new(vor.outputs["Distance"], add.inputs[0])
        nt.links.new(fine.outputs["Fac"], add.inputs[2])
        h = add.outputs[0]
    bn = node(nt, "ShaderNodeBump", Strength=bump, Distance=0.01)
    nt.links.new(h, bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def eye_mat(name, iris, edge, pupil=(0.55, 0.55), sclera="#F7FAFF", rough=0.12, coat=0.6):
    """Procedural eye with its own iris size and pupil SHAPE (round / vertical / huge)."""
    m = mat(name, sclera, rough=rough, coat=coat, coat_rough=0.1, spec=0.6)
    nt, b = _tree(m), bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    nrm = node(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    nt.links.new(tc.outputs["Object"], nrm.inputs[0])
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(nrm.outputs[0], sep.inputs[0])
    c = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    c.inputs[1].default_value = -1.0
    nt.links.new(sep.outputs["Y"], c.inputs[0])
    ri = math.sqrt(1 - edge * edge)

    def ellipse(rx, rz):
        sx = node(nt, "ShaderNodeMath", operation="DIVIDE")
        nt.links.new(sep.outputs["X"], sx.inputs[0])
        sx.inputs[1].default_value = rx
        sz = node(nt, "ShaderNodeMath", operation="DIVIDE")
        nt.links.new(sep.outputs["Z"], sz.inputs[0])
        sz.inputs[1].default_value = rz
        v = node(nt, "ShaderNodeCombineXYZ")
        nt.links.new(sx.outputs[0], v.inputs["X"])
        nt.links.new(sz.outputs[0], v.inputs["Y"])
        ln = node(nt, "ShaderNodeVectorMath", operation="LENGTH")
        nt.links.new(v.outputs[0], ln.inputs[0])
        mr = node(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 1.06, 0.94
        nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
        front = node(nt, "ShaderNodeMath", operation="GREATER_THAN")
        front.inputs[1].default_value = 0.0
        nt.links.new(c.outputs[0], front.inputs[0])
        f = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(mr.outputs[0], f.inputs[0])
        nt.links.new(front.outputs[0], f.inputs[1])
        return f.outputs[0], ln.outputs["Value"]

    iris_m, iris_r = ellipse(ri, ri)
    pup_m, _ = ellipse(ri * pupil[0], ri * pupil[1])
    nz = node(nt, "ShaderNodeTexNoise", Scale=30.0, Detail=3.0)
    nt.links.new(nrm.outputs[0], nz.inputs["Vector"])
    jit = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    jit.inputs[1].default_value = 0.15
    nt.links.new(nz.outputs["Fac"], jit.inputs[0])
    sc = node(nt, "ShaderNodeMath", operation="DIVIDE")
    sc.inputs[1].default_value = ri
    nt.links.new(iris_r, sc.inputs[0])
    nt.links.new(sc.outputs[0], jit.inputs[2])
    from lib import ramp
    r = ramp(nt, [(0.0, iris[2]), (0.55, iris[1]), (0.92, iris[0]), (1.0, iris[0])])
    nt.links.new(jit.outputs[0], r.inputs["Fac"])
    m1 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(iris_m, m1.inputs["Factor"])
    m1.inputs[6].default_value = (*srgb(sclera), 1)
    nt.links.new(r.outputs["Color"], m1.inputs[7])
    m2 = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(pup_m, m2.inputs["Factor"])
    nt.links.new(m1.outputs[2], m2.inputs[6])
    m2.inputs[7].default_value = (0.004, 0.004, 0.008, 1)
    nt.links.new(m2.outputs[2], b.inputs["Base Color"])
    return m


class Kit:
    def __init__(self, coll, kind):
        self.coll, self.kind, self.n = coll, kind, 0
        self.bvh = None

    def name(self, s):
        self.n += 1
        return f"{self.kind}_{s}_{self.n}"

    def clay(self, part, elements, mats, res=0.015, smooth=8, floor=None):
        ob = metaball_mesh(self.name(part), elements, self.coll, resolution=res, smooth_iter=smooth, mats=mats,
                           floor=floor)
        apply_modifiers(ob)
        return ob

    def ball(self, part, m, mw, u=32, v=16):
        ob = link(bpy.data.objects.new(PREFIX + self.name(part), E._sphere_mesh("Ball", m, u, v)), self.coll)
        ob.matrix_world = mw
        return ob

    def tube(self, part, pts, radii, r, m):
        return tube(self.name(part), self.coll, [Vector(p) for p in pts], radii, r, m)

    def set_body(self, body):
        self.body = body
        self.bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())

    def hit(self, origin, d):
        o, d = Vector(origin), Vector(d).normalized()
        p, n, _, _ = self.bvh.ray_cast(o + d * 2.5, -d)
        if p is None:                                    # ray missed: nearest surface point instead
            p, n, _, _ = self.bvh.find_nearest(o + d * 0.4)
        return p, n

    def eye(self, H, d, RE, scl, m, shine_m, gaze, tilt=0.0, sink=0.45, shines=((-0.28, -0.88, 0.32, 0.30),)):
        p, n = self.hit(H, d)
        R = E._align((n * 0.35 + Vector(gaze).normalized() * 0.65).normalized()) @ \
            Matrix.Rotation(tilt, 4, "Y")
        c = p - n * RE * scl[1] * sink
        self.ball("Eye", m, Matrix.Translation(c) @ R @ Matrix.Diagonal((RE * scl[0], RE * scl[1], RE * scl[2], 1)),
                  64, 32)
        for (x, y, z, rad) in shines:
            dv = (R.to_3x3() @ Vector((x, y, z))).normalized()
            pos = c + Vector((dv.x * RE * scl[0], dv.y * RE * scl[1], dv.z * RE * scl[2])) * 1.004
            self.ball("EyeShine", shine_m, Matrix.Translation(pos) @ E._align(-dv, axis="Z") @
                      Matrix.Diagonal((RE * rad, RE * rad * 1.1, RE * rad * 0.25, 1)), 16, 8)
        return c, R

    def lid(self, c, R, RE, scl, m, cut=0.35, droop=0.0):
        """Upper eyelid shell (half-lidded = confident / mischievous)."""
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < cut - droop * v.co.x], context="VERTS")
        me = bpy.data.meshes.new(PREFIX + self.name("LidMesh"))
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        me.materials.append(m)
        ob = link(bpy.data.objects.new(PREFIX + self.name("Lid"), me), self.coll)
        ob.matrix_world = Matrix.Translation(c) @ R @ Matrix.Diagonal((RE * scl[0] * 1.08, RE * scl[1] * 1.12,
                                                                        RE * scl[2] * 1.08, 1))
        return ob

    def mouth(self, origin, d, scl, mouth_m, tongue_m=None, shape=lambda x, z: z, tilt=0.0, depth=0.02):
        p, n = self.hit(origin, d)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
        for v in bm.verts:
            v.co.z = shape(v.co.x, v.co.z)
        me = bpy.data.meshes.new(PREFIX + self.name("Cutter"))
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mouth_m)
        cut = link(bpy.data.objects.new(PREFIX + self.name("Cutter"), me), self.coll)
        R = E._align(-n) @ Matrix.Rotation(tilt, 4, "Y")
        cut.matrix_world = Matrix.Translation(p - n * depth) @ R @ Matrix.Diagonal((*scl, 1))
        self.body.data.materials.append(mouth_m)
        before, n0 = self.body.data.copy(), len(self.body.data.polygons)
        ok = False
        for solver in ("EXACT", "FLOAT" if "FLOAT" in [i.identifier for i in bpy.types.BooleanModifier.bl_rna.properties["solver"].enum_items] else "FAST"):
            bo = self.body.modifiers.new("mouth", "BOOLEAN")
            bo.operation, bo.object, bo.solver = "DIFFERENCE", cut, solver
            if hasattr(bo, "material_mode") and solver == "EXACT":
                bo.material_mode = "TRANSFER"
            apply_modifiers(self.body)
            if len(self.body.data.polygons) > 0.6 * n0:          # cut worked
                ok = True
                break
            old = self.body.data                                  # cut destroyed the mesh: restore + retry
            self.body.data = before.copy()
            bpy.data.meshes.remove(old)
        bpy.data.objects.remove(cut)
        if not ok:                                                # last resort: sculpted smile shape on the surface
            self.ball("Smile", mouth_m, Matrix.Translation(p - n * 0.002) @ R @ Matrix.Diagonal((scl[0], scl[1] * 0.3, scl[2] * 0.6, 1)))
        bpy.data.meshes.remove(before)
        if tongue_m:
            self.ball("Tongue", tongue_m, Matrix.Translation(p - n * (depth + scl[1] * 0.35) + Vector((0, 0, -scl[2] * 0.3)))
                      @ R @ Matrix.Diagonal((scl[0] * 0.55, scl[1] * 0.6, scl[2] * 0.4, 1)))
        self.bvh = BVHTree.FromObject(self.body, bpy.context.evaluated_depsgraph_get())
        return p, n

    def brow(self, H, sgn, x, z, lift, m, r=0.012, tilt=0.0):
        pts = []
        for a in np.linspace(-1, 1, 5):
            bp, bn = self.hit(H, (x * sgn + 0.10 * a, -0.74, z + 0.05 * (1 - a * a)))
            pts.append(bp + bn * 0.01 + Vector((0, 0, lift + tilt * a * sgn)))
        return self.tube("Brow", pts, [0.4, 0.9, 1.0, 0.9, 0.4], r, m)

    def finish(self, loc, rot_z, scale, spec):
        root = link(bpy.data.objects.new(PREFIX + self.kind.capitalize() + "V2", None), self.coll)
        for ob in list(self.coll.objects):
            if ob is not root and ob.parent is None:
                mw = ob.matrix_world.copy()
                ob.parent = root
                ob.matrix_world = mw
        root.matrix_world = Matrix.LocRotScale(Vector(loc), Euler((0, 0, rot_z)), Vector((scale,) * 3))
        return {"root": root, "body": self.body, "rig": spec}


def chain(p0, p1, r0, r1, n=10, bend=(0, 0, 0)):
    """Metaball elements along a (slightly bent) limb."""
    out = []
    for u in np.linspace(0, 1, n):
        p = np.array(p0) * (1 - u) + np.array(p1) * u + np.array(bend) * math.sin(math.pi * u)
        out.append(dict(co=tuple(p), radius=(r0 + (r1 - r0) * u) * K, stiffness=2.4))
    return out


def ell(co, r, size):
    return dict(type="ELLIPSOID", co=co, radius=r * K, size=size)


def ball(co, r):
    return dict(co=co, radius=r * K)


# ==========================================================================
# MONKEY - tall, slim, long arms, spiral tail, mischievous
# ==========================================================================
def build_monkey(coll, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    k = Kit(coll, "monkey")
    H = Vector((0, -0.02, 0.97))
    brown, tan = "#B8662A", "#FFD6A6"
    El = [ell(tuple(H), 0.29, (1.16, 0.95, 1.0)), ball((0, 0.03, 1.06), 0.23),
          ell((0, -0.25, 0.87), 0.14, (1.3, 0.85, 0.8)), ball((0, -0.22, 0.81), 0.075), ball((0, 0, 0.74), 0.09),
          ell((0, 0, 0.53), 0.18, (0.95, 0.85, 1.45)), ball((0, -0.07, 0.49), 0.12)]
    for s in (-1, 1):
        El += chain((0.085 * s, 0, 0.36), (0.11 * s, -0.01, 0.07), 0.062, 0.05, 10, bend=(0.02 * s, -0.03, 0))
        El.append(ell((0.12 * s, -0.10, 0.035), 0.065, (1.0, 2.0, 0.55)))           # long feet
    tmp = mat("tmpM", brown)
    body = k.clay("Body", El, [tmp], floor=0.0)
    k.set_body(body)
    masks = [((0.10 * s, H.y - 0.27, H.z + 0.05), (0.15, 0.2, 0.16), 0.4, tan, 1.0) for s in (-1, 1)]
    masks += [((0, -0.25, 0.85), (0.19, 0.2, 0.15), 0.4, tan, 1.0), ((0, -0.16, 0.5), (0.13, 0.12, 0.17), 0.6, tan, 0.9)]
    fm = fur("monkey_FurV2", brown, masks, bump=0.04, scale=300, rim="#FFC98A", rim_amt=0.25)
    body.data.materials[0] = fm
    bpy.data.materials.remove(tmp)
    hand_m = fur("monkey_HandV2", tan, bump=0.02, rim_amt=0.15, sheen=0.4)
    for s in (-1, 1):                                                                 # long arms (to the knees)
        k.clay("Arm", chain((0.14 * s, -0.02, 0.72), (0.30 * s, -0.08, 0.27), 0.048, 0.042, 14,
                            bend=(0.05 * s, 0.02, 0.03)), [fm], smooth=4)
        k.ball("Hand", hand_m, Matrix.Translation((0.31 * s, -0.10, 0.22)) @ Matrix.Diagonal((0.055, 0.04, 0.075, 1)))
    C = (0.30, 0.22, 0.72)                                                              # spiral tail, beside the body
    P = [(0.04, 0.15, 0.40), (0.16, 0.24, 0.42), (0.27, 0.24, 0.52)]
    for a in np.linspace(0, 3.2 * math.pi, 30)[1:]:
        r = 0.17 * (1 - a / (3.6 * math.pi)) + 0.02
        P.append((C[0] + r * math.sin(a), C[1], C[2] - r * math.cos(a)))
    k.tube("Tail", P, [1.0] * (len(P) - 3) + [0.85, 0.7, 0.5], 0.02, fm)
    inner = fur("monkey_EarInV2", tan, bump=0.02, rim_amt=0.1, sheen=0.3)
    for s in (-1, 1):                                                                 # big round side ears
        p, n = k.hit(H, (s, 0.05, 0.06))
        R = E._align(Vector((0.35 * s, -1, 0.1)).normalized())
        k.ball("Ear", fm, Matrix.Translation(p + n * 0.05) @ R @ Matrix.Diagonal((0.15, 0.05, 0.16, 1)))
        k.ball("EarIn", inner, Matrix.Translation(p + n * 0.05 + R.to_3x3() @ Vector((0, -0.03, 0))) @ R @
               Matrix.Diagonal((0.10, 0.025, 0.11, 1)))
    eye_m = eye_mat("monkey_EyeV2", ("#120804", "#4A2810", "#B07A3E"), 0.66, (0.62, 0.62))
    shine = mat("monkey_ShineV2", "#FFFFFF", emit=2.5)
    for s in (-1, 1):                                                                 # big oval eyes, close set
        c, R = k.eye(H, (0.27 * s, -0.9, 0.24), 0.085, (1.0, 0.9, 1.25 if s < 0 else 1.05), eye_m, shine, gaze)
    lash = mat("monkey_BrowV2", "#5A2E12", rough=0.6)
    k.brow(H, -1, 0.27, 0.62, 0.035, lash, 0.014, tilt=-0.01)                         # cocked brow
    k.brow(H, 1, 0.27, 0.58, 0.0, lash, 0.014, tilt=0.02)
    nos = mat("monkey_NoseV2", "#4A2414", rough=0.4)
    for s in (-1, 1):
        p, n = k.hit((0, -0.25, 0.9), (0.08 * s, -1, 0.2))
        k.ball("Nostril", nos, Matrix.Translation(p) @ E._align(-n) @ Matrix.Diagonal((0.014, 0.01, 0.01, 1)))
    k.mouth((0, -0.25, 0.84), (0.05, -0.7, -0.7), (0.12, 0.06, 0.07), mat("monkey_MouthV2", "#6E1A30"),
            mat("monkey_TongueV2", "#FF7898", sss=0.2), shape=lambda x, z: min(z, 0.12 - 0.5 * x * x + 0.25 * x), tilt=0.18)
    for kk, dx in enumerate((-0.04, 0.0, 0.04)):                                    # spiky tuft
        p, n = k.hit(H, (dx, -0.1, 1.0))
        k.tube("Tuft", [p, p + Vector((dx * 0.6, -0.01, 0.07)), p + Vector((dx * 1.4, -0.05, 0.11))], [1, 0.6, 0.1],
               0.016, fm)
    return k.finish(loc, rot_z, scale, dict(neck=0.74, hip=0.36, shoulder=(0.14, -0.02, 0.72), legx=0.10))


# ==========================================================================
# LION - stocky, broad head, layered tuft mane, broad paws, feline muzzle
# ==========================================================================
def build_lion(coll, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    k = Kit(coll, "lion")
    H = Vector((0, -0.03, 0.90))
    gold, cream = "#F0B43C", "#FFEBC0"
    El = [ell(tuple(H), 0.33, (1.18, 0.95, 0.95)), ball((0, -0.20, 1.0), 0.14),
          ball((-0.075, -0.31, 0.81), 0.085), ball((0.075, -0.31, 0.81), 0.085), ball((0, -0.28, 0.75), 0.065),
          ell((0, 0.02, 0.46), 0.27, (1.05, 0.95, 1.05)), ball((0, -0.10, 0.52), 0.17)]
    for s in (-1, 1):
        El += chain((0.13 * s, 0, 0.30), (0.14 * s, -0.02, 0.08), 0.10, 0.09, 8)
        El.append(ell((0.15 * s, -0.08, 0.05), 0.10, (1.2, 1.45, 0.6)))             # broad hind paws
    tmp = mat("tmpL", gold)
    body = k.clay("Body", El, [tmp], floor=0.0)
    k.set_body(body)
    masks = [((0, -0.30, 0.79), (0.18, 0.15, 0.12), 0.5, cream, 1.0),
             ((0, -0.16, 0.48), (0.16, 0.12, 0.2), 0.6, cream, 0.9)]
    fm = fur("lion_FurV2", gold, masks, bump=0.045, scale=260, rim="#FFE29A", rim_amt=0.3)
    body.data.materials[0] = fm
    bpy.data.materials.remove(tmp)
    toe = fur("lion_ToeV2", cream, bump=0.02, rim_amt=0.1, sheen=0.4)
    for s in (-1, 1):                                                                 # sturdy arms + broad toed paws
        k.clay("Arm", chain((0.21 * s, -0.03, 0.62), (0.29 * s, -0.10, 0.37), 0.085, 0.08, 10), [fm], smooth=4)
        k.ball("Paw", fm, Matrix.Translation((0.30 * s, -0.12, 0.32)) @ Matrix.Diagonal((0.11, 0.10, 0.085, 1)))
        for t in (-1, 0, 1):
            k.ball("Toe", toe, Matrix.Translation((0.30 * s + 0.045 * t, -0.215, 0.30)) @ Matrix.Diagonal((0.03, 0.025, 0.028, 1)))
            k.ball("Toe", toe, Matrix.Translation((0.15 * s + 0.045 * t, -0.22, 0.035)) @ Matrix.Diagonal((0.032, 0.03, 0.026, 1)))
    # layered tuft mane: soft base ring + hundreds of tapered curling tufts (one mesh, two tones)
    mane = attr_color_mat("lion_ManeV2", [(0, "#B4461A"), (0.5, "#E06E26"), (1, "#FFA348")], rough=0.75,
                          sheen=0.8, translucent=0.1)
    base = [ball((math.cos(a) * 0.40, H.y + 0.12, H.z + math.sin(a) * 0.39), 0.13) for a in np.linspace(0, 2 * math.pi, 18)]
    k.clay("ManeBase", base, [fur("lion_ManeBaseV2", "#C9561F", bump=0.08, scale=120, clump=0.5, rim="#FF9A40")],
           res=0.02, smooth=3)
    mb = MeshBuilder()
    rng = np.random.default_rng(5)
    for layer, (n, r0, y0, ln, w) in enumerate(((54, 0.31, 0.04, 0.15, 0.075), (48, 0.37, 0.12, 0.17, 0.08),
                                                 (40, 0.33, 0.22, 0.16, 0.08), (28, 0.24, 0.30, 0.14, 0.08))):
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * layer + rng.uniform(-0.3, 0.3)) / n
            d = np.array([math.cos(a), 0.45 + 0.2 * layer, math.sin(a) * 0.97])
            d /= np.linalg.norm(d)
            p0 = np.array([0, H.y + y0, H.z]) + np.array([math.cos(a) * r0, 0, math.sin(a) * r0 * 0.97])
            curl = np.array([-math.sin(a), 0, math.cos(a)]) * rng.uniform(-0.05, 0.05) + np.array([0, 0.03, -0.05])
            L = ln * rng.uniform(0.8, 1.2)
            P = [p0, p0 + d * L * 0.5 + curl * 0.5, p0 + d * L + curl + np.array([0, 0, -0.03])]
            tpl = path_tube_template(catmull(P, 8), np.linspace(w, 0.008, 8) * rng.uniform(0.85, 1.15), seg=7)
            tpl["t"] = np.full(len(tpl["v"]), min(1.0, 0.2 + 0.25 * layer + rng.uniform(-0.15, 0.15)))
            mb.add(tpl, np.eye(4), 0, (1, 1, 1))
    for dx in (-0.07, 0.0, 0.07):                                                     # fringe on the forehead
        p0 = np.array([dx, H.y - 0.05, H.z + 0.30])
        tpl = path_tube_template(catmull([p0, p0 + [dx * 0.4, -0.08, 0.06], p0 + [dx, -0.16, 0.02]], 8),
                                 np.linspace(0.05, 0.008, 8), seg=7)
        tpl["t"] = np.full(len(tpl["v"]), 0.9)
        mb.add(tpl, np.eye(4), 0)
    mb.build(k.name("Mane"), coll, [mane])
    ear_in = mat("lion_EarInV2", "#7A3A20", rough=0.7)
    for s in (-1, 1):
        p, n = k.hit(H, (0.55 * s, 0.1, 0.83))
        R = E._align(Vector((0.3 * s, -1, 0.2)).normalized())
        k.ball("Ear", fm, Matrix.Translation(p + n * 0.06) @ R @ Matrix.Diagonal((0.085, 0.05, 0.08, 1)))
        k.ball("EarIn", ear_in, Matrix.Translation(p + n * 0.06 + R.to_3x3() @ Vector((0, -0.025, 0))) @ R @
               Matrix.Diagonal((0.05, 0.02, 0.05, 1)))
    eye_m = eye_mat("lion_EyeV2", ("#3A1C04", "#C27A12", "#FFD25A"), 0.55, (0.32, 0.85))   # amber, vertical pupil
    shine = mat("lion_ShineV2", "#FFFFFF", emit=2.2)
    for s in (-1, 1):                                                                 # almond eyes, half-lidded
        c, R = k.eye(H, (0.25 * s, -0.9, 0.18), 0.075, (1.4, 0.8, 0.85), eye_m, shine, gaze, tilt=0.2 * s,
                     shines=((-0.3, -0.9, 0.25, 0.22),))
        k.lid(c, R, 0.075, (1.4, 0.8, 0.85), fm, cut=0.55, droop=0.05 * s)
    k.brow(H, -1, 0.26, 0.48, 0.01, mat("lion_BrowV2", "#9A5018"), 0.015, tilt=0.015)
    k.brow(H, 1, 0.26, 0.48, 0.01, mat("lion_BrowV2b", "#9A5018"), 0.015, tilt=0.015)
    nose = mat("lion_NoseV2", "#B05468", rough=0.35, sss=0.2)                        # triangle nose
    p, n = k.hit((0, -0.28, 0.86), (0, -1, 0.35))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
    for v in bm.verts:
        v.co.x *= 0.55 + 0.45 * (v.co.z + 1) / 2
    me = bpy.data.meshes.new(PREFIX + "lion_NoseMesh")
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(nose)
    nob = link(bpy.data.objects.new(PREFIX + k.name("Nose"), me), coll)
    nob.matrix_world = Matrix.Translation(p - n * 0.005) @ E._align(-n) @ Matrix.Diagonal((0.055, 0.03, 0.035, 1))
    mline = mat("lion_MouthLineV2", "#5A2418", rough=0.5)                            # feline "ω" mouth
    q0, _ = k.hit((0, -0.28, 0.80), (0, -1, 0.0))
    for s in (-1, 1):
        a, _ = k.hit((0, -0.28, 0.77), (0.04 * s, -1, -0.2))
        b, _ = k.hit((0, -0.28, 0.78), (0.10 * s, -1, -0.05))
        k.tube("Mouth", [q0, a + Vector((0, -0.004, 0)), b + Vector((0, -0.004, 0.012))], [0.8, 1, 0.6], 0.009, mline)
    dot = mat("lion_WhiskerDotV2", "#9A5A30")
    for s in (-1, 1):
        for j in range(3):
            p, n = k.hit((0.075 * s, -0.31, 0.81), (0.5 * s, -0.8, 0.12 - 0.1 * j))
            k.ball("Dot", dot, Matrix.Translation(p) @ Matrix.Diagonal((0.008, 0.008, 0.008, 1)), 8, 4)
    P = [(0, 0.24, 0.32), (0.06, 0.42, 0.22), (0.14, 0.55, 0.32), (0.16, 0.6, 0.46)]
    k.tube("Tail", P, [1, 0.9, 0.8, 0.7], 0.028, fm)
    k.ball("TailTuft", fur("lion_TuftV2", "#B4461A", bump=0.08, clump=0.5), Matrix.Translation(P[-1]) @
           Matrix.Diagonal((0.065, 0.065, 0.08, 1)))
    return k.finish(loc, rot_z, scale, dict(neck=0.66, hip=0.30, shoulder=(0.21, -0.03, 0.62), legx=0.13))


# ==========================================================================
# RABBIT - pear body, haunches, long hind feet, long ears, glossy eyes, teeth
# ==========================================================================
def _ear_mesh(name, m, length, width, bend, side):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=20, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        t = (z + 1) / 2                                   # 0 base -> 1 tip
        X, Y, Z = x * width * (1 - 0.25 * t), y * width * 0.42, t * length
        if bend:                                          # floppy tip folds over
            a = bend * max(0.0, t - 0.62) / 0.38
            Z, X = Z - length * 0.38 * (1 - math.cos(a)) * (t > 0.62), X + side * length * 0.38 * math.sin(a) * (t > 0.62)
        v.co = (X, Y, Z)
    me = bpy.data.meshes.new(PREFIX + name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(m)
    return me


def build_rabbit(coll, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    k = Kit(coll, "rabbit")
    H = Vector((0, -0.01, 0.86))
    white, pink = "#F8F5F2", "#FFB4C8"
    El = [ell(tuple(H), 0.26, (1.0, 0.95, 1.12)), ball((-0.12, -0.17, 0.78), 0.11), ball((0.12, -0.17, 0.78), 0.11),
          ball((0, -0.23, 0.81), 0.065), ell((0, 0.03, 0.44), 0.22, (1.0, 0.95, 1.15)), ball((0, 0.07, 0.30), 0.22)]
    for s in (-1, 1):
        El.append(ball((0.14 * s, 0.05, 0.20), 0.12))                                  # big haunches
        El.append(ell((0.15 * s, -0.10, 0.04), 0.085, (0.9, 2.2, 0.55)))               # long hind feet
    tmp = mat("tmpR", white)
    body = k.clay("Body", El, [tmp], floor=0.0)
    k.set_body(body)
    fm = fur("rabbit_FurV2", white, [((0, -0.16, 0.45), (0.16, 0.12, 0.2), 0.6, "#FFFFFF", 0.6)], bump=0.05,
             scale=200, clump=0.25, rim="#FFE6EE", rim_amt=0.35, sheen=1.0, sss=0.25)
    body.data.materials[0] = fm
    bpy.data.materials.remove(tmp)
    for s in (-1, 1):                                                                 # small front paws
        k.clay("Arm", chain((0.12 * s, -0.10, 0.54), (0.14 * s, -0.19, 0.42), 0.042, 0.038, 8), [fm], smooth=4)
        k.ball("Paw", fm, Matrix.Translation((0.14 * s, -0.20, 0.40)) @ Matrix.Diagonal((0.045, 0.04, 0.04, 1)))
    inner = mat("rabbit_EarInV2", pink, rough=0.6, sss=0.4, sheen=0.3)
    for s in (-1, 1):                                                                 # long ears, right one flops
        bend = 1.3 if s > 0 else 0.0
        base = Matrix.Translation((0.075 * s, 0.03, H.z + 0.24)) @ Euler((-0.15, 0.18 * s, 0)).to_matrix().to_4x4()
        o = link(bpy.data.objects.new(PREFIX + k.name("Ear"), _ear_mesh(k.name("EarMesh"), fm, 0.60, 0.095, bend, s)), coll)
        o.matrix_world = base
        i = link(bpy.data.objects.new(PREFIX + k.name("EarIn"), _ear_mesh(k.name("EarInMesh"), inner, 0.53, 0.06, bend, s)), coll)
        i.matrix_world = base @ Matrix.Translation((0, -0.022, 0.03))
    eye_m = eye_mat("rabbit_EyeV2", ("#04060C", "#122A4A", "#4F7FB8"), 0.38, (0.75, 0.75), rough=0.06, coat=1.0)
    shine = mat("rabbit_ShineV2", "#FFFFFF", emit=3.0)
    for s in (-1, 1):                                                                 # big glossy eyes, wide set
        k.eye(H, (0.40 * s, -0.82, 0.22), 0.085, (1.0, 0.9, 1.12), eye_m, shine, gaze,
              shines=((-0.30, -0.86, 0.35, 0.34), (0.25, -0.92, -0.2, 0.16)))
    lb = mat("rabbit_BrowV2", "#D8C8C0", rough=0.6)
    for s in (-1, 1):
        k.brow(H, s, 0.30, 0.62, 0.03, lb, 0.01)
    p, n = k.hit((0, -0.23, 0.84), (0, -1, 0.3))
    k.ball("Nose", mat("rabbit_NoseV2", "#FF7FA3", rough=0.35, sss=0.3), Matrix.Translation(p) @ E._align(-n) @
           Matrix.Diagonal((0.03, 0.02, 0.022, 1)))
    yl = mat("rabbit_MouthLineV2", "#B05A6A", rough=0.5)                              # Y mouth
    a0 = p + Vector((0, 0, -0.022))
    a1, _ = k.hit((0, -0.23, 0.78), (0, -1, -0.15))
    k.tube("Mouth", [a0, a1], [1, 1], 0.006, yl)
    for s in (-1, 1):
        b, _ = k.hit((0, -0.23, 0.78), (0.06 * s, -1, -0.12))
        k.tube("Mouth", [a1, (a1 + b) / 2 + Vector((0, -0.003, -0.006)), b + Vector((0, 0, 0.008))], [1, 1, 0.6], 0.006, yl)
    tooth = mat("rabbit_ToothV2", "#FFFFFF", rough=0.3)
    for s in (-1, 1):                                                                 # two front teeth
        k.ball("Tooth", tooth, Matrix.Translation(a1 + Vector((0.011 * s, -0.012, -0.022))) @
               Matrix.Diagonal((0.011, 0.006, 0.02, 1)), 16, 8)
    k.ball("Tail", fur("rabbit_TailV2", "#FFFFFF", bump=0.1, scale=90, clump=0.8, rim_amt=0.4, sheen=1.0),
           Matrix.Translation((0, 0.30, 0.30)) @ Matrix.Diagonal((0.10, 0.09, 0.10, 1)))
    return k.finish(loc, rot_z, scale, dict(neck=0.62, hip=0.30, shoulder=(0.12, -0.10, 0.54), legx=0.14))


# ==========================================================================
# BEAR - huge round belly, thick limbs, padded paws, bead eyes, goofy grin
# ==========================================================================
def build_bear(coll, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    k = Kit(coll, "bear")
    H = Vector((0, -0.03, 1.02))
    brown, honey = "#6A3F22", "#E3AC6C"
    El = [ell(tuple(H), 0.29, (1.05, 0.98, 1.0)), ell((0, -0.26, 0.95), 0.13, (1.35, 0.9, 0.85)),
          ell((0, 0, 0.50), 0.40, (1.05, 1.0, 1.0)), ball((0, -0.13, 0.46), 0.30)]
    for s in (-1, 1):
        El += chain((0.18 * s, 0, 0.22), (0.19 * s, -0.02, 0.07), 0.14, 0.13, 6)       # thick short legs
        El.append(ell((0.20 * s, -0.09, 0.05), 0.13, (1.1, 1.35, 0.55)))
    tmp = mat("tmpB", brown)
    body = k.clay("Body", El, [tmp], floor=0.0)
    k.set_body(body)
    masks = [((0, -0.28, 0.94), (0.19, 0.16, 0.13), 0.45, honey, 1.0),
             ((0, -0.36, 0.45), (0.26, 0.2, 0.28), 0.5, honey, 0.85)]
    fm = fur("bear_FurV2", brown, masks, bump=0.09, scale=140, clump=0.6, rim="#C98A55", rim_amt=0.35, sheen=0.9)
    body.data.materials[0] = fm
    bpy.data.materials.remove(tmp)
    pad = mat("bear_PadV2", "#2A1A12", rough=0.5, sss=0.1)
    for s in (-1, 1):                                                                 # thick arms + padded paws
        k.clay("Arm", chain((0.32 * s, -0.02, 0.70), (0.44 * s, -0.10, 0.46), 0.11, 0.10, 8), [fm], smooth=4)
        k.ball("Paw", fm, Matrix.Translation((0.45 * s, -0.12, 0.41)) @ Matrix.Diagonal((0.12, 0.11, 0.11, 1)))
        k.ball("Pad", pad, Matrix.Translation((0.45 * s, -0.225, 0.41)) @ Matrix.Diagonal((0.06, 0.02, 0.055, 1)))
        k.ball("Pad", pad, Matrix.Translation((0.20 * s, -0.26, 0.05)) @ Matrix.Diagonal((0.07, 0.02, 0.03, 1)))
    inner = fur("bear_EarInV2", honey, bump=0.03, rim_amt=0.1)
    for s in (-1, 1):                                                                 # small round ears on top
        p, n = k.hit(H, (0.55 * s, 0, 0.83))
        R = E._align(Vector((0.2 * s, -1, 0.15)).normalized())
        k.ball("Ear", fm, Matrix.Translation(p + n * 0.04) @ R @ Matrix.Diagonal((0.085, 0.05, 0.08, 1)))
        k.ball("EarIn", inner, Matrix.Translation(p + n * 0.04 + R.to_3x3() @ Vector((0, -0.03, 0))) @ R @
               Matrix.Diagonal((0.05, 0.02, 0.05, 1)))
    bead = mat("bear_EyeV2", "#0A0604", rough=0.08, coat=1.0, coat_rough=0.05, spec=0.7)   # small bead eyes
    shine = mat("bear_ShineV2", "#FFFFFF", emit=2.5)
    for s in (-1, 1):
        k.eye(H, (0.30 * s, -0.88, 0.30), 0.048, (1.0, 0.85, 1.1), bead, shine, gaze, sink=0.3,
              shines=((-0.35, -0.85, 0.4, 0.38),))
    bm_ = mat("bear_BrowV2", "#3A2212", rough=0.6)
    for s in (-1, 1):
        k.brow(H, s, 0.30, 0.66, 0.025, bm_, 0.02, tilt=-0.012)                       # thick, happy brows
    p, n = k.hit((0, -0.26, 1.0), (0, -1, 0.45))
    k.ball("Nose", mat("bear_NoseV2", "#120A08", rough=0.15, coat=0.8), Matrix.Translation(p) @ E._align(-n) @
           Matrix.Diagonal((0.06, 0.04, 0.042, 1)))
    k.mouth((0, -0.26, 0.92), (0, -0.6, -0.8), (0.15, 0.06, 0.085), mat("bear_MouthV2", "#5E1828"),
            mat("bear_TongueV2", "#FF7A92", sss=0.2), shape=lambda x, z: min(z, 0.18 - 0.55 * x * x))
    k.ball("Tail", fm, Matrix.Translation((0, 0.40, 0.36)) @ Matrix.Diagonal((0.07, 0.07, 0.07, 1)))
    return k.finish(loc, rot_z, scale, dict(neck=0.82, hip=0.24, shoulder=(0.32, -0.02, 0.70), legx=0.18))


BUILDERS = {"monkey": build_monkey, "lion": build_lion, "rabbit": build_rabbit, "bear": build_bear}
