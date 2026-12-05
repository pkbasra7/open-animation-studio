"""
Monkey, golden lion, white rabbit and chubby bear - same family look as the elephant.

One generic chibi biped (metaball "clay" body: big head, chubby cheeks, round belly,
stubby legs, separate arms for clapping) + species parts. Face details are ray-cast
onto the surface exactly like the elephant (reusing its eye material, catchlights,
lash lines, brows, open smile + tongue). Soft matte fur (style F), no gloss.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

import elephant as E
from lib import (PREFIX, _tree, apply_modifiers, bsdf_of, link, mat, metaball_mesh, node, srgb, tube)

K = E.K
H = Vector((0.0, -0.02, 0.98))          # head centre (all bipeds)
HR = 0.40                               # head visible radius

SPECIES = {
    # personality: monkey = cheeky (lopsided brow, wide grin); slim, bright orange-caramel
    "monkey": dict(fur="#C9732C", light="#FFDDB0", blush="#FF8FA6", nose="#4A2A18", inner="#FFDDB0",
                   iris=("#1E1008", "#5A3214", "#A8743E"), tuft="#8A4A1E", muzzle=0.15, body=0.9,
                   mouth=(0.135, 0.075, 0.095), brow=(0.0, 0.035), squint=1.0, ear=(0.17, 0.06, 0.18)),
    # lion = proud & playful (confident brows, half-lidded happy eyes)
    "lion": dict(fur="#F2B23A", light="#FFE9B8", blush="#FF8F8F", nose="#B8566A", inner="#FFE0A0",
                 iris=("#2A1606", "#7A4A12", "#D8A040"), mane="#E8782A", mane_in="#C4501E", muzzle=0.14,
                 body=1.0, mouth=(0.115, 0.068, 0.085), brow=(0.015, 0.015), squint=0.9),
    # rabbit = sweet & excitable (raised brows, small smile, big sparkly eyes)
    "rabbit": dict(fur="#F7F4F0", light="#FFFFFF", blush="#FF9DB8", nose="#FF7FA3", inner="#FFB2C8",
                   iris=("#0E1A2C", "#2F5C8F", "#7FB0E0"), muzzle=0.11, body=0.95,
                   mouth=(0.075, 0.05, 0.06), brow=(0.03, 0.03), squint=1.05),
    # bear = cozy & goofy (happy squint, big grin); chubby, dark chocolate with honey muzzle
    "bear": dict(fur="#5A361F", light="#E3A867", blush="#FF8F9A", nose="#2E1A10", inner="#E3A867",
                 iris=("#1C0E06", "#4E2C12", "#9A6A38"), muzzle=0.16, body=1.3,
                 mouth=(0.13, 0.075, 0.09), brow=(-0.012, -0.012), squint=0.8),
}


def _fur(name, sp, masks):
    """Soft matte fur: base + lighter face/belly regions + blush, subtle fur bump."""
    m = mat(name, sp["fur"], rough=0.65, sss=0.12, sss_radius=(1.0, 0.6, 0.45), sheen=0.6, spec=0.3)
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
            mx.inputs[6].default_value = (*srgb(sp["fur"]), 1)
        else:
            nt.links.new(cur, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb(col), 1)
        cur = mx.outputs[2]
    if cur is not None:
        nt.links.new(cur, b.inputs["Base Color"])
    nz = node(nt, "ShaderNodeTexNoise", Scale=180.0, Detail=3.0)
    bn = node(nt, "ShaderNodeBump", Strength=0.04, Distance=0.01)
    nt.links.new(nz.outputs["Fac"], bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def _ball(name, coll, m, loc, scale, rot=(0, 0, 0)):
    ob = link(bpy.data.objects.new(PREFIX + name, E._sphere_mesh("Ball", m, 32, 16)), coll)
    ob.matrix_world = Matrix.LocRotScale(Vector(loc), Euler(rot), Vector(scale))   # survives re-parenting
    return ob


def build_animal(coll, kind, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    sp = SPECIES[kind]
    st = dict(E.STYLES["F"], iris=sp["iris"])
    root = link(bpy.data.objects.new(PREFIX + kind.capitalize(), None), coll)
    bw = sp["body"]
    MZ = Vector((0, H.y - HR * 0.80, H.z - 0.14))          # muzzle centre

    # ---------------- clay body ----------------
    Em = []
    def ball(co, r, **kw):
        Em.append(dict(co=co, radius=r * K, **kw))
    def ell(co, r, size, **kw):
        Em.append(dict(type="ELLIPSOID", co=co, radius=r * K, size=size, **kw))
    ell((0, 0, 0.45), 0.27 * bw, (1.0, 0.92, 1.1))         # body
    ball((0, -0.08, 0.38), 0.20 * bw)                      # round belly
    ell(tuple(H), HR, (1.06, 0.95, 1.0))                   # big round head
    for s in (-1, 1):
        ball((0.19 * s, H.y - 0.24, H.z - 0.12), 0.15)     # chubby cheeks
        ell((0.13 * s, -0.01, 0.15), 0.11 * bw, (1.0, 1.0, 1.3))   # stubby legs
        ell((0.14 * s, -0.07, 0.055), 0.10, (1.0, 1.45, 0.62))      # feet
    ell(tuple(MZ), sp["muzzle"], (1.25, 0.8, 0.85))        # muzzle
    tmp = mat("tmp_" + kind, sp["fur"])
    body = metaball_mesh(f"{kind}_Body", Em, coll, resolution=0.016, smooth_iter=8, mats=[tmp], floor=0.0)
    body.parent = root
    apply_modifiers(body)
    bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())

    def hit(origin, d):
        o, d = Vector(origin), Vector(d).normalized()
        p, n, _, _ = bvh.ray_cast(o + d * 2.0, -d)
        return p, n

    cheeks = [tuple(hit(H, (0.6 * s, -0.75, -0.3))[0]) for s in (-1, 1)]
    masks = [(tuple(MZ), (0.22, 0.2, 0.17), 0.5, sp["light"], 1.0),
             ((0, -0.20, 0.36), (0.19, 0.16, 0.22), 0.6, sp["light"], 0.9)]
    if kind == "monkey":       # heart-shaped tan face
        masks += [((0.13 * s, H.y - 0.30, H.z + 0.05), (0.17, 0.2, 0.17), 0.4, sp["light"], 1.0) for s in (-1, 1)]
    masks += [(c, (0.08, 0.08, 0.06), 0.75, sp["blush"], 0.7) for c in cheeks]
    fur = _fur(f"{kind}_Fur", sp, masks)
    body.data.materials[0] = fur
    bpy.data.materials.remove(tmp)

    # ---------------- arms (separate, for clapping) ----------------
    for s in (-1, 1):
        A = [dict(co=(0.23 * s + 0.11 * s * u ** 0.8, -0.02 - 0.10 * u, 0.62 - 0.26 * u),
                  radius=(0.075 - 0.005 * u) * K, stiffness=2.4) for u in np.linspace(0, 1, 12)]
        A.append(dict(co=(0.34 * s, -0.12, 0.36), radius=0.085 * K))     # round paw
        arm = metaball_mesh(f"{kind}_Arm_{s:+d}", A, coll, resolution=0.014, smooth_iter=4, mats=[fur])
        apply_modifiers(arm)

    # ---------------- nose + smile + tongue ----------------
    np_, nn = hit(MZ + Vector((0, 0, 0.03)), (0, -1, 0.3))
    _ball(f"{kind}_Nose", coll, mat(f"{kind}_Nose", sp["nose"], rough=0.35, sss=0.2),
          np_ - nn * 0.01, (0.05, 0.035, 0.035) if kind != "rabbit" else (0.035, 0.025, 0.025))
    mouth_m = mat(f"{kind}_Mouth", "#6E1A30", rough=0.55)
    tongue_m = mat(f"{kind}_Tongue", "#FF7898", rough=0.4, sss=0.2)
    mp, mn = hit(MZ + Vector((0, 0, -0.03)), (0, -0.55, -0.83))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=36, v_segments=18, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        v.co = (x, y, min(z, 0.15 - 0.45 * x * x))
    cme = bpy.data.meshes.new(PREFIX + kind + "_MouthCutter")
    bm.to_mesh(cme)
    bm.free()
    cme.materials.append(mouth_m)
    cutter = link(bpy.data.objects.new(PREFIX + kind + "_MouthCutter", cme), coll)
    cutter.matrix_world = Matrix.Translation(mp - mn * 0.02) @ E._align(-mn) @ Matrix.Diagonal((*sp.get("mouth", (0.10, 0.06, 0.075)), 1))
    body.data.materials.append(mouth_m)
    bo = body.modifiers.new("mouth", "BOOLEAN")
    bo.operation, bo.object, bo.solver = "DIFFERENCE", cutter, "EXACT"
    if hasattr(bo, "material_mode"):
        bo.material_mode = "TRANSFER"
    apply_modifiers(body)
    bpy.data.objects.remove(cutter)
    tg = link(bpy.data.objects.new(PREFIX + kind + "_Tongue", E._sphere_mesh("Tongue", tongue_m)), coll)
    tg.matrix_world = Matrix.Translation(mp - mn * 0.035 + Vector((0, 0, -0.025))) @ E._align(-mn) @ \
        Matrix.Diagonal((0.055, 0.04, 0.03, 1))
    if kind == "rabbit":                                      # two little front teeth
        tooth = mat("rabbit_Tooth", "#FFFFFF", rough=0.3)
        for s in (-1, 1):
            tp = link(bpy.data.objects.new(PREFIX + "rabbit_Tooth", E._sphere_mesh("Tooth", tooth, 16, 8)), coll)
            tp.matrix_world = Matrix.Translation(mp + Vector((0.013 * s, -0.012, 0.025))) @ E._align(-mn) @ \
                Matrix.Diagonal((0.012, 0.008, 0.02, 1))

    # ---------------- eyes, catchlights, lashes, brows (elephant recipe) ----------------
    eye_m = E._eye_material(f"{kind}_Eye", st)
    shine_m = mat(f"{kind}_EyeShine", "#FFFFFF", emit=st["shine"], rough=0.2)
    lash_m = mat(f"{kind}_Lash", "#1A0E08", rough=0.45)
    brow_m = mat(f"{kind}_Brow", sp.get("tuft", "#3A2414") if kind != "rabbit" else "#C9B8B0", rough=0.6)
    RE = 0.115
    gz = Vector(gaze).normalized()
    for sgn in (-1, 1):
        p, n = hit(H, (0.36 * sgn, -0.86, 0.22))
        c = p - n * RE * 0.42
        R = E._align((n * 0.35 + gz * 0.65).normalized())
        eye = link(bpy.data.objects.new(PREFIX + f"{kind}_Eye_{sgn:+d}", E._sphere_mesh("Eye", eye_m, 64, 32)), coll)
        eye.matrix_world = Matrix.Translation(c) @ R @ Matrix.Diagonal((RE, RE, RE * 1.12 * sp.get("squint", 1.0), 1))
        for d, rad in (((-0.26, -0.90, 0.30), 0.027), ((0.20, -0.95, -0.20), 0.012)):
            dv = (R.to_3x3() @ Vector(d)).normalized()
            pos = c + Vector((dv.x * RE, dv.y * RE, dv.z * RE * 1.12)) * 1.004
            sh = link(bpy.data.objects.new(PREFIX + f"{kind}_EyeShine", E._sphere_mesh("Shine", shine_m, 16, 8)), coll)
            sh.matrix_world = Matrix.Translation(pos) @ E._align(-dv, axis="Z") @ Matrix.Diagonal((rad, rad * 1.15, rad * 0.25, 1))
        Rm = R.to_3x3()
        pts = []
        for a in np.linspace(-1, 1, 11):
            psi, th = a * math.radians(78), math.radians(64 - 6 * (1 - a * a))
            d = Rm @ Vector((math.sin(th) * math.sin(psi), -math.cos(th), math.sin(th) * math.cos(psi)))
            pts.append(c + Vector((d.x, d.y, d.z * 1.12)) * RE * 1.04)
        tube(f"{kind}_Lash_{sgn:+d}", coll, pts, [0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 10)) for i in range(11)],
             0.010, lash_m)
        bpts = []
        for a in np.linspace(-1, 1, 5):
            bp, bn = hit(H, (0.34 * sgn + 0.11 * a, -0.74, 0.60 + 0.05 * (1 - a * a)))
            bpts.append(bp + bn * 0.01 + Vector((0, 0, sp.get("brow", (0, 0))[(sgn + 1) // 2])))
        tube(f"{kind}_Brow_{sgn:+d}", coll, bpts, [0.4, 0.9, 1.0, 0.9, 0.4], 0.013, brow_m)

    # ---------------- species parts ----------------
    inner = mat(f"{kind}_EarInner", sp["inner"], rough=0.6, sss=0.25, sheen=0.3)
    if kind in ("monkey", "bear", "lion"):
        if kind == "monkey":
            dirs, sc_, depth = [(1.0 * s, 0.05, 0.05) for s in (-1, 1)], sp["ear"], 0.04
        elif kind == "bear":
            dirs, sc_, depth = [(0.62 * s, 0.0, 0.78) for s in (-1, 1)], (0.11, 0.06, 0.10), 0.05
        else:
            dirs, sc_, depth = [(0.66 * s, 0.05, 0.74) for s in (-1, 1)], (0.09, 0.05, 0.085), 0.03
        for d in dirs:
            p, n = hit(H, d)
            R = E._align(Vector((d[0] * 0.3, -1, 0.1)).normalized())
            o = _ball(f"{kind}_Ear", coll, fur, (0, 0, 0), (1, 1, 1))
            o.matrix_world = Matrix.Translation(p + n * depth * 0.3) @ R @ Matrix.Diagonal((*sc_, 1))
            i_ = _ball(f"{kind}_EarIn", coll, inner, (0, 0, 0), (1, 1, 1))
            i_.matrix_world = Matrix.Translation(p + n * depth * 0.3 + (R.to_3x3() @ Vector((0, -sc_[1] * 0.55, 0)))) @ R @ \
                Matrix.Diagonal((sc_[0] * 0.68, sc_[1] * 0.5, sc_[2] * 0.68, 1))
    if kind == "rabbit":
        for s in (-1, 1):
            base = Vector((0.12 * s, H.y + 0.02, H.z + HR * 0.85))
            rot = Euler((-0.12, 0.22 * s, 0.0)).to_matrix().to_4x4()
            o = _ball("rabbit_Ear", coll, fur, (0, 0, 0), (1, 1, 1))
            o.matrix_world = Matrix.Translation(base) @ rot @ Matrix.Translation((0, 0, 0.27)) @ Matrix.Diagonal((0.085, 0.045, 0.30, 1))
            i_ = _ball("rabbit_EarIn", coll, inner, (0, 0, 0), (1, 1, 1))
            i_.matrix_world = Matrix.Translation(base) @ rot @ Matrix.Translation((0, -0.026, 0.28)) @ \
                Matrix.Diagonal((0.055, 0.025, 0.24, 1))
        _ball("rabbit_Tail", coll, mat("rabbit_TailFluff", "#FFFFFF", rough=0.9, sheen=1.0, sss=0.3),
              (0, 0.27, 0.30), (0.10, 0.10, 0.10))
    if kind == "lion":            # fluffy mane: ring of puffs behind the face + top tuft
        mane = mat("lion_Mane", sp["mane"], rough=0.75, sheen=0.9, sss=0.1, bump=(45, 0.35))
        mane_in = mat("lion_ManeIn", sp["mane_in"], rough=0.8, sheen=0.7, bump=(45, 0.35))
        rng = np.random.default_rng(7)
        for layer, (n, rr, yoff, r, m_) in enumerate(((22, 1.10, 0.06, 0.12, mane), (18, 0.96, 0.16, 0.13, mane_in),
                                                      (12, 0.70, 0.27, 0.13, mane_in))):
            M = []
            for k in range(n):
                a = 2 * math.pi * (k + 0.5 * layer) / n
                rad = HR * rr * (1 + 0.08 * math.sin(3 * a)) * rng.uniform(0.95, 1.05)
                M.append(dict(co=(math.cos(a) * rad, H.y + yoff, H.z + 0.02 + math.sin(a) * rad * 0.97),
                              radius=r * rng.uniform(0.85, 1.15) * K))
            mo = metaball_mesh(f"lion_Mane_{layer}", M, coll, resolution=0.016, smooth_iter=3, mats=[m_])
            apply_modifiers(mo)
        for k, dx in enumerate((-0.06, 0.0, 0.06)):                # fluffy fringe on top
            q0 = H + Vector((dx, 0.02, HR * 0.92))
            tube(f"lion_Fringe_{k}", coll, [q0, q0 + Vector((dx * 0.5, -0.05, 0.08)), q0 + Vector((dx, -0.12, 0.10))],
                 [1.0, 0.7, 0.2], 0.035, mane)
        P = [(0, 0.25, 0.35), (0.05, 0.42, 0.26), (0.12, 0.55, 0.34), (0.13, 0.58, 0.46)]
        tube("lion_Tail", coll, [Vector(p) for p in P], [1, 0.9, 0.8, 0.7], 0.025, fur)
        _ball("lion_TailTuft", coll, mane, P[-1], (0.06, 0.06, 0.07))
    if kind == "monkey":          # long curly tail + hair tuft
        ang = np.linspace(0, 2.6 * math.pi, 14)
        P = [Vector((0.02 + 0.02 * a, 0.26 + 0.05 * a, 0.25 + 0.06 * math.sin(a) + 0.03 * a)) for a in np.linspace(0, 3, 6)]
        last = P[-1]
        P += [last + Vector((0.08 * math.sin(t), 0.02, 0.08 * (1 - math.cos(t)))) for t in ang[3:10]]
        tube("monkey_Tail", coll, P, [1.0] * len(P), 0.022, fur)
        p, n = hit(H, (0, -0.15, 1.0))
        tuft_m = mat("monkey_Tuft", sp["tuft"], rough=0.6, sheen=0.4)
        for k, (dx, h_) in enumerate(((-0.04, 0.09), (0.0, 0.12), (0.04, 0.085))):
            q0 = p - n * 0.02 + Vector((dx, 0, 0))
            tube(f"monkey_Tuft_{k}", coll, [q0, q0 + Vector((dx * 0.6, -0.02, h_ * 0.6)), q0 + Vector((dx, -0.08, h_))],
                 [1.0, 0.6, 0.15], 0.02, tuft_m)
    if kind == "bear":
        _ball("bear_Tail", coll, fur, (0, 0.30, 0.30), (0.07, 0.07, 0.07))

    for ob in list(coll.objects):
        if ob is not root and ob.parent is None and ob.name.startswith(PREFIX + kind) or \
                (ob.parent is None and ob.name.startswith(PREFIX + "Ball") and ob is not root):
            mw = ob.matrix_world.copy()
            ob.parent = root
            ob.matrix_world = mw
    root.location, root.rotation_euler, root.scale = loc, (0, 0, rot_z), (scale,) * 3
    return {"root": root, "body": body}
