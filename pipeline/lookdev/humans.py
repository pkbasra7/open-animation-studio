"""
Original human children v2: baby, boy and girl (reusable; the six v1 children are in
archive/humans_v1_six_children.py). Each child has its own hand-placed skeleton
(joint positions + limb radii), head shape, eye design, hair geometry, clothing and prop,
so they differ in height, proportions, faces and personality - not one scaled base model.

Built with the same lightweight toolkit as the animals (metaball 'clay', ray-cast face
details, procedural materials) so the cast shares one premium preschool art style.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import elephant as E
from animals_v2 import Kit, ball, chain, ell, eye_mat, fur
from lib import PREFIX, _tree, bsdf_of, link, mat, node, srgb

K = E.K


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------
def skin(name, tone, blush_pts, freckles=False):
    m = mat(name, tone, rough=0.5, sss=0.3, sss_radius=(1.0, 0.35, 0.2), sheen=0.15, spec=0.4)
    nt, b = _tree(m), bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    cur = None
    for p in blush_pts:
        sub = node(nt, "ShaderNodeVectorMath", operation="DISTANCE")
        nt.links.new(tc.outputs["Object"], sub.inputs[0])
        sub.inputs[1].default_value = tuple(p)
        mr = node(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.0, 0.055
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.45, 0.0
        nt.links.new(sub.outputs["Value"], mr.inputs["Value"])
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(mr.outputs[0], mx.inputs["Factor"])
        if cur is None:
            mx.inputs[6].default_value = (*srgb(tone), 1)
        else:
            nt.links.new(cur, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb("#FF6F8E"), 1)
        cur = mx.outputs[2]
    if freckles:
        vor = node(nt, "ShaderNodeTexVoronoi", Scale=180.0)
        fr = node(nt, "ShaderNodeMapRange")
        fr.inputs["From Min"].default_value, fr.inputs["From Max"].default_value = 0.08, 0.03
        fr.inputs["To Max"].default_value = 0.5
        nt.links.new(vor.outputs["Distance"], fr.inputs["Value"])
        area = node(nt, "ShaderNodeVectorMath", operation="DISTANCE")
        nt.links.new(tc.outputs["Object"], area.inputs[0])
        area.inputs[1].default_value = tuple(freckles)
        am = node(nt, "ShaderNodeMapRange")
        am.inputs["From Min"].default_value, am.inputs["From Max"].default_value = 0.09, 0.03
        nt.links.new(area.outputs["Value"], am.inputs["Value"])
        f2 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(fr.outputs[0], f2.inputs[0])
        nt.links.new(am.outputs[0], f2.inputs[1])
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(f2.outputs[0], mx.inputs["Factor"])
        nt.links.new(cur, mx.inputs[6])
        mx.inputs[7].default_value = (*srgb("#B86A3C"), 1)
        cur = mx.outputs[2]
    if cur is not None:
        nt.links.new(cur, b.inputs["Base Color"])
    return m


def cloth(name, col, pattern=None, col2="#FFFFFF", scale=12.0, rough=0.8):
    """Soft fabric: sheen + fine weave bump; optional stripes / polka dots."""
    m = mat(name, col, rough=rough, sheen=0.7, spec=0.25, sss=0.05)
    nt, b = _tree(m), bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    if pattern == "stripes":
        w = node(nt, "ShaderNodeTexWave", Scale=scale)
        w.bands_direction = "Z"
        nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
        f = node(nt, "ShaderNodeMapRange")
        f.inputs["From Min"].default_value, f.inputs["From Max"].default_value = 0.45, 0.55
        nt.links.new(w.outputs["Fac"], f.inputs["Value"])
    elif pattern == "dots":
        v = node(nt, "ShaderNodeTexVoronoi", Scale=scale)
        nt.links.new(tc.outputs["Object"], v.inputs["Vector"])
        f = node(nt, "ShaderNodeMapRange")
        f.inputs["From Min"].default_value, f.inputs["From Max"].default_value = 0.22, 0.17
        nt.links.new(v.outputs["Distance"], f.inputs["Value"])
    if pattern:
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(f.outputs[0], mx.inputs["Factor"])
        mx.inputs[6].default_value = (*srgb(col), 1)
        mx.inputs[7].default_value = (*srgb(col2), 1)
        nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    weave = node(nt, "ShaderNodeTexNoise", Scale=400.0, Detail=2.0)
    bn = node(nt, "ShaderNodeBump", Strength=0.04, Distance=0.005)
    nt.links.new(weave.outputs["Fac"], bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def hair_mat(name, col, tip, strands=40.0, curly=False):
    m = mat(name, col, rough=0.45, sheen=0.6, spec=0.5, coat=0.2, coat_rough=0.3)
    nt, b = _tree(m), bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    if curly:
        tex = node(nt, "ShaderNodeTexVoronoi", Scale=strands)
        out = tex.outputs["Distance"]
    else:
        tex = node(nt, "ShaderNodeTexWave", Scale=strands, Distortion=4.0)
        tex.bands_direction = "Z"
        out = tex.outputs["Fac"]
    nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
    mx = node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(out, mx.inputs["Factor"])
    mx.inputs[6].default_value = (*srgb(col), 1)
    mx.inputs[7].default_value = (*srgb(tip), 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    bn = node(nt, "ShaderNodeBump", Strength=0.25, Distance=0.01)
    nt.links.new(out, bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def plastic(name, col):
    return mat(name, col, rough=0.3, coat=0.5, coat_rough=0.15, spec=0.5)


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------
def hair_cap(k, H, r, scale, m, hairline=-0.05, face_open=0.5, back_len=0.0, name="HairCap"):
    """Shell over the skull with a face opening; back_len lengthens it into long hair."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1.0)
    kill = []
    for v in bm.verts:
        x, y, z = v.co
        if z < hairline - (0.0 if y > 0.2 else 0.25 * max(0, -y)) and not (back_len and y > 0.1):
            kill.append(v)
        elif y < -face_open and z < 0.62:
            kill.append(v)
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    if back_len:
        for v in bm.verts:
            if v.co.y > 0.1 and v.co.z < 0.2:
                v.co.z -= back_len * (0.2 - v.co.z) / 1.2
    me = bpy.data.meshes.new(PREFIX + k.name(name + "Mesh"))
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(m)
    ob = link(bpy.data.objects.new(PREFIX + k.name(name), me), k.coll)
    ob.matrix_world = Matrix.Translation(H) @ Matrix.Diagonal((r * scale[0], r * scale[1], r * scale[2], 1))
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness, sol.offset = 0.018, 1.0
    return ob


def lashes(k, c, R, RE, scl, m, outer=1):
    Rm = R.to_3x3()
    pts = []
    for a in np.linspace(-1, 1, 9):
        psi, th = a * math.radians(75), math.radians(60 - 6 * (1 - a * a))
        d = Rm @ Vector((math.sin(th) * math.sin(psi), -math.cos(th), math.sin(th) * math.cos(psi)))
        pts.append(c + Vector((d.x * scl[0], d.y * scl[1], d.z * scl[2])) * RE * 1.05)
    k.tube("Lash", pts, [0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 8)) for i in range(9)], 0.006, m)
    end = pts[-1] if outer > 0 else pts[0]
    d = (end - (pts[-2] if outer > 0 else pts[1])).normalized()
    k.tube("LashFlick", [end, end + d * 0.012 + Vector((0, 0, 0.012)), end + d * 0.02 + Vector((0, -0.004, 0.02))],
           [1, 0.6, 0.15], 0.004, m)


def face(k, H, hr, spec, gaze):
    """Eyes (style per child), brows, nose, ears, mouth or pacifier."""
    st = spec["eyes"]
    em = eye_mat(k.kind + "_Eye", st["iris"], st["edge"], st.get("pupil", (0.6, 0.6)), rough=0.1, coat=0.7)
    shine = mat(k.kind + "_Shine", "#FFFFFF", emit=2.6)
    lash_m = mat(k.kind + "_Lash", spec["hair"][0] if spec["hair"] else "#2A1A10", rough=0.5)
    RE, scl = st["r"] * hr, st["scale"]
    for s in (-1, 1):
        c, R = k.eye(H, (st["x"] * s, -0.88, st["z"]), RE, scl, em, shine, gaze, tilt=st.get("tilt", 0) * s,
                     shines=((-0.3, -0.88, 0.32, 0.32), (0.22, -0.93, -0.2, 0.14)))
        if st.get("lid"):
            k.lid(c, R, RE, scl, spec["skin_m"], cut=st["lid"], droop=0.0)
        if st.get("lashes"):
            lashes(k, c, R, RE, scl, lash_m, s)
        k.brow(H, s, st["x"], st["z"] + 0.30, st.get("brow", 0.0) * hr, lash_m, 0.010 * hr / 0.16)
    p, n = k.hit(H + Vector((0, 0, -0.08 * hr / 0.16)), (0, -1, 0.05))
    k.ball("Nose", spec["skin_m"], Matrix.Translation(p - n * 0.004) @ E._align(-n) @
           Matrix.Diagonal((spec["nose"] * 1.3, spec["nose"], spec["nose"], 1)))
    for s in (-1, 1):
        p, n = k.hit(H, (s, 0.05, -0.02))
        k.ball("Ear", spec["skin_m"], Matrix.Translation(p) @ E._align(Vector((s, -0.3, 0)).normalized()) @
               Matrix.Diagonal((0.18 * hr, 0.08 * hr, 0.26 * hr, 1)))
    mz = H + Vector((0, 0, -0.36 * hr))
    if spec.get("pacifier"):
        col = spec["pacifier"]
        p, n = k.hit(mz, (0, -1, -0.1))
        R = E._align(-n)
        k.ball("PacShield", plastic(k.kind + "_Pac", col), Matrix.Translation(p - n * 0.012 * hr / 0.16 * -1) @ R @
               Matrix.Diagonal((0.24 * hr, 0.05 * hr, 0.18 * hr, 1)))
        ring = [p - n * -0.07 * hr + R.to_3x3() @ Vector((0.13 * hr * math.cos(a), 0, 0.13 * hr * math.sin(a) - 0.06 * hr))
                for a in np.linspace(0, 2 * math.pi, 14)]
        k.tube("PacRing", ring, [1] * 14, 0.025 * hr, plastic(k.kind + "_PacRing", "#FFFFFF"))
    else:
        mo = spec["mouth"]
        k.mouth(mz, (0, -1, -0.15), (mo[0] * hr, 0.18 * hr, mo[1] * hr), mat(k.kind + "_Mouth", "#7A2632"),
                mat(k.kind + "_Tongue", "#FF8296", sss=0.2) if mo[2] else None,
                shape=lambda x, z: min(z, 0.2 - 0.55 * x * x), depth=0.02 * hr / 0.16)
        if mo[3]:                                         # visible top teeth
            p, n = k.hit(mz + Vector((0, 0, 0.02 * hr)), (0, -1, -0.1))
            k.ball("Teeth", mat(k.kind + "_Teeth", "#FFFFFF", rough=0.3), Matrix.Translation(p - n * 0.012) @ E._align(-n) @
                   Matrix.Diagonal((mo[0] * hr * 0.6, 0.04 * hr, 0.05 * hr, 1)))


# --------------------------------------------------------------------------
# the six children: joint positions (facing -Y, feet on z=0) and design choices
# --------------------------------------------------------------------------
# Active premium cast (the six-child v1 set is archived in archive/humans_v1_six_children.py)
CHILDREN = {
    "baby": dict(                  # 1 year: chubby crawler with a pacifier
        skin="#F7CDB0", hair=("#D9A25F", "#F2C885"), head=((0, -0.33, 0.39), 0.185, (1.08, 1.0, 0.98)),
        torso=[ell((0, -0.11, 0.27), 0.145, (1.05, 1.25, 0.88)), ball((0, 0.12, 0.25), 0.145)],
        limbs=[((0.10, -0.17, 0.28), (0.115, -0.22, 0.11), (0.115, -0.235, 0.028), 0.058, "arm"),
               ((0.09, 0.13, 0.22), (0.10, 0.18, 0.06), (0.09, 0.34, 0.048), 0.078, "leg")],
        cover={"torso": True, "arm": 0.35, "leg": 0.6}, outfit=("#5DB7F5", "dots", "#FFFFFF"),
        eyes=dict(iris=("#22313F", "#4F7896", "#A7C7DD"), edge=0.40, pupil=(0.5, 0.5), r=0.31, scale=(1, 0.9, 1.08), x=0.30, z=0.13,
                  brow=0.02),
        nose=0.024, pacifier="#8FD3FF", props=["curl", "collar", "patch", "thumbs"]),
    "boy": dict(                   # 3 years: playful, curly hair, overalls, toy car
        skin="#C98F63", hair=("#24130A", "#4A2C18"), head=((0, -0.02, 0.80), 0.18, (1.06, 0.98, 1.02)),
        torso=[ell((0, 0, 0.47), 0.15, (1.08, 0.95, 1.2)), ball((0, -0.05, 0.43), 0.12)],
        limbs=[((0.14, -0.01, 0.59), (0.18, -0.08, 0.48), (0.12, -0.19, 0.41), 0.05, "arm"),
               ((0.075, 0, 0.30), (0.08, -0.01, 0.15), (0.08, -0.02, 0.045), 0.066, "leg")],
        cover={"torso": True, "arm": 0.45, "leg": 0.75}, outfit=("#FF6B4A", "stripes", "#FFFFFF"),
        pants="#3C6FD8", shoes="#FFCF3A",
        eyes=dict(iris=("#140A04", "#5A3418", "#A06A38"), edge=0.45, pupil=(0.52, 0.52), r=0.27, scale=(1, 0.9, 1.02), x=0.30, z=0.10,
                  lid=0.62, brow=0.03),
        nose=0.025, mouth=(0.38, 0.25, True, True), props=["curly", "car", "overalls", "thumbs"]),
    "girl": dict(                  # 5 years: cheerful, ponytails, colourful dress, teddy bear
        skin="#8D5A3B", hair=("#170D08", "#3A2418"), head=((0, -0.02, 1.02), 0.168, (0.98, 0.95, 1.06)),
        torso=[ell((0, 0, 0.70), 0.115, (0.95, 0.8, 1.5))],
        limbs=[((-0.13, -0.01, 0.84), (-0.24, -0.03, 0.95), (-0.30, -0.06, 1.10), 0.04, "arm"),
               ((0.13, -0.01, 0.84), (0.16, -0.10, 0.72), (0.05, -0.17, 0.71), 0.04, "arm1"),
               ((0.065, 0, 0.52), (0.07, -0.01, 0.27), (0.07, -0.02, 0.04), 0.05, "leg")],
        cover={"torso": True, "arm": 0.15, "leg": 0.0}, outfit=("#FF5FA2", "dots", "#FFE45C"), skirt=0.30,
        shoes="#E23C6B",
        eyes=dict(iris=("#0C0604", "#4A2A16", "#94603A"), edge=0.44, pupil=(0.5, 0.5), r=0.28, scale=(1.08, 0.88, 1.05), x=0.30,
                  z=0.11, lashes=True, brow=0.03),
        nose=0.021, mouth=(0.32, 0.21, True, True),
        props=["ponytails", "teddy_hug", "puffsleeves", "collar", "ruffle", "socks", "thumbs"]),
}


def build_child(coll, kind, loc=(0, 0, 0), rot_z=0.0, scale=1.0, gaze=(0, -1, 0.05)):
    sp = dict(CHILDREN[kind])
    k = Kit(coll, kind)
    Hc, hr, hs = sp["head"]
    lift = sp.get("lift", 0.0)
    up = Vector((0, 0, lift))
    H = Vector(Hc) + up
    # ---- skin body: head, neck, torso, limbs, hands ----
    El = [ell(tuple(H), hr, hs), ball(tuple(H + Vector((0, -0.09 * hr / 0.16, -0.10 * hr / 0.16))), hr * 0.62)]
    for s in (-1, 1):
        El.append(ball(tuple(H + Vector((0.09 * s * hr / 0.16, -0.10 * hr / 0.16, -0.06 * hr / 0.16))), hr * 0.42))
    El += [dict(e, co=tuple(Vector(e["co"]) + up)) for e in sp["torso"]]
    neck = (Vector(sp["torso"][0]["co"]) + up + H) / 2
    El.append(ball(tuple(neck), hr * 0.38))
    limbs = []
    for (a, b, c, r, kindl) in sp["limbs"]:
        sides = (1,) if kindl.endswith("1") else ((-1,) if kindl == "arm" and a[0] < 0 else (-1, 1))
        for s in sides:
            sx = s if a[0] >= 0 else 1
            A_, B_, C_ = (Vector((p[0] * sx, p[1], p[2])) + up for p in (a, b, c))
            El += chain(tuple(A_), tuple(B_), r, r * 0.92, 7) + chain(tuple(B_), tuple(C_), r * 0.92, r * 0.85, 7)
            end = ball(tuple(C_), r * (1.3 if kindl.startswith("arm") else 1.1))
            El.append(end)
            limbs.append((kindl.rstrip("1"), A_, B_, C_, r))
    tone = sp["skin"]
    tmp = mat("tmp_" + kind, tone)
    body = k.clay("Body", El, [tmp], res=0.008, floor=None if kind == "baby" else 0.0)
    k.set_body(body)
    cheeks = [k.hit(H, (0.55 * s, -0.8, -0.32))[0] for s in (-1, 1)]
    skm = skin(kind + "_Skin", tone, cheeks, freckles=tuple(H + Vector((0, -hr, -0.02))) if sp.get("freckles") else False)
    body.data.materials[0] = skm
    bpy.data.materials.remove(tmp)
    sp["skin_m"] = skm
    # ---- clothing shells (slightly larger metaballs over the covered parts) ----
    col, pat, col2 = sp["outfit"]
    top = cloth(kind + "_Top", col, pat, col2 or "#FFFFFF", scale=14 if pat == "stripes" else 30)
    C = [dict(e, radius=e["radius"] * 1.0 + 0.016 * K) for e in El if e is not El[0]][3:4 + len(sp["torso"])]
    C = [dict(e, co=tuple(Vector(e["co"]) + up), radius=e["radius"] + 0.016 * K) for e in sp["torso"]]
    for (kindl, A_, B_, C_, r) in limbs:
        frac = sp["cover"].get(kindl, 0.0)
        if frac:
            P2 = A_ + (B_ - A_) * min(1, frac * 2) if frac <= 0.5 else B_ + (C_ - B_) * (frac - 0.5) * 2
            pants = kindl == "leg" and (sp.get("pants") or sp.get("leggings"))
            target = C if not pants else None
            els = chain(tuple(A_), tuple(P2), r + 0.014, r + 0.012, 6)
            if pants:
                k.clay("Pants", els + [ball(tuple(A_ + Vector((-A_.x, 0, 0.04))), r * 1.6)],
                       [cloth(kind + "_Pants", sp.get("pants") or sp["leggings"])], res=0.009, smooth=4)
            else:
                C += els
    k.clay("Outfit", C, [top], res=0.009, smooth=5)
    if sp.get("skirt"):                                    # flared skirt / dress hem
        tz = Vector(sp["torso"][0]["co"]) + up
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=False, cap_tris=False, segments=40, radius1=sp["skirt"], radius2=0.11,
                              depth=0.20)
        me = bpy.data.meshes.new(PREFIX + k.name("SkirtMesh"))
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        me.materials.append(top)
        ob = link(bpy.data.objects.new(PREFIX + k.name("Skirt"), me), coll)
        ob.matrix_world = Matrix.Translation(tz + Vector((0, 0, -0.20))) @ Matrix.Diagonal((1, 0.85, 1, 1))
        ob.modifiers.new("t", "SOLIDIFY").thickness = 0.01
    if sp.get("leggings") is None and sp.get("pants"):
        pass
    if sp.get("shoes"):
        sm = plastic(kind + "_Shoe", sp["shoes"])
        for (kindl, A_, B_, C_, r) in limbs:
            if kindl == "leg":
                k.ball("Shoe", sm, Matrix.Translation(C_ + Vector((0, -0.03, -0.005))) @
                       Matrix.Diagonal((r * 1.35, r * 2.1, r * 0.9, 1)))
    # ---- face ----
    face(k, H, hr, sp, gaze)
    # ---- hair + props ----
    hc, tip = sp["hair"]
    for prop in sp["props"]:
        if prop == "curl":
            p, n = k.hit(H, (0, -0.2, 1))
            k.tube("Curl", [p, p + Vector((0.01, -0.02, 0.04)), p + Vector((0.035, -0.03, 0.035)),
                            p + Vector((0.03, -0.015, 0.015))], [1, 0.8, 0.5, 0.2], 0.012, hair_mat(kind + "_Hair", hc, tip))
        elif prop == "puff":
            hm = hair_mat(kind + "_Hair", hc, tip, 60, curly=True)
            hair_cap(k, H, hr, (1.04, 1.04, 1.03), hm, hairline=0.15, face_open=0.45)
            k.ball("Puff", hm, Matrix.Translation(H + Vector((0, 0.02, hr * 1.05))) @ Matrix.Diagonal((0.07, 0.07, 0.065, 1)))
            bow = plastic(kind + "_Bow", "#FF5FA8")
            for s in (-1, 1):
                k.ball("Bow", bow, Matrix.Translation(H + Vector((0.05 * s, -0.04, hr * 1.12))) @
                       Euler((0, 0.5 * s, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.04, 0.015, 0.025, 1)))
        elif prop == "curly":
            hm = hair_mat(kind + "_Hair", hc, tip, 70, curly=True)
            CL = []
            rng = np.random.default_rng(2)
            for d in np.array([[math.cos(a) * math.sin(b), math.sin(a) * math.sin(b), math.cos(b)]
                               for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for b in (0.25, 0.65, 1.05, 1.35)]):
                if d[1] < -0.55 and d[2] < 0.75:
                    continue
                CL.append(ball(tuple(H + Vector(d) * hr * rng.uniform(1.0, 1.1)), 0.055 * rng.uniform(0.7, 1.3)))
            k.clay("Curls", CL, [hm], res=0.009, smooth=2)
        elif prop == "pigtails":
            hm = hair_mat(kind + "_Hair", hc, tip, 45)
            hair_cap(k, H, hr, (1.05, 1.05, 1.06), hm, hairline=-0.15, face_open=0.42)
            tie = plastic(kind + "_Tie", "#3FB8FF")
            for s in (-1, 1):
                base = H + Vector((0.15 * s, 0.03, 0.05))
                k.tube("Pigtail", [base, base + Vector((0.08 * s, 0.02, -0.04)), base + Vector((0.10 * s, 0.03, -0.14)),
                                   base + Vector((0.07 * s, 0.02, -0.22))], [1, 1.2, 0.9, 0.3], 0.05, hm)
                k.ball("Tie", tie, Matrix.Translation(base + Vector((0.03 * s, 0.01, -0.005))) @ Matrix.Diagonal((0.025, 0.025, 0.025, 1)))
            for dx in (-0.06, -0.02, 0.03, 0.07):          # bangs
                p, n = k.hit(H, (dx * 2.5, -0.55, 0.85))
                k.tube("Bang", [p + n * 0.012, p + n * 0.02 + Vector((0, -0.02, -0.04)), p + n * 0.012 + Vector((0.005, -0.03, -0.07))],
                       [1, 0.8, 0.3], 0.02, hm)
        elif prop == "spiky":
            hm = hair_mat(kind + "_Hair", hc, tip, 80)
            hair_cap(k, H, hr, (1.03, 1.03, 1.03), hm, hairline=0.05, face_open=0.48)
            for i, a in enumerate(np.linspace(-0.9, 0.9, 7)):
                p, n = k.hit(H, (a * 0.5, 0.1 - 0.3 * (1 - abs(a)), 1))
                k.tube("Spike", [p, p + n * 0.05 + Vector((0, -0.01, 0.02)), p + n * 0.08 + Vector((0, 0.01, 0.03))],
                       [1, 0.6, 0.1], 0.022, hm)
        elif prop == "long":
            hm = hair_mat(kind + "_Hair", hc, tip, 50)
            hair_cap(k, H, hr, (1.05, 1.06, 1.07), hm, hairline=-0.1, face_open=0.42, back_len=1.6)
            for dx in np.linspace(-0.09, 0.09, 6):
                p, n = k.hit(H, (dx * 2.2, -0.55, 0.85))
                k.tube("Bang", [p + n * 0.01, p + n * 0.02 + Vector((0, -0.02, -0.04)), p + n * 0.012 + Vector((0, -0.03, -0.075))],
                       [1, 0.85, 0.4], 0.022, hm)
        elif prop == "headband":
            ring = [H + Vector((hr * 1.07 * math.cos(a), 0.02, hr * 1.07 * math.sin(a) + 0.01))
                    for a in np.linspace(0.15, math.pi - 0.15, 16)]
            k.tube("Headband", ring, [1] * 16, 0.012, plastic(kind + "_Band", "#FFD23F"))
        elif prop == "teddy":
            tb = fur(kind + "_Teddy", "#B07440", bump=0.06, scale=150, clump=0.5, rim_amt=0.3)
            tc_ = Vector((0, -0.19, 0.20))
            for co, r in (((0, 0, 0), 0.06), ((0, -0.005, 0.07), 0.045), ((-0.035, 0, 0.11), 0.017),
                          ((0.035, 0, 0.11), 0.017), ((-0.05, -0.01, 0.0), 0.02), ((0.05, -0.01, 0.0), 0.02)):
                k.ball("Teddy", tb, Matrix.Translation(tc_ + Vector(co)) @ Matrix.Diagonal((r, r, r, 1)))
            k.ball("TeddyNose", mat(kind + "_TeddyNose", "#2A1A12"), Matrix.Translation(tc_ + Vector((0, -0.045, 0.065))) @
                   Matrix.Diagonal((0.008, 0.006, 0.006, 1)))
        elif prop == "car":
            cc = Vector((0, -0.24, 0.40)) + up
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            me = bpy.data.meshes.new(PREFIX + k.name("CarMesh"))
            bm.to_mesh(me)
            bm.free()
            me.materials.append(plastic(kind + "_Car", "#FF3B3B"))
            car = link(bpy.data.objects.new(PREFIX + k.name("Car"), me), coll)
            car.matrix_world = Matrix.Translation(cc) @ Matrix.Diagonal((0.20, 0.11, 0.06, 1))
            bv = car.modifiers.new("bevel", "BEVEL")
            bv.width, bv.segments, bv.limit_method = 0.25, 4, "NONE"
            car.modifiers.new("sub", "SUBSURF").levels = 1
            k.ball("CarCabin", plastic(kind + "_CarTop", "#FFD23F"), Matrix.Translation(cc + Vector((0.01, 0, 0.05))) @
                   Matrix.Diagonal((0.065, 0.05, 0.04, 1)))
            k.ball("CarWindow", mat(kind + "_Glass", "#8FD8FF", rough=0.05, coat=1.0), Matrix.Translation(cc + Vector((0.01, -0.035, 0.055))) @
                   Matrix.Diagonal((0.05, 0.02, 0.025, 1)))
            tire, hub = plastic(kind + "_Tire", "#262626"), mat(kind + "_Hub", "#E8E8E8", rough=0.25, metal=0.6)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    wc = cc + Vector((0.065 * sx, 0.055 * sy, -0.035))
                    k.ball("Wheel", tire, Matrix.Translation(wc) @ Matrix.Diagonal((0.028, 0.016, 0.028, 1)))
                    k.ball("Hub", hub, Matrix.Translation(wc + Vector((0, 0.013 * sy, 0))) @ Matrix.Diagonal((0.013, 0.006, 0.013, 1)), 12, 6)
        elif prop == "tambourine":
            tm = plastic(kind + "_Tamb", "#FF5FA8")
            for (kindl, A_, B_, C_, r) in limbs:
                if kindl == "arm" and C_.x > 0:
                    cc = C_ + Vector((0.03, -0.02, 0.06))
            ring = [cc + Vector((0.075 * math.cos(a), 0, 0.075 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 18)]
            k.tube("Tamb", ring, [1] * 18, 0.014, tm)
            k.ball("TambSkin", mat(kind + "_TambSkin", "#FFF4DA", rough=0.6), Matrix.Translation(cc) @
                   Matrix.Diagonal((0.07, 0.004, 0.07, 1)))
            gm = mat(kind + "_Jingle", "#FFD23F", rough=0.2, metal=0.8)
            for a in np.linspace(0, 2 * math.pi, 6, endpoint=False):
                k.ball("Jingle", gm, Matrix.Translation(cc + Vector((0.075 * math.cos(a), -0.005, 0.075 * math.sin(a)))) @
                       Matrix.Diagonal((0.016, 0.008, 0.016, 1)), 12, 6)
    for prop in sp["props"]:
        if False:
            pass
        elif prop == "thumbs":
            for (kindl, A_, B_, C_, r) in limbs:
                if kindl == "arm":
                    inward = Vector((-0.6 if C_.x > 0 else 0.6, -0.8, 0.3)).normalized()
                    k.ball("Thumb", skm, Matrix.Translation(C_ + inward * r * 1.1) @ Matrix.Diagonal((r * 0.45, r * 0.45, r * 0.6, 1)))
        elif prop == "collar":
            tz = Vector(sp["torso"][0]["co"]) + up
            d = (H - tz).normalized()
            nk = neck + d * (-0.015)
            u = d.cross(Vector((1, 0, 0))).normalized()
            v = d.cross(u).normalized()
            rad = hr * 0.52
            ring = [nk + (u * math.cos(a) + v * math.sin(a)) * rad for a in np.linspace(0, 2 * math.pi, 20)]
            cm = cloth(kind + "_Collar", "#FFFFFF")
            k.tube("Collar", ring, [1] * 20, 0.02, cm)
            fwd = Vector((0, -1, 0)) - d * d.y
            for s_ in (-1, 1):
                k.ball("CollarFlap", cm, Matrix.Translation(nk + fwd.normalized() * rad * 0.8 + Vector((0.045 * s_, 0, -0.01)))
                       @ Matrix.Diagonal((0.045, 0.012, 0.035, 1)))
        elif prop == "patch":                                  # little duck applique on the romper back
            p, n = k.hit(Vector((0, 0.0, 0.3)), (0, 0.25, 1))
            k.ball("Patch", cloth(kind + "_Patch", "#FFD23F"), Matrix.Translation(p + n * 0.02) @ E._align(-n, axis="Z") @
                   Matrix.Diagonal((0.05, 0.04, 0.008, 1)))
        elif prop == "overalls":
            pm = cloth(kind + "_Overalls", sp["pants"])
            tz = Vector(sp["torso"][0]["co"]) + up
            p, n = k.hit(tz + Vector((0, 0, -0.02)), (0, -1, 0))
            k.ball("Bib", pm, Matrix.Translation(p + n * 0.012) @ E._align(-n) @ Matrix.Diagonal((0.10, 0.02, 0.10, 1)))
            bm_ = plastic(kind + "_Button", "#FFD23F")
            for s_ in (-1, 1):
                top = p + n * 0.02 + Vector((0.07 * s_, 0, 0.08))
                back = tz + Vector((0.08 * s_, 0.16, 0.05))
                sh = tz + Vector((0.10 * s_, 0.0, 0.19))
                k.tube("Strap", [top, sh + Vector((0, -0.05, 0.02)), sh + Vector((0, 0.06, 0.0)), back], [1, 1, 1, 1], 0.012, pm)
                k.ball("Button", bm_, Matrix.Translation(top + Vector((0, -0.01, 0))) @ Matrix.Diagonal((0.016, 0.01, 0.016, 1)))
        elif prop == "ponytails":
            hm = hair_mat(kind + "_Hair", hc, tip, 55)
            hair_cap(k, H, hr, (1.05, 1.05, 1.06), hm, hairline=-0.12, face_open=0.42)
            bow = plastic(kind + "_Bow", "#FFD23F")
            for s_ in (-1, 1):
                base = H + Vector((0.13 * s_, 0.04, 0.13))
                k.tube("Ponytail", [base, base + Vector((0.08 * s_, 0.03, 0.05)), base + Vector((0.15 * s_, 0.04, -0.03)),
                                    base + Vector((0.16 * s_, 0.03, -0.15)), base + Vector((0.12 * s_, 0.02, -0.22))],
                       [0.8, 1.3, 1.2, 0.8, 0.25], 0.045, hm)
                for lobe in (-1, 1):
                    k.ball("Bow", bow, Matrix.Translation(base + Vector((0.01 * s_, -0.02, 0.035 * lobe))) @
                           Euler((0.5 * lobe, 0, 0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.02, 0.012, 0.035, 1)))
            for dx in np.linspace(-0.08, 0.08, 6):
                p, n = k.hit(H, (dx * 2.4, -0.55, 0.85))
                k.tube("Bang", [p + n * 0.01, p + n * 0.02 + Vector((0, -0.02, -0.035)), p + n * 0.012 + Vector((0, -0.03, -0.065))],
                       [1, 0.85, 0.4], 0.02, hm)
        elif prop == "teddy_hug":
            tb = fur(kind + "_Teddy", "#C08048", bump=0.06, scale=150, clump=0.5, rim_amt=0.3)
            tc_ = Vector((0.0, -0.20, 0.72)) + up
            for co, r in (((0, 0, 0), 0.06), ((0, -0.005, 0.075), 0.048), ((-0.038, 0, 0.115), 0.018), ((0.038, 0, 0.115), 0.018),
                          ((-0.055, -0.01, -0.01), 0.022), ((0.055, -0.01, -0.01), 0.022), ((-0.03, -0.02, -0.06), 0.025),
                          ((0.03, -0.02, -0.06), 0.025)):
                k.ball("Teddy", tb, Matrix.Translation(tc_ + Vector(co)) @ Matrix.Diagonal((r, r, r, 1)))
            k.ball("TeddyMuzzle", fur(kind + "_TeddyMuzzle", "#F2D2A8", bump=0.02), Matrix.Translation(tc_ + Vector((0, -0.045, 0.065))) @
                   Matrix.Diagonal((0.022, 0.012, 0.016, 1)))
            dk = mat(kind + "_TeddyEye", "#1A0E08", rough=0.2, coat=0.8)
            for co, r in (((0, -0.058, 0.072), 0.008), ((-0.017, -0.045, 0.088), 0.006), ((0.017, -0.045, 0.088), 0.006)):
                k.ball("TeddyFace", dk, Matrix.Translation(tc_ + Vector(co)) @ Matrix.Diagonal((r, r * 0.7, r, 1)), 12, 6)
            k.ball("TeddyBow", plastic(kind + "_TeddyBow", "#3FB8FF"), Matrix.Translation(tc_ + Vector((0, -0.04, 0.035))) @
                   Matrix.Diagonal((0.03, 0.01, 0.014, 1)))
        elif prop == "puffsleeves":
            for (kindl, A_, B_, C_, r) in limbs:
                if kindl == "arm":
                    k.ball("Sleeve", top, Matrix.Translation(A_ + (B_ - A_) * 0.18) @ Matrix.Diagonal((0.06, 0.055, 0.055, 1)))
        elif prop == "ruffle":
            tz = Vector(sp["torso"][0]["co"]) + up + Vector((0, 0, -0.30))
            ring = [tz + Vector((sp["skirt"] * math.cos(a), sp["skirt"] * 0.85 * math.sin(a), 0.012 * math.sin(10 * a)))
                    for a in np.linspace(0, 2 * math.pi, 40)]
            k.tube("Ruffle", ring, [1] * 40, 0.02, cloth(kind + "_Ruffle", "#FFFFFF"))
        elif prop == "socks":
            sm2 = cloth(kind + "_Sock", "#FFFFFF")
            for (kindl, A_, B_, C_, r) in limbs:
                if kindl == "leg":
                    k.ball("Sock", sm2, Matrix.Translation(C_ + Vector((0, 0, 0.05))) @ Matrix.Diagonal((r * 1.08, r * 1.08, 0.05, 1)))
                    k.tube("ShoeStrap", [C_ + Vector((-r * 1.2, -0.03, 0.035)), C_ + Vector((0, -0.07, 0.045)),
                                         C_ + Vector((r * 1.2, -0.03, 0.035))], [1, 1, 1], 0.009, plastic(kind + "_Strap", sp["shoes"]))
    return k.finish(loc, rot_z, scale, dict(neck=neck.z, head=tuple(H), limbs=[(l[0], tuple(l[1]), tuple(l[2]), tuple(l[3]))
                                                                              for l in limbs]))


ORDER = ["baby", "boy", "girl"]
