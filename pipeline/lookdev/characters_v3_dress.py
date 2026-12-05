"""
Characters v3, part 2: face details, hair, clothes, props, rig + pose - matched to the
the project's character reference sheets (girl 5y, boy 3y, baby 1y; private, not in the repo).

Clothes are cut from the body's own surface (offset + thickness), so they follow the anatomy.
Hair: glossy spiral curl clumps (boy, baby) or a hair layer with bangs and wavy pigtails (girl).
Rig: skeleton fitted to landmarks measured on the base mesh, automatic skin weights,
clothes get weights transferred from the body; poses follow the reference sheets.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import characters_v3 as C3
import elephant as E
import lib
from animals_v2 import Kit, eye_mat, fur
from humans import cloth, hair_mat, lashes, plastic, skin
from lib import MeshBuilder, PREFIX, link, mat, path_tube_template

ss = C3.ss
LOOK = {
    "girl": dict(skin="#F6CDB0", hair=("#4A2814", "#7A4A28"), iris=("#2A1406", "#8A5220", "#D8984A"),
                 mouth=(0.050, 0.020, 0.032), lash=0.0042, brow=("#5A3218", 0.0034)),
    "boy": dict(skin="#F4C7A6", hair=("#4A2410", "#7A4422"), iris=("#2A1406", "#8C5422", "#DA9C4C"),
                mouth=(0.052, 0.022, 0.034), lash=0.0028, brow=("#5A3014", 0.0045)),
    "baby": dict(skin="#F7CFB4", hair=("#3A1C0C", "#64381E"), iris=("#241206", "#7A4A1C", "#C88A44"),
                 mouth=None, lash=0.0030, brow=("#4A2812", 0.0035)),
}


# ---------------------------------------------------------------------------
# landmarks measured on the ADULT normalised base (then warped into the child)
# ---------------------------------------------------------------------------
def adult_joints(P, neck):
    def mean_in(mask):
        return P[mask].mean(0) if mask.any() else None
    z, x = P[:, 2], P[:, 0]
    J = {}
    J["pelvis"] = np.array([0, P[(z > 0.48) & (z < 0.52) & (np.abs(x) < 0.05)][:, 1].mean(), 0.50])
    J["chest"] = np.array([0, P[(z > 0.69) & (z < 0.71) & (np.abs(x) < 0.05)][:, 1].mean(), 0.70])
    J["neck"] = np.array([0, P[(z > neck - 0.01) & (z < neck + 0.01) & (np.abs(x) < 0.04)][:, 1].mean(), neck])
    J["head_top"] = np.array([0, J["neck"][1], P[:, 2].max()])
    for s, side in ((1, "L"), (-1, "R")):
        leg = (x * s > 0.004)
        for nm, zz in (("hip", 0.46), ("knee", 0.27), ("ankle", 0.05)):
            J[f"{nm}.{side}"] = mean_in(leg & (z > zz - 0.012) & (z < zz + 0.012))
        foot = P[leg & (z < 0.03)]
        J[f"toe.{side}"] = foot[np.argmin(foot[:, 1])] if C3_FACE[0] < 0 else foot[np.argmax(foot[:, 1])]
        arm = (x * s > 0.085) & (z > 0.40) & (z < 0.79)
        for nm, z0, z1 in (("shoulder", 0.735, 0.765), ("elbow", 0.605, 0.625), ("wrist", 0.475, 0.49),
                           ("fingers", 0.40, 0.425)):
            J[f"{nm}.{side}"] = mean_in(arm & (z > z0) & (z < z1))
    return J


C3_FACE = [-1]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def vertex_normals(me, Q):
    t = me.copy()
    t.vertices.foreach_set("co", Q.astype(np.float32).ravel())
    t.update()
    N = np.empty(len(Q) * 3, np.float32)
    t.vertex_normals.foreach_get("vector", N)
    bpy.data.meshes.remove(t)
    return N.reshape(-1, 3)


def shell(coll, name, body_me, Q, N, vmask, offset, m, thick=0.004, subd=True, inflate=None):
    """Clothing layer: faces of the body whose verts are all in vmask, pushed out along normals."""
    faces = [list(p.vertices) for p in body_me.polygons if all(vmask[i] for i in p.vertices)]
    used = sorted({i for f in faces for i in f})
    remap = {v: i for i, v in enumerate(used)}
    off = np.full(len(Q), offset) if np.isscalar(offset) else offset
    if inflate is not None:
        off = off + inflate
    V = Q[used] + N[used] * off[used][:, None]
    me = bpy.data.meshes.new(PREFIX + name)
    me.from_pydata(V.tolist(), [], [[remap[i] for i in f] for f in faces])
    me.update()
    me.shade_smooth()
    me.materials.append(m)
    ob = link(bpy.data.objects.new(PREFIX + name, me), coll)
    so = ob.modifiers.new("thick", "SOLIDIFY")
    so.thickness, so.offset = thick, 1.0
    if subd:
        ob.modifiers.new("subd", "SUBSURF").levels = 1
    return ob, np.array(used)


def boundary_loops(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    edges = [e for e in bm.edges if e.is_boundary]
    seen, loops = set(), []
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v.index, []).append(e.other_vert(v).index)
    co = {v.index: Vector(v.co) for v in bm.verts}
    for start in adj:
        if start in seen:
            continue
        loop, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) > 6:
            loops.append([co[i] for i in loop] + [co[loop[0]]])
    bm.free()
    return loops


def trim(coll, name, ob, m, r=0.006, keep=lambda pts: True):
    for i, pts in enumerate(boundary_loops(ob)):
        if keep(pts):
            mb = MeshBuilder()
            mb.add(path_tube_template(np.array([tuple(p) for p in pts]), np.full(len(pts), r), seg=8), np.eye(4), 0)
            mb.build(f"{name}_{i}", coll, [m])


def daisy(coll, name, loc, nrm, size, petal_m, mid_m):
    import environments as ENV
    tb = ENV.daisy_template(petals=10, petal_len=0.6)
    tpl, mi = tb.template(), np.array(tb.mi)
    M = np.array(Matrix.Translation(loc) @ Vector(nrm).to_track_quat("Z", "Y").to_matrix().to_4x4() @
                 Matrix.Diagonal((size, size, size, 1)))
    mb = MeshBuilder()
    mb.add(tpl, M, 0)
    mb.mi[-len(mi):] = mi.tolist()
    mb.build(name, coll, [petal_m, mid_m])


# ---------------------------------------------------------------------------
# main: dress a body built by characters_v3.build_body
# ---------------------------------------------------------------------------
def dress(coll, kind, r):
    lk = LOOK[kind]
    body, P, Q, warpk = r["body"], r["P"], r["Q"], r["warpk"]
    face = r["face_dir"]
    C3_FACE[0] = face
    me = body.data
    z, x, y = P[:, 2], P[:, 0], P[:, 1]
    neck = r["neck_adult"]
    eye_adult = np.mean([e[2] for e in r["lm"]["eyes"]])
    hcy = P[z > neck + 0.02][:, 1].mean()
    k = Kit(coll, kind)
    body.modifiers.remove(body.modifiers["subd"])
    k.set_body(body)
    N = vertex_normals(me, Q)
    H = Vector(warpk(np.array([0, hcy, (neck + P[:, 2].max()) / 2]))[0])
    # ---------------- face ----------------
    ecs = [Vector(c) for c in r["eye_centers"]]
    cheeks = [k.hit(ec + Vector((0, 0, -0.03)), (0.45 * (1 if ec.x > 0 else -1), face * 1.0, -0.25))[0] for ec in ecs]
    skm = skin(f"{kind}_SkinV3", lk["skin"], cheeks)
    me.materials.clear()
    me.materials.append(skm)
    em = eye_mat(f"{kind}_EyeV3", lk["iris"], 0.44, (0.5, 0.5), rough=0.06, coat=1.0)
    shine = mat(f"{kind}_ShineV3", "#FFFFFF", emit=3.0)
    lash_m = mat(f"{kind}_LashV3", "#1A0E08", rough=0.5)
    brow_m = mat(f"{kind}_BrowV3", lk["brow"][0], rough=0.6)
    for eo in r["eyes"]:
        V = np.array([v.co[:] for v in eo.data.vertices])
        c = V.mean(0)
        Re = float(np.ptp(V[:, 2]) / 2)
        old = eo.data
        eo.data = E._sphere_mesh("EyeV3", em, 64, 32)
        if old.users == 0:
            bpy.data.meshes.remove(old)
        for m_ in list(eo.modifiers):
            eo.modifiers.remove(m_)
        c = c + np.array([0, face * Re * 0.22, 0])                     # pop forward out of the socket
        eo.matrix_world = Matrix.Translation(c) @ E._align(Vector((0, face, 0))) @ Matrix.Diagonal((Re, Re, Re * 1.06, 1))
        cv = Vector(c)
        for d, rad in (((-0.30, face * 0.88, 0.30), 0.15), ((0.24, face * 0.94, -0.20), 0.07)):
            dv = Vector(d).normalized()
            k.ball("EyeShine", shine, Matrix.Translation(cv + dv * Re * 1.01) @ E._align(-dv, axis="Z") @
                   Matrix.Diagonal((Re * rad, Re * rad * 1.1, Re * rad * 0.2, 1)), 16, 8)
        side = 1 if cv.x > 0 else -1
        lashes(k, cv, E._align(Vector((0, face, 0))), Re, (1.0, 1.0, 1.0), lash_m, side)
        if lk["lash"] > 0.0035:                                 # long top lashes for the girl
            for j, a in enumerate(np.linspace(0.35, 1.0, 4)):
                base = cv + Vector((side * Re * 0.75 * a, face * Re * 0.55, Re * 0.72 * (1.15 - 0.4 * a)))
                k.tube("LashLong", [base, base + Vector((side * 0.004, face * 0.004, 0.006)),
                                    base + Vector((side * 0.010, face * 0.002, 0.009))], [1, 0.6, 0.1], 0.0018, lash_m)
        pts = []
        for a in np.linspace(-1, 1, 6):
            o = cv + Vector((a * Re * 1.1, 0, Re * (2.05 + 0.25 * (1 - a * a)) - 0.08 * Re * side * a))   # soft happy arch
            p, n = k.hit(o, (0, face, 0.15))
            pts.append(p + n * 0.0025)
        k.tube("Brow", pts, [0.35, 0.8, 1, 1, 0.75, 0.3], lk["brow"][1] * 0.75, brow_m)
    # ---------------- regions on the adult base ----------------
    arm = (np.abs(x) > 0.085) & (z > 0.40) & (z < 0.795)
    torso = ~arm & (z > 0.46) & (z < neck + 0.004)
    legs = ~arm & (z < 0.47)
    headR = z > neck + 0.012
    hair_r = headR & ((z > eye_adult + 0.026) | (face * (y - hcy) < -0.004)) & ~((np.abs(x) > 0.066) & (z < eye_adult + 0.02))
    # ---------------- outfits ----------------
    if kind == "girl":
        pink = cloth("girl_DressV3", "#F2559A", None, None)
        bod, _ = shell(coll, "girl_Bodice", me, Q, N, torso & (z > 0.53) | (arm & (z > 0.70)), 0.006, pink,
                       inflate=np.where(arm & (z > 0.70), 0.009, 0.0))
        trim(coll, "girl_SleeveTrim", bod, cloth("girl_Trim", "#FFC2DA"), 0.0045,
             keep=lambda pts: abs(pts[0].x) > 0.06)
        wz = float(warpk(np.array([0, hcy, 0.53]))[0][2])
        hz = float(warpk(np.array([0, hcy, 0.30]))[0][2])
        ring = Q[(np.abs(Q[:, 2] - wz) < 0.01) & torso]
        rw = max(np.abs(ring[:, 0]).max(), 0.06) + 0.012
        cy = ring[:, 1].mean()
        rows, cols = 14, 72
        V, F = [], []
        for i in range(rows):
            t = i / (rows - 1)
            zz = wz + (hz - wz) * t
            rr = rw * (1 + 1.25 * t ** 0.8)
            for j in range(cols):
                a = 2 * math.pi * j / cols
                g = 1 + 0.05 * t * math.sin(a * 12)
                V.append((rr * g * math.cos(a), cy + rr * 0.85 * g * math.sin(a), zz))
        for i in range(rows - 1):
            for j in range(cols):
                a0, a1 = i * cols + j, i * cols + (j + 1) % cols
                F.append((a0, a1, a1 + cols, a0 + cols))
        sm = bpy.data.meshes.new(PREFIX + "girl_SkirtMesh")
        sm.from_pydata(V, [], F)
        sm.update()
        sm.shade_smooth()
        band = cloth("girl_HemBand", "#FFA6C8")
        sm.materials.append(pink)
        sm.materials.append(band)
        for pi, poly in enumerate(sm.polygons):
            poly.material_index = 1 if pi >= (rows - 3) * cols else 0
        sk = link(bpy.data.objects.new(PREFIX + "girl_Skirt", sm), coll)
        sk.modifiers.new("t", "SOLIDIFY").thickness = 0.004
        sk.modifiers.new("s", "SUBSURF").levels = 1
        pm, mm = mat("girl_DaisyPetal", "#FFFFFF", rough=0.5, sheen=0.4), mat("girl_DaisyMid", "#FFC21A", rough=0.5)
        for j in range(11):
            a = 2 * math.pi * (j + 0.5) / 11
            t = 0.72
            rr = rw * (1 + 1.25 * t ** 0.8) * 1.012
            loc = Vector((rr * math.cos(a), cy + rr * 0.85 * math.sin(a), wz + (hz - wz) * t))
            daisy(coll, f"girl_Daisy{j}", loc, Vector((math.cos(a), 0.85 * math.sin(a), -0.35)).normalized(), 0.028, pm, mm)
        wc = cloth("girl_Collar", "#FFFFFF")
        nk = Vector(warpk(r_neck := np.array([0, hcy, neck - 0.006]))[0])
        for sgn in (-1, 1):
            p, n = k.hit(nk + Vector((0.025 * sgn, 0, -0.018)), (0.35 * sgn, face, 0.15))
            k.ball("Collar", wc, Matrix.Translation(p + n * 0.008) @ E._align(-n) @ Matrix.Diagonal((0.034, 0.007, 0.026, 1)))
        p, n = k.hit(Vector((0, cy, wz + 0.02)), (0, -face, 0))
        bowm = cloth("girl_BackBow", "#F2559A")
        for sgn in (-1, 1):
            k.ball("BackBow", bowm, Matrix.Translation(p + n * 0.02 + Vector((0.045 * sgn, 0, 0.01))) @
                   Matrix.Diagonal((0.045, 0.015, 0.03, 1)))
        k.ball("BackBowKnot", bowm, Matrix.Translation(p + n * 0.025) @ Matrix.Diagonal((0.016, 0.014, 0.016, 1)))
        sock = cloth("girl_Sock", "#FFFFFF")
        sk_o, _ = shell(coll, "girl_Socks", me, Q, N, legs & (z < 0.085), 0.004, sock)
        trim(coll, "girl_SockFrill", sk_o, sock, 0.008, keep=lambda pts: np.mean([pp.z for pp in pts]) > 0.03)
        shoe_m = lib.gradient_mat("girl_Shoe", [(0, "#FFFFFF"), (0.12, "#FFFFFF"), (0.14, "#FF5FA0"), (1, "#FF5FA0")],
                                  axis="Z", lo=0.0, hi=0.10, rough=0.4)
        shell(coll, "girl_Shoes", me, Q, N, legs & (z < 0.05), 0.008, shoe_m)
    elif kind == "boy":
        tee = cloth("boy_TeeV3", "#FFD21F")
        shell(coll, "boy_Tee", me, Q, N, torso & (z > 0.5) | (arm & (z > 0.68)), 0.005, tee,
              inflate=np.where(arm & (z > 0.68), 0.004, 0.0))
        denim = cloth("boy_Denim", "#3E78D0", "stripes", "#4A86E0", scale=90)
        front = face * (y - P[:, 1].mean()) > -0.002
        ov_mask = (legs & (z > 0.13)) | (torso & (z < 0.56)) | (torso & (z < 0.66) & front)
        ov, _ = shell(coll, "boy_Overalls", me, Q, N, ov_mask, 0.011, denim)
        trim(coll, "boy_Cuffs", ov, denim, 0.012, keep=lambda pts: np.mean([pp.z for pp in pts]) < 0.3)
        nk = Vector(warpk(np.array([0, hcy, neck - 0.04]))[0])
        bib_top = float(warpk(np.array([0, hcy, 0.66]))[0][2])
        btn = plastic("boy_Button", "#E0A43A")
        for sgn in (-1, 1):
            fp, fn = k.hit(Vector((0.04 * sgn, 0, bib_top - 0.005)), (0.2 * sgn, face, 0))
            bp, bn = k.hit(Vector((0.03 * sgn, 0, bib_top + 0.01)), (0.1 * sgn, -face, 0))
            sh_in = Vector(warpk(np.array([0.06 * sgn, hcy, 0.765]))[0])
            sp_, sn_, _, _ = k.bvh.find_nearest(sh_in + Vector((0, 0, 0.04)))     # top of the shoulder
            k.tube("Strap", [fp + fn * 0.013, sp_ + sn_ * 0.012, bp + bn * 0.013 + Vector((-0.02 * sgn, 0, -0.04))],
                   [1, 1, 1], 0.009, denim)
            k.ball("Button", btn, Matrix.Translation(fp + fn * 0.022) @ E._align(-fn) @ Matrix.Diagonal((0.011, 0.005, 0.011, 1)))
        pp_, pn_ = k.hit(Vector((0, 0, bib_top - 0.05)), (0, face, 0))
        bear = fur("boy_PatchBear", "#C28A50", bump=0.02)
        k.ball("PatchHead", bear, Matrix.Translation(pp_ + pn_ * 0.014) @ E._align(-pn_) @ Matrix.Diagonal((0.024, 0.004, 0.022, 1)))
        for sgn in (-1, 1):
            k.ball("PatchEar", bear, Matrix.Translation(pp_ + pn_ * 0.013 + Vector((0.018 * sgn, 0, 0.018))) @
                   E._align(-pn_) @ Matrix.Diagonal((0.009, 0.004, 0.009, 1)))
        shoe = lib.gradient_mat("boy_Shoe", [(0, "#FFFFFF"), (0.14, "#FFFFFF"), (0.16, "#2F5FD0"), (0.6, "#2F5FD0"),
                                             (0.62, "#FFD21F"), (1, "#2F5FD0")], axis="Z", lo=0, hi=0.09, rough=0.45)
        shell(coll, "boy_Shoes", me, Q, N, legs & (z < 0.055), 0.009, shoe)
    else:   # baby romper with clouds, yellow trims, bear patch; bare feet
        romper = cloth("baby_Romper", "#7DAAF0")
        rnt = romper.node_tree
        b = lib.bsdf_of(romper)
        nz = lib.node(rnt, "ShaderNodeTexNoise", Scale=7.0, Detail=1.0)
        mr = lib.node(rnt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.62, 0.66
        rnt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        mx = lib.node(rnt, "ShaderNodeMix", data_type="RGBA")
        rnt.links.new(mr.outputs[0], mx.inputs["Factor"])
        mx.inputs[6].default_value = (*lib.srgb("#7DAAF0"), 1)
        mx.inputs[7].default_value = (1, 1, 1, 1)
        rnt.links.new(mx.outputs[2], b.inputs["Base Color"])
        rp, _ = shell(coll, "baby_Romper", me, Q, N, (torso & (z > 0.40)) | (legs & (z > 0.37)) | (arm & (z > 0.71)), 0.006,
                      romper)
        trim(coll, "baby_Trim", rp, cloth("baby_TrimY", "#FFC93A"), 0.006)
        pp_, pn_ = k.hit(Vector((0, 0, float(warpk(np.array([0, hcy, 0.64]))[0][2]))), (0, face, 0))
        bear = fur("baby_PatchBear", "#C28A50", bump=0.02)
        k.ball("PatchHead", bear, Matrix.Translation(pp_ + pn_ * 0.010) @ E._align(-pn_) @ Matrix.Diagonal((0.026, 0.004, 0.024, 1)))
        for sgn in (-1, 1):
            k.ball("PatchEar", bear, Matrix.Translation(pp_ + pn_ * 0.009 + Vector((0.02 * sgn, 0, 0.02))) @
                   E._align(-pn_) @ Matrix.Diagonal((0.009, 0.004, 0.009, 1)))
        nose = Vector(r["nose"])
        p, n = k.hit(nose + Vector((0, 0, -0.03)), (0, face, -0.1))
        R = E._align(-n)
        k.ball("PacShield", plastic("baby_Pac", "#9CC8F5"), Matrix.Translation(p + n * 0.006) @ R @ Matrix.Diagonal((0.042, 0.009, 0.032, 1)))
        ringpts = [p + n * 0.02 + R.to_3x3() @ Vector((0.016 * math.cos(a), 0, 0.016 * math.sin(a) - 0.008))
                   for a in np.linspace(0, 2 * math.pi, 16)]
        k.tube("PacRing", ringpts, [1] * 16, 0.0045, plastic("baby_PacRing", "#FFFFFF"))
    # ---------------- hair ----------------
    hm = hair_mat(f"{kind}_HairV3", lk["hair"][0], lk["hair"][1], 140 if kind == "girl" else 90, curly=(kind != "girl"))
    for n_ in hm.node_tree.nodes:
        if n_.type == "BUMP":
            n_.inputs["Strength"].default_value = 0.07                   # subtle strands, no corrugation
    lib.setin(lib.bsdf_of(hm), "Coat Weight", 0.1)
    cap, used = shell(coll, f"{kind}_HairCap", me, Q, N, hair_r, 0.004, hm, thick=0.006)
    rng = np.random.default_rng({"girl": 1, "boy": 2, "baby": 3}[kind])
    if kind in ("boy", "baby"):
        mb = MeshBuilder()
        cand = [i for i in used if rng.uniform() < (0.42 if kind == "boy" else 0.30)]
        for i in cand:
            p0, n0 = Q[i], N[i]
            u = np.cross(n0, [0, 0, 1.0])
            u = u / (np.linalg.norm(u) + 1e-9) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0])
            v = np.cross(n0, u)
            big = 1.15 if kind == "boy" else 0.9
            R0, L = rng.uniform(0.007, 0.012) * big, rng.uniform(0.012, 0.024) * big
            ph = rng.uniform(0, 2 * math.pi)
            ts = np.linspace(0, 1, 14)
            pts = [p0 + n0 * (0.003 + L * t) + (u * math.cos(ph + 4.2 * t) + v * math.sin(ph + 4.2 * t)) * R0 * (1 - 0.6 * t)
                   for t in ts]
            mb.add(path_tube_template(np.array(pts), np.linspace(0.0062, 0.0018, 14) * big, seg=7), np.eye(4), 0)
        mb.build(f"{kind}_Curls", coll, [hm])
    else:
        part = [Vector(warpk(np.array([0, hcy + face * 0.035 * t, P[:, 2].max() - 0.002]))[0]) for t in np.linspace(-1, 1, 2)]
        mb = MeshBuilder()
        for j, a in enumerate(np.linspace(-0.95, 0.95, 13)):                    # full, overlapping fringe
            o = H + Vector((a * 0.07, 0, 0.06))
            p, n = k.hit(o, (a * 0.55, face, 0.8))
            pts = [p - n * 0.002, p + n * 0.012 + Vector((a * 0.008, face * 0.010, -0.018)),
                   p + n * 0.010 + Vector((a * 0.018, face * 0.008, -0.040)), p + n * 0.006 + Vector((a * 0.026, face * 0.004, -0.052))]
            mb.add(path_tube_template(np.array([tuple(q) for q in pts]), np.array([0.016, 0.015, 0.010, 0.003]), seg=10),
                   np.eye(4), 0)
        bowm = cloth("girl_HairBow", "#F2559A", "dots", "#FFFFFF", scale=60)
        for sgn in (-1, 1):                                                      # wavy pigtails
            p, n = k.hit(H + Vector((0, 0, 0.05)), (0.75 * sgn, -face * 0.15, 0.55))
            root = p + n * 0.01
            for strand in range(9):                                              # full, wavy, curling ends
                ph = strand * 0.7
                spread = Vector((0.012 * math.cos(ph * 2), 0.012 * math.sin(ph * 2), 0))
                pts = []
                for t in np.linspace(0, 1, 14):
                    pts.append(root + spread * (1 + 2.5 * t) + Vector((sgn * (0.04 + 0.11 * t ** 0.8), -face * 0.015 * t,
                                                                         0.03 - 0.19 * t ** 1.25))
                               + Vector((sgn * 0.018 * math.sin(ph + t * 10), 0.01 * math.cos(ph + t * 8), 0)))
                mb.add(path_tube_template(np.array([tuple(q) for q in pts]), np.linspace(0.024, 0.005, 14), seg=8), np.eye(4), 0)
            for lobe in (-1, 1):
                k.ball("HairBow", bowm, Matrix.Translation(root + Vector((0, -face * 0.008, 0.02 * lobe))) @
                       Matrix.Rotation(0.45 * lobe, 4, "Y") @ Matrix.Diagonal((0.026, 0.014, 0.036, 1)))
            k.ball("HairBowKnot", bowm, Matrix.Translation(root + Vector((0, -face * 0.012, 0))) @
                   Matrix.Diagonal((0.012, 0.012, 0.012, 1)))
        mb.build("girl_HairStrands", coll, [hm])
    # ---------------- smile: cut LAST (it renumbers vertices) ----------------
    if lk["mouth"]:
        mw, mh, md = lk["mouth"]
        nose = Vector(r["nose"])
        mo = nose + Vector((0, 0, -0.045 * (r["height"] / 1.0) * 1.0))
        k.mouth(mo + Vector((0, -face * 0.04, 0)), (0, face, -0.15), (mw, md, mh), mat(f"{kind}_MouthV3", "#6A1E2C", rough=0.5),
                mat(f"{kind}_TongueV3", "#FF7A90", sss=0.2), shape=lambda xx, zz: min(zz, 0.25 - 0.7 * xx * xx), depth=0.008)
        p, n = k.hit(mo + Vector((0, -face * 0.04, 0.006)), (0, face, -0.05))
        k.ball("Teeth", mat(f"{kind}_TeethV3", "#FFFFFF", rough=0.3), Matrix.Translation(p - n * 0.006) @ E._align(-n) @
               Matrix.Diagonal((mw * 0.62, 0.006, mh * 0.30, 1)))
    body.modifiers.new("subd", "SUBSURF").levels = 1
    body.modifiers["subd"].render_levels = 2
    return dict(kit=k, H=H, skin=skm)


# ---------------------------------------------------------------------------
# props
# ---------------------------------------------------------------------------
def teddy(coll, center, scale=1.0):
    tb = fur("TeddyV3", "#C08A52", bump=0.07, scale=160, clump=0.5, rim_amt=0.3)
    muzzle = fur("TeddyMuzzleV3", "#F0D2A8", bump=0.03)
    dark = mat("TeddyEyeV3", "#1A0E08", rough=0.2, coat=0.8)
    bow = cloth("TeddyBowV3", "#E8202A")
    k = Kit(coll, "teddy")
    c = Vector(center)
    s = scale
    for co, r, m in (((0, 0, 0), (0.07, 0.06, 0.075), tb), ((0, 0, 0.10), (0.06, 0.055, 0.055), tb),
                     ((-0.045, 0.0, 0.15), (0.022, 0.015, 0.022), tb), ((0.045, 0.0, 0.15), (0.022, 0.015, 0.022), tb),
                     ((-0.065, -0.01, 0.01), (0.026, 0.026, 0.05), tb), ((0.065, -0.01, 0.01), (0.026, 0.026, 0.05), tb),
                     ((-0.035, -0.02, -0.07), (0.03, 0.035, 0.03), tb), ((0.035, -0.02, -0.07), (0.03, 0.035, 0.03), tb),
                     ((0, -0.05, 0.09), (0.026, 0.016, 0.02), muzzle)):
        k.ball("Teddy", m, Matrix.Translation(c + Vector(co) * s) @ Matrix.Diagonal((r[0] * s, r[1] * s, r[2] * s, 1)))
    for co, r in (((0, -0.066, 0.096), 0.008), ((-0.022, -0.05, 0.115), 0.0065), ((0.022, -0.05, 0.115), 0.0065)):
        k.ball("TeddyFace", dark, Matrix.Translation(c + Vector(co) * s) @ Matrix.Diagonal((r * s, r * s * 0.7, r * s, 1)), 12, 6)
    for sgn in (-1, 1):
        k.ball("TeddyBow", bow, Matrix.Translation(c + Vector((0.025 * sgn, -0.05, 0.055)) * s) @
               Matrix.Diagonal((0.024 * s, 0.01 * s, 0.015 * s, 1)))
    return k


def toy_car(coll, center, scale=1.0):
    k = Kit(coll, "car")
    c, s = Vector(center), scale
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    me = bpy.data.meshes.new(PREFIX + "ToyCarBodyV3")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(plastic("ToyCarRedV3", "#E8242A"))
    ob = link(bpy.data.objects.new(PREFIX + "ToyCarBodyV3", me), coll)
    ob.matrix_world = Matrix.Translation(c) @ Matrix.Diagonal((0.17 * s, 0.10 * s, 0.065 * s, 1))
    bv = ob.modifiers.new("bevel", "BEVEL")
    bv.width, bv.segments, bv.limit_method = 0.3, 5, "NONE"
    ob.modifiers.new("sub", "SUBSURF").levels = 2
    k.ball("Cabin", plastic("ToyCarRedV3b", "#E8242A"), Matrix.Translation(c + Vector((0.01, 0, 0.055)) * s) @
           Matrix.Diagonal((0.062 * s, 0.048 * s, 0.045 * s, 1)))
    glass = mat("ToyCarGlassV3", "#9FDCFF", rough=0.05, coat=1.0)
    for dy in (-1, 1):
        k.ball("Window", glass, Matrix.Translation(c + Vector((0.01, 0.047 * dy, 0.06)) * s) @
               Matrix.Diagonal((0.042 * s, 0.006 * s, 0.026 * s, 1)))
    tire, hub = plastic("ToyCarTireV3", "#222222"), plastic("ToyCarHubV3", "#FFD21F")
    for sx in (-1, 1):
        for sy in (-1, 1):
            wc = c + Vector((0.058 * sx, 0.05 * sy, -0.032)) * s
            k.ball("Wheel", tire, Matrix.Translation(wc) @ Matrix.Diagonal((0.03 * s, 0.017 * s, 0.03 * s, 1)))
            k.ball("Hub", hub, Matrix.Translation(wc + Vector((0, 0.014 * sy * s, 0))) @ Matrix.Diagonal((0.013 * s, 0.005 * s, 0.013 * s, 1)), 12, 6)
    white, black = mat("ToyCarEyeW", "#FFFFFF", rough=0.2), mat("ToyCarEyeB", "#111111", rough=0.2)
    for sgn in (-1, 1):                                      # friendly face on the front
        e = c + Vector((-0.088, 0.024 * sgn, 0.02)) * s
        k.ball("CarEye", white, Matrix.Translation(e) @ Matrix.Diagonal((0.006 * s, 0.017 * s, 0.017 * s, 1)))
        k.ball("CarPupil", black, Matrix.Translation(e + Vector((-0.004, 0, -0.002)) * s) @ Matrix.Diagonal((0.004 * s, 0.009 * s, 0.009 * s, 1)))
    k.tube("CarSmile", [c + Vector((-0.087, -0.025, -0.012)) * s, c + Vector((-0.09, 0, -0.022)) * s,
                         c + Vector((-0.087, 0.025, -0.012)) * s], [1, 1, 1], 0.003 * s, black)
    return k
