"""
Three jungle environments for the look-development previews.

A  premium colourful preschool cartoon   - sunny meadow clearing
B  cinematic magical jungle              - golden-hour lotus pond, god rays
C  cute colourful 3D toy world           - toy diorama island in a studio

Everything is procedural and organic (shaped leaves, fronds, petals, grass,
clay blobs). Dense detail is merged into a few meshes for an 8 GB M1.
Each builder returns a dict describing camera / elephant placement.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import lib
from lib import (MeshBuilder, PREFIX, ROOT, T, add_fog, attr_color_mat, blade_template,
                 collection, cyl_template, displaced_blob, fib_sphere, gradient_mat,
                 grid_faces, leaf_mat, leaf_template, light, link, look_matrix, mat,
                 mats_from, metaball_mesh, path_tube_template, sphere_template, srgb, tint_var)

HDRI = ROOT / "assets" / "thirdparty" / "polyhaven" / "hdri"


def R():
    return lib.rng


def smooth(a, b, v):
    x = np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ==========================================================================
# plant / prop templates
# ==========================================================================
def frond_template(length=1.0, pairs=14, leaflet=0.22, leaflet_w=0.28, droop=0.45,
                   kind="oval", angle=58, rachis_r=0.008):
    mb = MeshBuilder()
    ts = np.linspace(0, 1, 24)
    P = np.c_[ts * length, np.zeros_like(ts), -droop * ts ** 2 * length]
    rach = path_tube_template(P, rachis_r * (1 - 0.7 * ts) * length / 1.0 + 0.002, seg=5, caps=False)
    mb.add(rach, np.eye(4), 0)
    lt = leaf_template(kind, length=1.0, width=leaflet_w, fold=0.25, droop=0.12, nu=5, nv=8)
    for i, t in enumerate(np.linspace(0.12, 0.97, pairs)):
        pos = np.array([t * length, 0, -droop * t * t * length])
        tang = np.array([1, 0, -2 * droop * t])
        tang /= np.linalg.norm(tang)
        size = leaflet * length * (1 - 0.65 * t ** 1.5)
        for side in (-1, 1):
            a = math.radians(angle)
            d = tang * math.cos(a) + np.array([0, side, 0]) * math.sin(a) + np.array([0, 0, -0.15])
            mb.add(lt, look_matrix(pos, d, scale=size), 0)
    tip = look_matrix((length, 0, -droop * length), (1, 0, -2 * droop), scale=leaflet * length * 0.4)
    mb.add(lt, tip, 0)
    return mb.template()


def leaf_ball(mb, center, radius, n, tpl, mat_index, size=0.25, tint_amt=0.15, squash=0.85,
              open_bottom=True):
    pts = fib_sphere(n)
    if open_bottom:
        pts = pts[pts[:, 2] > -0.45]
    for p in pts:
        jitter = R().normal(0, 0.18, 3)
        d = p + jitter
        loc = np.array(center) + p * radius * np.array([1, 1, squash]) * R().uniform(0.85, 1.02)
        out = d + np.array([0, 0, 0.35])
        mb.add(tpl, look_matrix(loc - out * size * 0.35, out, scale=size * R().uniform(0.75, 1.2),
                                roll=R().uniform(-0.6, 0.6)), mat_index, tint_var(tint_amt, 0.08))


def hibiscus_template():
    mb = MeshBuilder()
    pet = leaf_template("petal", length=1.0, width=0.62, fold=-0.15, droop=-0.25, nu=9, nv=10,
                        wave=0.05)
    for k in range(5):
        a = 2 * math.pi * k / 5
        d = (math.cos(a), math.sin(a), 0.55)
        mb.add(pet, look_matrix((0, 0, 0), d, scale=0.11, roll=0.3), 0)
    st = path_tube_template([(0, 0, 0), (0, 0.01, 0.07), (0.01, 0.02, 0.13)], [0.006, 0.005, 0.004],
                            seg=6)
    mb.add(st, np.eye(4), 1)
    s = sphere_template(8, 4)
    for k in range(6):
        a = 2 * math.pi * k / 6
        mb.add(s, lib.mat4((0.01 + 0.012 * math.cos(a), 0.02 + 0.012 * math.sin(a), 0.135), scale=0.008), 2)
    return mb.template(), mb


def daisy_template(petals=12, petal_len=0.06):
    mb = MeshBuilder()
    pet = leaf_template("oval", length=1.0, width=0.22, fold=0.1, droop=0.05, nu=5, nv=6)
    for k in range(petals):
        a = 2 * math.pi * k / petals
        mb.add(pet, look_matrix((0, 0, 0), (math.cos(a), math.sin(a), 0.12), scale=petal_len), 0)
    c = sphere_template(12, 6)
    mb.add(c, lib.mat4((0, 0, 0.004), scale=(0.018, 0.018, 0.011)), 1)
    return mb


def lotus_template():
    mb = MeshBuilder()
    pet = leaf_template("oval", length=1.0, width=0.42, fold=-0.35, droop=-0.18, nu=7, nv=9)
    for ring, (n, elev, size) in enumerate(((8, 0.25, 0.16), (7, 0.9, 0.14), (5, 1.6, 0.11))):
        for k in range(n):
            a = 2 * math.pi * (k + 0.5 * ring) / n
            mb.add(pet, look_matrix((0, 0, 0.01 * ring), (math.cos(a), math.sin(a), elev),
                                    scale=size), 0)
    c = cyl_template(12, 0.035, 0.03, 0.03)
    mb.add(c, lib.mat4((0, 0, 0.03)), 1)
    return mb


def wing_template():
    """Butterfly wing (upper + lower lobe), lying in XY, pointing +X."""
    mb = MeshBuilder()
    up = leaf_template("petal", length=1.0, width=0.75, fold=0.0, droop=0.0, nu=7, nv=8)
    lo = leaf_template("petal", length=0.7, width=0.6, fold=0.0, droop=0.0, nu=7, nv=8)
    mb.add(up, look_matrix((0, 0, 0), (1, 0.45, 0), scale=1.0), 0)
    mb.add(lo, look_matrix((0, 0, 0), (0.9, -0.5, 0), scale=1.0), 0)
    return mb.template()


# ==========================================================================
# common builders
# ==========================================================================
def ground(name, coll, hfun, mats, size=(80, 80), center=(0, 10), res=(200, 200), attrs=None):
    xs = np.linspace(center[0] - size[0] / 2, center[0] + size[0] / 2, res[0])
    ys = np.linspace(center[1] - size[1] / 2, center[1] + size[1] / 2, res[1])
    X, Y = np.meshgrid(xs, ys)
    Z = hfun(X, Y)
    v = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    me = bpy.data.meshes.new(PREFIX + name)
    me.from_pydata(v.tolist(), [], grid_faces(res[0], res[1]))
    me.update()
    for an, fn in (attrs or {}).items():
        a = me.attributes.new(an, "FLOAT", "POINT")
        a.data.foreach_set("value", fn(X.ravel(), Y.ravel()).astype(np.float32))
    lay = me.uv_layers.new(name="UVMap")
    me.shade_smooth()
    for m in mats:
        me.materials.append(m)
    return link(bpy.data.objects.new(PREFIX + name, me), coll)


def path_distance(points, X, Y):
    P = np.asarray(points, float)
    d = np.full(np.shape(X), 1e9)
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / (ab @ ab), 0, 1)
        px, py = a[0] + t * ab[0], a[1] + t * ab[1]
        d = np.minimum(d, np.hypot(X - px, Y - py))
    return d


def grass_field(coll, name, hfun, n, xr, yr, keep, mat_, height=(0.1, 0.22), width=0.016,
                bend=0.25, clump_scale=0.6, tint_amt=0.18):
    xs = R().uniform(*xr, n * 2)
    ys = R().uniform(*yr, n * 2)
    ok = keep(xs, ys)
    xs, ys = xs[ok][:n], ys[ok][:n]
    N = len(xs)
    zs = hfun(xs, ys)
    clump = 0.5 + 0.5 * np.sin(xs * clump_scale * 3.1 + 1.3) * np.cos(ys * clump_scale * 2.7)
    h = R().uniform(*height, N) * (0.6 + 0.6 * clump)
    tpl = blade_template(1.0, 1.0, bend, 4)
    Ms = mats_from(np.c_[xs, ys, zs - 0.01], rz=R().uniform(0, 2 * np.pi, N),
                   rx=R().normal(0, 0.18, N), ry=R().normal(0, 0.18, N),
                   scale=np.c_[width * R().uniform(0.7, 1.3, N), h, h])
    tints = np.c_[1 + R().uniform(-0.15, 0.1, N), 1 + R().uniform(-tint_amt, tint_amt * 0.6, N),
                  1 + R().uniform(-0.2, 0.05, N)]
    mb = MeshBuilder()
    mb.add_many(tpl, Ms, 0, tints)
    return mb.build(name, coll, [mat_])


def flowers_scatter(coll, name, hfun, tpl_mb, n, xr, yr, keep, mats, scale=(0.8, 1.4),
                    stem=(0.05, 0.16), stem_mat_index=None, face_up=0.6, palette=None):
    tpl = tpl_mb.template()
    mi = np.array(tpl_mb.mi)
    xs = R().uniform(*xr, n * 3)
    ys = R().uniform(*yr, n * 3)
    ok = keep(xs, ys)
    xs, ys = xs[ok][:n], ys[ok][:n]
    mb = MeshBuilder()
    stem_tpl = path_tube_template([(0, 0, 0), (0, 0.01, 0.5), (0, 0.03, 1.0)], [0.08, 0.07, 0.06],
                                  seg=5, caps=False)
    nstem = len(mats) - 1
    for x, y in zip(xs, ys):
        z = float(hfun(np.array([x]), np.array([y]))[0])
        h = R().uniform(*stem)
        s = R().uniform(*scale)
        mb.add(stem_tpl, lib.mat4((x, y, z), (0, 0, R().uniform(0, 6.28)), (0.12 * s, 0.12 * s, h)),
               nstem, (1, 1, 1))
        rot = Matrix.Rotation(face_up + R().uniform(-0.4, 0.4), 4, "X") @ \
            Matrix.Rotation(R().uniform(0, 6.28), 4, "Z")
        M = np.array(Matrix.Translation((x, y + 0.03 * h, z + h)) @ rot @ Matrix.Diagonal((s, s, s, 1)))
        tint = palette[R().integers(len(palette))] if palette else (1, 1, 1)
        # template has its own material indices: emit per-face index groups
        _add_multi(mb, tpl, mi, M, tint)
    return mb.build(name, coll, mats)


def _add_multi(mb, tpl, mi, M, tint):
    """Add a multi-material template keeping its per-face material indices."""
    start = len(mb.mi)
    mb.add(tpl, M, 0, tint)
    mb.mi[start:] = mi.tolist()


def butterflies(coll, specs, wing_mats):
    """specs: (location, yaw, flap angle, wing length, material index)."""
    wt = wing_template()
    body = sphere_template(10, 6)
    for i, (loc, yaw, flap, s, mi) in enumerate(specs):
        mb = MeshBuilder()
        for side in (1, -1):
            M = np.array(Matrix.Rotation(0 if side > 0 else math.pi, 4, "Z") @
                         Matrix.Rotation(-flap, 4, "Y") @ Matrix.Diagonal((s, s, s, 1)))
            if side < 0:     # mirror so the wing outline matches the other side
                M = M @ np.diag([1, -1, 1, 1])
            mb.add(wt, M, 0, (1, 1, 1))
        mb.add(body, lib.mat4((0, 0, 0), scale=(0.1 * s, 0.42 * s, 0.1 * s)), 1)
        ob = mb.build(f"Butterfly_{i}", coll, [wing_mats[mi], mat(f"BugBody{i}", "#2B1A10", rough=0.5)],
                      smooth=True)
        ob.location = loc
        ob.rotation_euler = (1.2, 0, yaw)          # wing plane turned toward the camera


def canopy_tree(coll, name, base, height, crown_r, trunk_mat, crown_mat, bend=0.3, puffs=7):
    x, y, z = base
    pts = [(x, y, z - 0.2), (x + bend * 0.2, y, z + height * 0.35),
           (x + bend * 0.6, y + 0.1, z + height * 0.7), (x + bend, y, z + height)]
    P = lib.catmull(pts, 30)
    t = np.linspace(0, 1, len(P))
    trunk = path_tube_template(P, 0.32 * crown_r * 0.35 * (1.6 - 0.8 * t) * (1 + 0.6 * np.exp(-t * 12)),
                               seg=14)
    mb = MeshBuilder()
    mb.add(trunk, np.eye(4), 0)
    # flared roots
    for k in range(5):
        a = 2 * math.pi * k / 5 + R().uniform(-0.3, 0.3)
        rp = lib.catmull([(x, y, z + 0.5), (x + 0.35 * math.cos(a), y + 0.35 * math.sin(a), z + 0.12),
                          (x + 0.75 * math.cos(a), y + 0.75 * math.sin(a), z - 0.05)], 12)
        mb.add(path_tube_template(rp, np.linspace(0.16, 0.04, len(rp)) * crown_r / 1.6, seg=8), np.eye(4), 0)
    tr = mb.build(name + "_Trunk", coll, [trunk_mat])
    E = []
    top = np.array(pts[-1])
    for k in range(puffs):
        a = 2 * math.pi * k / puffs
        r = crown_r * R().uniform(0.45, 0.62)
        off = np.array([math.cos(a) * crown_r * 0.6, math.sin(a) * crown_r * 0.5, R().uniform(-0.2, 0.35) * crown_r])
        E.append(dict(co=tuple(top + off), radius=r * 1.5))
    for k in range(puffs * 2):
        d = fib_sphere(puffs * 2)[k]
        if d[2] < -0.3:
            continue
        E.append(dict(co=tuple(top + np.array([0, 0, crown_r * 0.2]) + d * crown_r * np.array([0.85, 0.75, 0.7])),
                      radius=crown_r * R().uniform(0.28, 0.4) * 1.5))
    E.append(dict(co=tuple(top + np.array([0, 0, crown_r * 0.4])), radius=crown_r * 0.75 * 1.5))
    E.append(dict(co=tuple(top + np.array([0, 0, -crown_r * 0.1])), radius=crown_r * 0.6 * 1.5))
    metaball_mesh(name + "_Crown", E, coll, resolution=crown_r * 0.06, smooth_iter=4, mats=[crown_mat])
    return tr


def palm_tree(coll, name, base, height, lean, trunk_mat, frond_mat, nut_mat, fronds=9,
              frond_len=2.2, frond_tpl=None, trunk_r=1.0):
    x, y, z = base
    lx, ly = lean
    pts = [(x, y, z - 0.1), (x + lx * 0.15, y + ly * 0.15, z + height * 0.4),
           (x + lx * 0.55, y + ly * 0.55, z + height * 0.78), (x + lx, y + ly, z + height)]
    P = lib.catmull(pts, 40)
    t = np.linspace(0, 1, len(P))
    rings = 1 + 0.10 * np.abs(np.sin(t * height * 9.0))           # segmented palm rings
    trunk = path_tube_template(P, trunk_r * (0.2 - 0.08 * t) * rings * (1 + 0.5 * np.exp(-t * 15)), seg=14)
    mb = MeshBuilder()
    mb.add(trunk, np.eye(4), 0)
    tr = mb.build(name + "_Trunk", coll, [trunk_mat])
    top = np.array(pts[-1])
    ft = frond_tpl or frond_template(1.0, pairs=20, leaflet=0.34, leaflet_w=0.16, droop=0.55,
                                     kind="banana", angle=62)
    fm = MeshBuilder()
    for k in range(fronds):
        a = 2 * math.pi * k / fronds + R().uniform(-0.2, 0.2)
        up = R().uniform(0.15, 0.55)
        d = (math.cos(a), math.sin(a), up)
        fm.add(ft, look_matrix(top, d, scale=frond_len * R().uniform(0.8, 1.1),
                               roll=R().uniform(-0.3, 0.3)), 0, tint_var(0.12, 0.05))
    nut = sphere_template(14, 8)
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.4
        fm.add(nut, lib.mat4(top + np.array([0.14 * math.cos(a), 0.14 * math.sin(a), -0.16]),
                             scale=0.12), 1)
    fm.build(name + "_Crown", coll, [frond_mat, nut_mat])
    return tr


def tropical_plant(mb, base, kind, n, size, mat_index, spread=0.8, up=(0.6, 1.4), stem_mi=None,
                   stem_r=0.015, droop=0.25):
    """Banana / alocasia clump: leaves on curved petioles from one base."""
    lt = leaf_template(kind, length=1.0, width=0.42 if kind == "banana" else 0.62, fold=0.18,
                       droop=droop, nu=9, nv=14, wave=0.03 if kind == "banana" else 0.0)
    x, y, z = base
    for k in range(n):
        a = 2 * math.pi * k / n + R().uniform(-0.3, 0.3)
        upk = R().uniform(*up)
        L = size * R().uniform(0.75, 1.1)
        stem_len = L * (0.55 if kind == "heart" else 0.25)
        s0 = np.array([x, y, z])
        s1 = s0 + np.array([math.cos(a) * spread * 0.2, math.sin(a) * spread * 0.2, stem_len * 0.7])
        s2 = s0 + np.array([math.cos(a) * spread * stem_len * 0.5, math.sin(a) * spread * stem_len * 0.5,
                            stem_len])
        if stem_mi is not None:
            P = lib.catmull([s0, s1, s2], 10)
            mb.add(path_tube_template(P, np.linspace(stem_r * 1.4, stem_r, len(P)) * size, seg=6,
                                      caps=False), np.eye(4), stem_mi)
        d = (math.cos(a) * spread, math.sin(a) * spread, upk)
        mb.add(lt, look_matrix(s2, d, scale=L, roll=R().uniform(-0.4, 0.4)), mat_index,
               tint_var(0.12, 0.06))


def light_shafts(coll, name, sun_dir, spots, strength=3.2, color="#FFCF8A"):
    """Soft sculpted god rays along the sun direction (cheap, stable for animation)."""
    shaft = mat(name + "_Mat", color, rough=1.0)
    snt = shaft.node_tree
    out = next(n for n in snt.nodes if n.type == "OUTPUT_MATERIAL")
    em = lib.node(snt, "ShaderNodeEmission", Strength=strength)
    em.inputs["Color"].default_value = (*srgb(color), 1)
    tr = lib.node(snt, "ShaderNodeBsdfTransparent")
    lw = lib.node(snt, "ShaderNodeLayerWeight", Blend=0.35)
    uv = lib.node(snt, "ShaderNodeUVMap")
    sep = lib.node(snt, "ShaderNodeSeparateXYZ")
    snt.links.new(uv.outputs["UV"], sep.inputs[0])
    along = lib.node(snt, "ShaderNodeMapRange")
    along.inputs["From Min"].default_value, along.inputs["From Max"].default_value = 0.0, 1.0
    along.inputs["To Min"].default_value, along.inputs["To Max"].default_value = 0.05, 0.55
    snt.links.new(sep.outputs["Y"], along.inputs["Value"])
    face = lib.node(snt, "ShaderNodeMath", operation="SUBTRACT")
    face.inputs[0].default_value = 1.0
    snt.links.new(lw.outputs["Facing"], face.inputs[1])
    f2 = lib.node(snt, "ShaderNodeMath", operation="POWER")
    f2.inputs[1].default_value = 2.5
    snt.links.new(face.outputs[0], f2.inputs[0])
    fac = lib.node(snt, "ShaderNodeMath", operation="MULTIPLY")
    snt.links.new(f2.outputs[0], fac.inputs[0])
    snt.links.new(along.outputs[0], fac.inputs[1])
    mix = lib.node(snt, "ShaderNodeMixShader")
    snt.links.new(fac.outputs[0], mix.inputs[0])
    snt.links.new(tr.outputs[0], mix.inputs[1])
    snt.links.new(em.outputs[0], mix.inputs[2])
    snt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(shaft, "surface_render_method"):
        shaft.surface_render_method = "BLENDED"
    shaft.use_backface_culling = True
    mbS = MeshBuilder()
    sun_dir = np.array(sun_dir, float)
    for (x, y, r) in spots:
        ground_p = np.array([x, y, 0.0])
        top_p = ground_p - sun_dir * (7.0 / -sun_dir[2])
        P = np.linspace(top_p, ground_p, 12)
        tube = path_tube_template(P, np.linspace(r * 0.6, r * 1.5, 12), seg=16, caps=False)
        tube["uv"][:, 1] = 1 - tube["uv"][:, 1]         # bright at the top
        mbS.add(tube, np.eye(4), 0)
    rays = mbS.build(name, coll, [shaft])
    rays.visible_shadow = False
    return rays


def clouds(coll, specs, cmat):
    for i, (loc, size) in enumerate(specs):
        E = []
        for k in range(7):
            E.append(dict(co=(loc[0] + (k - 3) * size * 0.42 + R().uniform(-0.2, 0.2) * size,
                              loc[1] + R().uniform(-0.3, 0.3) * size,
                              loc[2] + (0.55 - abs(k - 3) * 0.16) * size * R().uniform(0.8, 1.2)),
                          radius=size * (0.9 - abs(k - 3) * 0.12) * 1.5))
        for k in range(4):
            E.append(dict(type="ELLIPSOID", co=(loc[0] + (k - 1.5) * size * 0.6, loc[1], loc[2] - size * 0.25),
                          radius=size * 0.75, size=(1.4, 1, 0.5)))
        metaball_mesh(f"Cloud_{i}", E, coll, resolution=size * 0.08, smooth_iter=3, mats=[cmat])


# ==========================================================================
# STYLE A - premium colourful preschool cartoon
# ==========================================================================
def build_A(sc, coll):
    lib.seed(101)
    path = [(-3.2, -9), (-1.9, -4.5), (-1.25, -1.4), (-0.6, 1.6), (0.5, 4.8), (1.6, 8.5), (2.2, 13)]

    def h(X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        z = 0.05 * np.sin(0.6 * X + 0.3) * np.cos(0.5 * Y)
        z += 3.2 * smooth(11, 28, Y) * (0.65 + 0.35 * np.sin(0.16 * X + 0.4))
        z += 1.1 * smooth(6.5, 13, np.abs(X)) * smooth(-3, 6, Y)
        return z

    pathmask = lambda X, Y: 1 - smooth(0.32, 0.55, path_distance(path, X, Y))
    gm = gradient_mat("A_Ground", [(0, "#3E9A1C"), (0.5, "#5CC22A"), (1, "#8BDB3A")], axis="Z",
                      lo=-0.2, hi=2.5, noise_mix=0.35, noise_scale=0.8, rough=0.8, sheen=0.3)
    nt = gm.node_tree
    b = lib.bsdf_of(gm)
    at = lib.node(nt, "ShaderNodeAttribute", attribute_name="path")
    mx = lib.node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(at.outputs["Fac"], mx.inputs["Factor"])
    nt.links.new(b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
    mx.inputs[7].default_value = (*srgb("#F2C98A"), 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    add_fog(gm, "#BFE6F7", 22, 75, 0.55)
    ground("A_Ground", coll, h, [gm], size=(90, 70), center=(0, 20), res=(240, 200),
           attrs={"path": pathmask})

    def keep(X, Y):
        d = path_distance(path, X, Y)
        return (d > 0.45) & ~((np.abs(X) < 0.55) & (np.abs(Y) < 0.75))

    grass_m = attr_color_mat("A_Grass", [(0, "#2F8A12"), (0.6, "#63C92C"), (1, "#B6EE58")],
                             rough=0.6, sheen=0.4, translucent=0.1)
    add_fog(grass_m, "#BFE6F7", 22, 75, 0.55)
    grass_field(coll, "A_Grass", h, 60000, (-8, 8), (-6.5, 9), keep, grass_m,
                height=(0.07, 0.17), width=0.014, bend=0.3)

    # flowers
    pet_m = attr_color_mat("A_DaisyPetal", [(0, "#FFFFFF"), (1, "#FFFFFF")], rough=0.45, sheen=0.3)
    mid_m = mat("A_DaisyMid", "#FFC21A", rough=0.5, bump=(60, 0.3))
    stem_m = mat("A_Stem", "#3C9E1E", rough=0.6)
    pal = [srgb("#FFFFFF"), srgb("#FF4FA3"), srgb("#9A6BFF"), srgb("#FFD21F"), srgb("#FF7A2E"),
           srgb("#3FB8FF")]
    flowers_scatter(coll, "A_Daisies", h, daisy_template(), 260, (-6.5, 6.5), (-5.5, 7), keep,
                    [pet_m, mid_m, stem_m], scale=(1.1, 1.9), stem=(0.08, 0.2), palette=pal,
                    face_up=0.55)
    hib_tpl, hib_mb = hibiscus_template()
    hib_pet = attr_color_mat("A_Hibiscus", [(0, "#B5003D"), (0.35, "#FF2E6E"), (1, "#FF8FB0")],
                             rough=0.4, sheen=0.4, translucent=0.2)
    hib_st = mat("A_HibStamen", "#FFE15A", rough=0.4)
    hib_pal = [(1, 1, 1), srgb("#FFB347"), (1, 0.75, 0.25), (1, 1, 1)]

    # leafy bushes with hibiscus blooms
    leaf_cols = [(0, "#1F7A1A"), (0.5, "#3FAE2A"), (1, "#8EE05A")]
    bush_m = leaf_mat("A_BushLeaf", leaf_cols, rough=0.45, sheen=0.25)
    add_fog(bush_m, "#BFE6F7", 22, 75, 0.55)
    lt = leaf_template("oval", 1.0, 0.45, fold=0.25, droop=0.15, nu=7, nv=9)
    mbB = MeshBuilder()
    hibs = MeshBuilder()
    bush_spots = [(-3.3, 1.2, 0.75), (-4.6, 3.6, 1.05), (3.4, 1.8, 0.85), (4.8, 4.4, 1.15),
                  (-2.6, 5.8, 0.9), (2.4, 6.4, 0.95), (-6.2, 7.5, 1.4), (6.6, 8.2, 1.5),
                  (-0.6, 9.2, 1.2), (1.2, -3.8, 0.45), (-3.9, -1.6, 0.55)]
    for (x, y, r) in bush_spots:
        z = float(h(np.array([x]), np.array([y]))[0])
        leaf_ball(mbB, (x, y, z + r * 0.6), r, int(260 * r), lt, 0, size=0.22 + 0.08 * r)
        for k in range(int(5 * r)):
            p = fib_sphere(40)[R().integers(40)]
            if p[2] < -0.1:
                continue
            loc = np.array([x, y, z + r * 0.6]) + p * r * np.array([1, 1, 0.85]) * 1.02
            M = look_matrix(loc, p + np.array([0, -0.4, 0.3]), scale=R().uniform(1.0, 1.5))
            M = M @ np.array(Matrix.Rotation(math.pi / 2, 4, "Y"))
            _add_multi(hibs, hib_tpl, np.array(hib_mb.mi), M, hib_pal[R().integers(len(hib_pal))])
    mbB.build("A_Bushes", coll, [bush_m])
    hibs.build("A_HibiscusBlooms", coll, [hib_pet, hib_st, hib_st])

    # cartoon trees + palms
    bark = gradient_mat("A_Bark", [(0, "#6B3E1E"), (1, "#A8693A")], axis="Z", lo=0, hi=4,
                        rough=0.7, bump=(8, 0.25, 3, "wave"))
    crown = gradient_mat("A_Crown", [(0, "#1E7A1E"), (0.55, "#47B52C"), (1, "#A6EC55")], axis="Z",
                         coord="Object", lo=2.0, hi=6.5, rough=0.5, sheen=0.5, bump=(9, 0.55, 2, "voronoi"),
                         noise_mix=0.25, noise_scale=1.5)
    add_fog(crown, "#BFE6F7", 22, 75, 0.5)
    add_fog(bark, "#BFE6F7", 22, 75, 0.5)
    for i, (x, y, ht, cr) in enumerate([(-6.8, 10.5, 3.0, 2.1), (7.2, 11.5, 3.2, 2.3), (-12.0, 16, 3.6, 2.7),
                                         (12.5, 17, 3.6, 2.6), (-3.2, 17.5, 3.4, 2.4), (3.8, 19.5, 3.6, 2.5),
                                         (0.4, 23, 3.8, 2.8)]):
        z = float(h(np.array([x]), np.array([y]))[0])
        canopy_tree(coll, f"A_Tree_{i}", (x, y, z), ht, cr, bark, crown, bend=R().uniform(-0.5, 0.5),
                    puffs=11)
    palm_bark = gradient_mat("A_PalmBark", [(0, "#8A5A2B"), (1, "#C99A5E")], axis="Z", lo=0, hi=5,
                             rough=0.7, bump=(14, 0.4, 2, "wave"))
    frond_m = attr_color_mat("A_Frond", [(0, "#1D7A1F"), (0.5, "#3DB52C"), (1, "#9BE65A")],
                             rough=0.45, sheen=0.3, translucent=0.15)
    nut_m = mat("A_Coconut", "#6B4423", rough=0.5)
    for f_ in (palm_bark, frond_m):
        add_fog(f_, "#BFE6F7", 22, 75, 0.5)
    for i, (x, y, ht, lean) in enumerate([(-4.2, 5.0, 3.3, (-0.6, 0.2)), (4.4, 6.2, 3.6, (0.7, 0.3)),
                                          (8.6, 12.5, 4.4, (-0.5, 0)), (-9.0, 12, 4.6, (0.6, 0))]):
        z = float(h(np.array([x]), np.array([y]))[0])
        palm_tree(coll, f"A_Palm_{i}", (x, y, z), ht, lean, palm_bark, frond_m, nut_m)

    # foreground tropical leaves framing the shot
    big_m = leaf_mat("A_BigLeaf", [(0, "#14701C"), (0.5, "#2FA43A"), (1, "#7AD85A")], rough=0.35,
                     sheen=0.2, translucent=0.25)
    stem2 = mat("A_LeafStem", "#2E8A22", rough=0.5)
    mbF = MeshBuilder()
    tropical_plant(mbF, (-2.9, -3.3, h(-2.9, -3.3)), "banana", 6, 1.5, 0, spread=0.9, up=(0.5, 1.2),
                   stem_mi=1, droop=0.3)
    tropical_plant(mbF, (3.1, -3.0, h(3.1, -3.0)), "heart", 6, 0.85, 0, spread=0.9, up=(0.6, 1.4),
                   stem_mi=1, droop=0.15)
    tropical_plant(mbF, (-4.8, 0.5, h(-4.8, 0.5)), "heart", 7, 1.0, 0, stem_mi=1, droop=0.15)
    tropical_plant(mbF, (5.2, 1.0, h(5.2, 1.0)), "banana", 6, 1.6, 0, stem_mi=1)
    mbF.build("A_TropicalLeaves", coll, [big_m, stem2])

    # stepping stones on the path
    stone = mat("A_Stone", "#D9D2C5", rough=0.6, bump=(5, 0.2))
    for i, (x, y) in enumerate([(-1.9, -4.4), (-1.55, -2.9), (-1.3, -1.6), (-0.95, 0.0), (-0.65, 1.6)]):
        displaced_blob(f"A_Stone_{i}", coll, (x, y, h(x, y) - 0.02), (0.26, 0.2, 0.06), [stone],
                       sub=3, strength=0.15)

    # clouds + butterflies
    cloud_m = mat("A_Cloud", "#FFFFFF", rough=0.9, sss=0.3, sss_radius=(1, 1, 1), emit=0.25)
    clouds(coll, [((-14, 48, 13), 2.6), ((2, 55, 16), 3.4), ((17, 46, 12), 2.4), ((-30, 60, 15), 3.0),
                  ((30, 62, 17), 3.2)], cloud_m)
    wing_ms = [attr_color_mat(f"A_Wing{i}", c, rough=0.35, sheen=0.4, emit=0.1) for i, c in enumerate(
        [[(0, "#FF7A00"), (1, "#FFD23F")], [(0, "#E0218A"), (1, "#FFA6D8")], [(0, "#2D6BFF"), (1, "#8FE3FF")]])]
    butterflies(coll, [((-1.25, -1.5, 1.25), 0.4, 0.45, 0.12, 0), ((1.35, -1.0, 1.5), -0.3, 0.7, 0.11, 1),
                       ((-2.4, 1.6, 1.8), 0.2, 0.3, 0.1, 2)], wing_ms)

    # world / lights
    lib.world_hdri_plus_backdrop(sc, HDRI / "kloofendal_48d_partly_cloudy_puresky_1k.hdr", 0.55,
                                 [(0.0, "#D8F3FF"), (0.04, "#7CCBFF"), (0.18, "#2E93F2"), (0.5, "#155FD6")],
                                 rotate_z=math.radians(120))
    sun = light("A_Sun", coll, "SUN", (0, 0, 10), 5.0, color=(1.0, 0.92, 0.78), size=math.radians(3.5),
                rot=(math.radians(52), 0, math.radians(-38)))
    light("A_Fill", coll, "AREA", (2.6, -4.0, 1.8), 120, color=(0.85, 0.93, 1.0), size=3.0,
          target=(0, 0, 0.8))
    light("A_Rim", coll, "AREA", (-1.5, 3.0, 2.6), 260, color=(1.0, 0.92, 0.75), size=2.0,
          target=(0, -0.2, 0.9))
    return dict(elephant=(0.15, -0.3, h(0.15, -0.3)), camera=(-1.15, -4.55, 0.9),
                target=(0.5, 0.35, 1.0), lens=30, fstop=4.0, look="AgX - Punchy", exposure=0.05,
                bloom=0.25, bloom_threshold=1.2, volumes=False, angle_offset=0.35)


# ==========================================================================
# STYLE B - cinematic magical jungle (golden hour, lotus pond, god rays)
# ==========================================================================
def build_B(sc, coll):
    lib.seed(202)
    pond_c, pond_r = np.array([-0.4, -2.3]), np.array([3.6, 1.9])

    def pond_d(X, Y):
        return np.hypot((np.asarray(X) - pond_c[0]) / pond_r[0], (np.asarray(Y) - pond_c[1]) / pond_r[1])

    def h(X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        z = 0.18 + 0.08 * np.sin(1.1 * X + 0.4) * np.cos(0.9 * Y) + 0.05 * np.sin(2.7 * X * Y * 0.1)
        z -= 0.55 * (1 - smooth(0.75, 1.15, pond_d(X, Y)))
        z += 1.6 * smooth(6, 16, Y) * (0.6 + 0.4 * np.sin(0.3 * X))
        z += 0.8 * smooth(4, 10, np.abs(X))
        return z

    soil = gradient_mat("B_Ground", [(0, "#2E2414"), (0.45, "#3F5A1E"), (1, "#6E8F2A")], axis="Z",
                        lo=-0.3, hi=0.5, noise_mix=0.5, noise_scale=1.6, rough=0.85,
                        bump=(25, 0.3))
    ground("B_Ground", coll, h, [soil], size=(60, 60), center=(0, 12), res=(220, 220))
    # water
    water = mat("B_Water", "#0B2B2E", rough=0.035, spec=0.9, coat=0.0)
    lib.add_noise_bump(water, scale=9.0, strength=0.06, detail=2.0)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=96, radius=1.0)
    me = bpy.data.meshes.new(PREFIX + "B_Water")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(water)
    wob = link(bpy.data.objects.new(PREFIX + "B_Water", me), coll)
    wob.location = (pond_c[0], pond_c[1], 0.0)
    wob.scale = (pond_r[0] * 1.15, pond_r[1] * 1.25, 1)

    def keep_land(X, Y):
        return (pond_d(X, Y) > 0.97) & ~((np.abs(X - 0.3) < 0.55) & (np.abs(Y - 0.6) < 0.8))

    moss_grass = attr_color_mat("B_Grass", [(0, "#1E3A0E"), (0.6, "#4E7F1C"), (1, "#C6D85A")], rough=0.6,
                                sheen=0.5, translucent=0.3)
    grass_field(coll, "B_Grass", h, 46000, (-7, 7), (-5, 7), keep_land, moss_grass,
                height=(0.08, 0.3), width=0.012, bend=0.4)

    # lily pads + lotus
    pad_m = leaf_mat("B_LilyPad", [(0, "#123F17"), (1, "#2F6E25")], rough=0.5, coat=0.0, translucent=0.0, sheen=0.0,
                     vein=False)
    pad = leaf_template("round", length=1.0, droop=-0.02, nu=40, nv=6, wave=0.0)
    lotus_m = attr_color_mat("B_Lotus", [(0, "#FFF2F7"), (0.55, "#FF9EC8"), (1, "#FF4F9A")], rough=0.35,
                             sss=0.3, emit=0.35, translucent=0.3)
    lotus_mid = mat("B_LotusMid", "#FFD84A", rough=0.4, emit=0.6)
    mbP = MeshBuilder()
    lot = MeshBuilder()
    lt_mb = lotus_template()
    for k in range(34):
        a = R().uniform(0, 2 * np.pi)
        rr = math.sqrt(R().uniform(0.05, 0.85))
        x = pond_c[0] + math.cos(a) * rr * pond_r[0]
        y = pond_c[1] + math.sin(a) * rr * pond_r[1]
        s = R().uniform(0.18, 0.34)
        mbP.add(pad, lib.mat4((x, y, 0.012), (0, 0, R().uniform(0, 6.28)), (s, s, s)), 0, tint_var(0.15))
        if k % 5 == 0:
            _add_multi(lot, lt_mb.template(), np.array(lt_mb.mi),
                       lib.mat4((x + 0.05, y, 0.02), (0, 0, R().uniform(0, 6.28)), R().uniform(1.0, 1.4)),
                       (1, 1, 1))
    for (x, y, sc_) in [(0.55, -0.95, 1.5), (-0.85, -1.3, 1.3), (1.55, -1.55, 1.2), (-2.0, -1.9, 1.1)]:
        mbP.add(pad, lib.mat4((x - 0.08, y + 0.05, 0.012), (0, 0, R().uniform(0, 6.28)), 0.3), 0, tint_var(0.1))
        _add_multi(lot, lt_mb.template(), np.array(lt_mb.mi), lib.mat4((x, y, 0.02), (0, 0, R().uniform(0, 6)), sc_),
                   (1, 1, 1))
    lib.setin(lib.bsdf_of(pad_m), "Specular IOR Level", 0.0)    # no grazing sky reflection
    mbP.build("B_LilyPads", coll, [pad_m])
    lot.build("B_Lotus", coll, [lotus_m, lotus_mid])

    # mossy rocks along the bank (elephant stands on the big flat one)
    moss = gradient_mat("B_MossRock", [(0, "#4A4A42"), (0.55, "#5E6A3A"), (0.75, "#4F8A2A"), (1, "#7DBA3A")],
                        axis="Z", coord="Generated", lo=0.3, hi=0.9, rough=0.8, bump=(14, 0.5), noise_mix=0.4,
                        noise_scale=6)
    for i, (x, y, sx, sy, sz) in enumerate([(0.3, 0.7, 1.0, 0.85, 0.22), (-2.3, 0.0, 0.7, 0.5, 0.42),
                                            (2.5, -0.3, 0.6, 0.45, 0.32), (-4.1, -1.2, 0.5, 0.4, 0.3),
                                            (3.4, -2.6, 0.45, 0.4, 0.25), (1.6, 1.8, 0.5, 0.4, 0.45)]):
        displaced_blob(f"B_Rock_{i}", coll, (x, y, h(x, y) - sz * 0.35), (sx, sy, sz), [moss],
                       sub=4, strength=0.22)

    # ferns + giant alocasia + banana
    fern_m = attr_color_mat("B_Fern", [(0, "#183D12"), (0.5, "#3E7E22"), (1, "#A7D04A")], rough=0.45,
                            sheen=0.35, translucent=0.35)
    fern_tpl = frond_template(1.0, pairs=18, leaflet=0.2, leaflet_w=0.32, droop=0.55, kind="oval")
    mbFern = MeshBuilder()
    for k in range(46):
        x, y = R().uniform(-7, 7), R().uniform(-1, 9)
        if pond_d(x, y) < 1.15 or (abs(x - 0.3) < 1.0 and y < 2.0):
            continue
        z = float(h(np.array([x]), np.array([y]))[0])
        n = R().integers(7, 12)
        for j in range(n):
            a = 2 * np.pi * j / n + R().uniform(-0.3, 0.3)
            mbFern.add(fern_tpl, look_matrix((x, y, z), (math.cos(a), math.sin(a), R().uniform(0.5, 1.2)),
                                             scale=R().uniform(0.7, 1.25)), 0, tint_var(0.15, 0.08))
    mbFern.build("B_Ferns", coll, [fern_m])

    big_m = leaf_mat("B_GiantLeaf", [(0, "#0E3313"), (0.5, "#235E22"), (1, "#5A9A3A")], rough=0.3, coat=0.25,
                     sheen=0.15, translucent=0.4)
    stem_m = mat("B_Stem", "#2F5A1E", rough=0.5)
    mbG = MeshBuilder()
    tropical_plant(mbG, (-3.0, -4.6, h(-3.0, -4.6)), "heart", 5, 1.5, 0, spread=1.0, up=(0.3, 1.0),
                   stem_mi=1, droop=0.12)
    tropical_plant(mbG, (3.3, -4.2, h(3.3, -4.2)), "heart", 5, 1.4, 0, spread=1.0, up=(0.3, 1.1),
                   stem_mi=1, droop=0.12)
    tropical_plant(mbG, (-4.6, 2.5, h(-4.6, 2.5)), "banana", 7, 2.3, 0, stem_mi=1)
    tropical_plant(mbG, (4.4, 3.3, h(4.4, 3.3)), "heart", 7, 1.6, 0, stem_mi=1)
    tropical_plant(mbG, (-1.6, 4.2, h(-1.6, 4.2)), "banana", 6, 2.0, 0, stem_mi=1)
    tropical_plant(mbG, (2.0, 5.0, h(2.0, 5.0)), "heart", 6, 1.4, 0, stem_mi=1)
    mbG.build("B_GiantLeaves", coll, [big_m, stem_m])

    # buttress-root jungle trees, vines, overhead canopy (casts the god rays)
    bark = gradient_mat("B_Bark", [(0, "#2A2118"), (0.6, "#4D4030"), (1, "#5E6B3A")], axis="Z", lo=0,
                        hi=8, rough=0.85, bump=(6, 0.6, 4, "wave"), noise_mix=0.4, noise_scale=2)
    for i, (x, y, r) in enumerate([(-5.2, 4.5, 0.45), (5.6, 6.0, 0.55), (-1.0, 9.5, 0.5),
                                   (8.5, 11, 0.6), (-9, 10, 0.6), (2.6, 12.5, 0.4), (-4.0, 13.5, 0.45),
                                   (5.0, 15, 0.5), (-7.0, 7.5, 0.35)]):
        z = float(h(np.array([x]), np.array([y]))[0])
        mb = MeshBuilder()
        P = lib.catmull([(x, y, z - 0.3), (x + 0.2, y, z + 4), (x - 0.1, y + 0.2, z + 9), (x, y, z + 14)], 30)
        mb.add(path_tube_template(P, np.full(len(P), r) * (1 + 0.8 * np.exp(-np.linspace(0, 1, len(P)) * 10)),
                                  seg=16), np.eye(4), 0)
        for k in range(6):
            a = 2 * math.pi * k / 6 + R().uniform(-0.3, 0.3)
            rp = lib.catmull([(x, y, z + 1.6), (x + 0.5 * r * 3 * math.cos(a), y + 0.5 * r * 3 * math.sin(a), z + 0.4),
                              (x + 1.4 * r * 3 * math.cos(a), y + 1.4 * r * 3 * math.sin(a), z - 0.1)], 14)
            mb.add(path_tube_template(rp, np.linspace(r * 0.55, r * 0.12, len(rp)), seg=8), np.eye(4), 0)
        mb.build(f"B_Tree_{i}", coll, [bark])

    vine_m = attr_color_mat("B_Vine", [(0, "#2E4A1A"), (1, "#5C8A2A")], rough=0.6, sheen=0.3)
    vleaf = leaf_template("heart", 1.0, 0.6, fold=0.2, droop=0.1, nu=5, nv=7)
    mbV = MeshBuilder()
    for k in range(16):
        x0, y0 = R().uniform(-5.5, 5.5), R().uniform(0.5, 7)
        if abs(x0 - 0.3) < 1.0 and y0 < 2.5:
            continue
        top = 7.5
        bot = R().uniform(1.8, 4.0)
        P = lib.catmull([(x0, y0, top), (x0 + R().uniform(-0.3, 0.3), y0, (top + bot) / 2),
                         (x0 + R().uniform(-0.3, 0.3), y0 + R().uniform(-0.2, 0.2), bot)], 24)
        mbV.add(path_tube_template(P, np.full(len(P), 0.018), seg=5, caps=False), np.eye(4), 0)
        for p in P[::2]:
            a = R().uniform(0, 6.28)
            mbV.add(vleaf, look_matrix(p, (math.cos(a), math.sin(a), -0.4), scale=R().uniform(0.07, 0.13)),
                    0, tint_var(0.15))
    mbV.build("B_Vines", coll, [vine_m])

    canopy_m = leaf_mat("B_Canopy", [(0, "#0C2A0E"), (1, "#2F6A22")], rough=0.5, translucent=0.5)
    ct = leaf_template("oval", 1.0, 0.45, fold=0.2, droop=0.15, nu=5, nv=7)
    mbC = MeshBuilder()
    for k in range(70):
        x, y = R().uniform(-12, 12), R().uniform(-4, 16)
        if R().uniform() < 0.25:
            continue
        leaf_ball(mbC, (x, y, R().uniform(7.5, 10.5)), R().uniform(1.2, 2.4), 90, ct, 0, size=0.5,
                  open_bottom=False)
    roof = mbC.build("B_CanopyRoof", coll, [canopy_m])
    roof.visible_camera = False

    light_shafts(coll, "B_GodRays", (-0.28, -0.77, -0.574),
                 [(1.6, 2.2, 0.35), (-0.6, 3.0, 0.5), (2.9, 3.8, 0.3), (-2.4, 2.4, 0.28), (0.6, 4.6, 0.6)])

    # background jungle silhouettes in the haze
    bg_m = leaf_mat("B_BgLeaf", [(0, "#0A1E12"), (0.5, "#16381E"), (1, "#2E5A2A")], rough=0.6, vein=False,
                    translucent=0.0, sheen=0.0)
    add_fog(bg_m, "#8A7A4E", 8, 28, 0.45)
    mbBG = MeshBuilder()
    for k in range(40):
        x, y = R().uniform(-14, 14), R().uniform(9, 18)
        z = float(h(np.array([x]), np.array([y]))[0])
        leaf_ball(mbBG, (x, y, z + R().uniform(0.8, 3.5)), R().uniform(1.0, 2.2), 70, ct, 0, size=0.55)
    mbBG.build("B_Background", coll, [bg_m])

    # glowing mushrooms + fireflies
    glow_cap = gradient_mat("B_GlowCap", [(0, "#0E5C78"), (1, "#5FF2FF")], axis="Z", coord="Generated",
                            lo=0.4, hi=1.0, rough=0.3, sss=0.3)
    lib.setin(lib.bsdf_of(glow_cap), "Emission Color", (*srgb("#3FE0FF"), 1))
    lib.setin(lib.bsdf_of(glow_cap), "Emission Strength", 1.6)
    stem_w = mat("B_MushStem", "#EAF2E6", rough=0.5, sss=0.3, emit=0.15)
    cap = sphere_template(20, 10)
    cap["v"][:, 2] = np.maximum(cap["v"][:, 2], -0.15)
    mbM = MeshBuilder()
    for (cx, cy) in [(-2.25, 0.35), (2.75, -0.05), (-4.0, -0.85), (1.9, 1.9)]:
        for j in range(R().integers(3, 6)):
            x, y = cx + R().uniform(-0.35, 0.35), cy + R().uniform(-0.3, 0.3)
            z = float(h(np.array([x]), np.array([y]))[0])
            sh = R().uniform(0.06, 0.16)
            mbM.add(cyl_template(10, 0.014, 0.01, 1.0), lib.mat4((x, y, z - 0.02), scale=(1, 1, sh)), 1)
            r = R().uniform(0.035, 0.07)
            mbM.add(cap, lib.mat4((x, y, z + sh - 0.01), scale=(r, r, r * 0.55)), 0)
    mbM.build("B_GlowMushrooms", coll, [glow_cap, stem_w])

    fly_m = mat("B_Firefly", "#FFE88A", emit=18.0)
    mbFly = MeshBuilder()
    pts = np.c_[R().uniform(-4.5, 4.5, 130), R().uniform(-1.5, 7, 130), R().uniform(0.4, 3.0, 130)]
    s = R().uniform(0.006, 0.014, 130)
    mbFly.add_many(sphere_template(8, 4), mats_from(pts, scale=s), 0)
    mbFly.build("B_Fireflies", coll, [fly_m])

    # world: jungle HDRI for bounce light, warm haze for camera, volumetric god rays
    w = lib.world_hdri_plus_backdrop(sc, HDRI / "rainforest_trail_1k.hdr", 0.35,
                                     [(0.0, "#E2B06A"), (0.10, "#B8894C"), (0.4, "#3E5A3A")],
                                     rotate_z=math.radians(200), sky_strength=0.9)
    # (no world volume: in EEVEE it flattens the depth; shafts + shader haze give the atmosphere)
    light("B_Sun", coll, "SUN", (0, 0, 10), 6.0, color=(1.0, 0.72, 0.45), size=math.radians(1.0),
          rot=(math.radians(55), 0, math.radians(160)))
    light("B_FaceFill", coll, "AREA", (-1.2, -3.2, 1.6), 90, color=(0.70, 0.88, 1.0), size=2.5,
          target=(0.3, 0.6, 0.95))
    light("B_Rim", coll, "AREA", (1.8, 3.2, 2.4), 420, color=(1.0, 0.72, 0.45), size=1.2,
          target=(0.3, 0.6, 0.95))
    light("B_PondGlow", coll, "POINT", (-0.5, -2.6, 0.6), 6, color=(1.0, 0.55, 0.75), size=0.6,
          shadow=False)
    return dict(elephant=(0.3, 0.7, h(0.3, 0.7) + 0.08), camera=(-0.95, -5.3, 0.95),
                target=(0.25, 0.3, 0.8), lens=46, fstop=2.2, look="AgX - Medium High Contrast",
                exposure=-0.1, bloom=0.8, bloom_threshold=0.8, volumes=False, angle_offset=0.3,
                samples=80)


# ==========================================================================
# STYLE C - cute colourful 3D toy world (diorama island in a studio)
# ==========================================================================
def build_C(sc, coll):
    lib.seed(303)
    top = 0.42                                    # island top surface height

    def plastic(name, col, rough=0.25, coat=1.0):
        return mat(name, col, rough=rough, coat=coat, coat_rough=0.08, spec=0.55)

    # studio sweep backdrop
    prof = [(-30, -20, 0), (-30, 8, 0), (-30, 14, 2), (-30, 16, 8), (-30, 16.5, 20)]
    bm = bmesh.new()
    ys = np.r_[np.linspace(-20, 8, 8), 8 + 6 * np.sin(np.linspace(0, np.pi / 2, 12)) ** 1]
    zs = np.r_[np.zeros(8), 6 * (1 - np.cos(np.linspace(0, np.pi / 2, 12)))]
    ys = np.r_[ys, ys[-1] + np.zeros(4)]
    zs = np.r_[zs, zs[-1] + np.linspace(2, 20, 4)]
    nx = 2
    v = [(x, y, z) for (y, z) in zip(ys, zs) for x in (-40, 40)]
    me = bpy.data.meshes.new(PREFIX + "C_Sweep")
    me.from_pydata(v, [], grid_faces(nx, len(ys)))
    me.shade_smooth()
    sweep_m = gradient_mat("C_Sweep", [(0, "#FFC1DA"), (0.35, "#FFB8C9"), (0.6, "#C9B6FF"), (1, "#8FD0FF")],
                           axis="Y", lo=-6, hi=16, coord="Object", rough=0.75)
    sb = lib.bsdf_of(sweep_m)                  # soft self-glow keeps the candy colours vivid
    sweep_m.node_tree.links.new(sb.inputs["Base Color"].links[0].from_socket, sb.inputs["Emission Color"])
    sb.inputs["Emission Strength"].default_value = 0.45
    me.materials.append(sweep_m)
    link(bpy.data.objects.new(PREFIX + "C_Sweep", me), coll)

    # island: layered "cake" - grass top, cream layer, chocolate soil, with rounded edges
    def disc(name, r, h, z, col, rough=0.3, bevel=0.08, segs=96, coat=1.0, scale=(1, 0.82)):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r,
                              radius2=r, depth=h)
        me = bpy.data.meshes.new(PREFIX + name)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(plastic(name, col, rough, coat))
        ob = link(bpy.data.objects.new(PREFIX + name, me), coll)
        ob.location = (0, 0.6, z)
        ob.scale = (scale[0], scale[1], 1)
        bv = ob.modifiers.new("bevel", "BEVEL")
        bv.width = bevel
        bv.segments = 6
        bv.limit_method = "NONE"
        ob.modifiers.new("subd", "SUBSURF").levels = 1
        me.shade_smooth()
        return ob

    disc("C_Soil", 3.05, 0.34, top - 0.30, "#8B5A3C", rough=0.45, bevel=0.12, coat=0.4)
    disc("C_Cream", 3.1, 0.08, top - 0.12, "#FFE7B8", rough=0.35, bevel=0.035)
    disc("C_GrassTop", 3.15, 0.14, top - 0.06, "#4CCB4F", rough=0.28, bevel=0.06)
    # grass bumps (felt-like tufts) on top
    # chunky toy grass tufts (rounded plastic blades)
    tuft_m = attr_color_mat("C_Tuft", [(0, "#2FA84A"), (1, "#8BEA5A")], rough=0.25, coat=0.9)
    mbT = MeshBuilder()
    blade = path_tube_template(lib.catmull([(0, 0, 0), (0, 0.02, 0.5), (0, 0.12, 1.0)], 10),
                               np.linspace(0.16, 0.03, 10), seg=8)
    for k in range(150):
        a, rr = R().uniform(0, 6.28), 2.85 * math.sqrt(R().uniform(0.04, 1))
        x, y = rr * math.cos(a), 0.6 + rr * math.sin(a) * 0.82
        if abs(x) < 0.7 and abs(y - 0.2) < 0.7 or (x + 1.45) ** 2 / 0.6 + (y + 0.55) ** 2 / 0.3 < 1:
            continue
        hgt = R().uniform(0.09, 0.16)
        for j in range(R().integers(3, 6)):
            b = R().uniform(0, 6.28)
            mbT.add(blade, lib.mat4((x + 0.02 * math.cos(b), y + 0.02 * math.sin(b), top - 0.01),
                                    (R().uniform(-0.35, 0.35), R().uniform(-0.35, 0.35), b),
                                    (hgt * 0.35, hgt * 0.35, hgt * R().uniform(0.7, 1.2))), 0, tint_var(0.12))
    mbT.build("C_Tufts", coll, [tuft_m])

    # little glossy pond
    pond = plastic("C_Pond", "#38B6FF", rough=0.06)
    p = disc("C_PondDisc", 0.7, 0.03, top + 0.01, "#38B6FF", rough=0.05, bevel=0.012, scale=(1, 0.7))
    p.location = (-1.45, -0.55, top + 0.005)
    pad_m = plastic("C_Pad", "#3CC26B", 0.3)
    pad = leaf_template("round", 1.0, droop=0, nu=20, nv=4)
    mbPad = MeshBuilder()
    for (x, y, s) in [(-1.7, -0.6, 0.14), (-1.25, -0.42, 0.11), (-1.5, -0.25, 0.09)]:
        mbPad.add(pad, lib.mat4((x, y, top + 0.04), (0, 0, R().uniform(0, 6)), (s, s, s)), 0)
    mbPad.build("C_LilyPads", coll, [pad_m])

    # lollipop trees, cone trees and a toy palm
    trunk_m = plastic("C_Wood", "#C98A55", rough=0.4, coat=0.5)
    lib.add_noise_bump(trunk_m, 30, 0.05, kind="wave")
    candy = ["#52D16B", "#7FE36A", "#2FBF71"]
    mbTree = MeshBuilder()
    sph = sphere_template(40, 20)
    cyl = cyl_template(20, 1, 1, 1)
    for i, (x, y, ht, r) in enumerate([(-2.15, 1.25, 1.1, 0.48), (2.0, 1.7, 1.35, 0.55), (-0.9, 2.55, 1.2, 0.45)]):
        mbTree.add(cyl, lib.mat4((x, y, top), scale=(0.06, 0.06, ht)), 0)
        mbTree.add(sph, lib.mat4((x, y, top + ht + r * 0.6), scale=(r, r, r * 0.95)), 1 + i % 3)
    cone = cyl_template(32, 1, 0.08, 1)
    for i, (x, y) in enumerate([(2.55, 0.35), (1.05, 2.65)]):
        mbTree.add(cyl, lib.mat4((x, y, top), scale=(0.05, 0.05, 0.25)), 0)
        for j, (s, z) in enumerate(((0.42, 0.2), (0.34, 0.48), (0.25, 0.74))):
            mbTree.add(cone, lib.mat4((x, y, top + z), scale=(s, s, 0.42)), 1 + (j + 1) % 3)
    tree_mats = [trunk_m] + [plastic(f"C_Candy{i}", c, 0.22) for i, c in enumerate(candy)]
    mbTree.build("C_ToyTrees", coll, tree_mats)
    toy_frond = frond_template(1.0, pairs=7, leaflet=0.32, leaflet_w=0.42, droop=0.35, kind="oval",
                               angle=70, rachis_r=0.02)
    palm_tree(coll, "C_ToyPalm", (-2.55, -0.2, top), 1.6, (0.25, 0.1), plastic("C_PalmTrunk", "#E0A86A", 0.35),
              plastic("C_PalmLeaf", "#3FD07A", 0.25), plastic("C_Coco", "#8A5A3C", 0.35), fronds=7,
              frond_len=0.85, frond_tpl=toy_frond, trunk_r=0.45)

    # toy mushrooms with polka dots
    cap_m = plastic("C_MushCap", "#FF4D5E", 0.18)
    dot_m = plastic("C_MushDot", "#FFFFFF", 0.2)
    stem_m = plastic("C_MushStem", "#FFF4E2", 0.3)
    mbMu = MeshBuilder()
    cap = sphere_template(28, 14)
    cap["v"][:, 2] = np.maximum(cap["v"][:, 2], -0.05)
    dot = sphere_template(10, 5)
    for (x, y, s) in [(1.35, -0.75, 1.0), (1.62, -0.55, 0.7), (-0.55, 1.75, 0.8), (2.6, 1.0, 0.65)]:
        mbMu.add(cyl_template(16, 0.07, 0.06, 1.0), lib.mat4((x, y, top), scale=(s, s, 0.22 * s)), 2)
        mbMu.add(cap, lib.mat4((x, y, top + 0.2 * s), scale=(0.2 * s, 0.2 * s, 0.14 * s)), 0)
        for d in fib_sphere(14):
            if d[2] > 0.2:
                mbMu.add(dot, lib.mat4((x + d[0] * 0.2 * s, y + d[1] * 0.2 * s, top + 0.2 * s + d[2] * 0.14 * s),
                                       scale=0.022 * s), 1)
    mbMu.build("C_Mushrooms", coll, [cap_m, dot_m, stem_m])

    # big glossy plastic flowers
    pal = ["#FF6FB5", "#FFD23F", "#9B7BFF", "#FF8A3D", "#4FC3FF"]
    pet_mats = [plastic(f"C_Petal{i}", c, 0.2) for i, c in enumerate(pal)]
    mid = plastic("C_FlowerMid", "#FFF3B0", 0.25)
    fst = plastic("C_FlowerStem", "#3FB85A", 0.3)
    mbFl = MeshBuilder()
    pet = leaf_template("petal", 1.0, 0.7, fold=-0.1, droop=-0.1, nu=7, nv=7)
    for i, (x, y) in enumerate([(-0.95, -0.95), (0.95, -1.15), (-1.95, 0.45), (2.35, -0.45), (0.25, -1.55),
                                (-2.7, 1.2), (1.6, 0.55), (-0.2, 2.1)]):
        hgt = R().uniform(0.25, 0.45)
        mbFl.add(cyl_template(10, 0.02, 0.02, 1.0), lib.mat4((x, y, top), scale=(1, 1, hgt)), len(pal) + 1)
        tilt = Matrix.Rotation(0.5, 4, "X")
        base = Matrix.Translation((x, y, top + hgt)) @ tilt
        for k in range(6):
            a = 2 * math.pi * k / 6
            M = np.array(base) @ look_matrix((0, 0, 0), (math.cos(a), math.sin(a), 0.15), scale=0.13)
            mbFl.add(pet, M, i % len(pal))
        mbFl.add(sph, np.array(base) @ lib.mat4((0, 0, 0.01), scale=(0.05, 0.05, 0.035)), len(pal))
    mbFl.build("C_Flowers", coll, pet_mats + [mid, fst])

    # rainbow arch behind
    bands = ["#FF4B4B", "#FF9F1C", "#FFE23F", "#5BD15B", "#3FA9FF", "#8A6BFF"]
    mbR = MeshBuilder()
    for i in range(6):
        rr = 2.35 - i * 0.13
        ang = np.linspace(0, np.pi, 64)
        P = np.c_[np.cos(ang) * rr, np.full(64, 3.05), top - 0.05 + np.sin(ang) * rr]
        mbR.add(path_tube_template(P, np.full(64, 0.068), seg=12), np.eye(4), i)
    mbR.build("C_Rainbow", coll, [plastic(f"C_Band{i}", c, 0.18) for i, c in enumerate(bands)])

    # clouds on sticks + fence
    cloud_m = plastic("C_Cloud", "#FFFFFF", 0.25)
    stick_m = plastic("C_Stick", "#D9B58C", 0.4, 0.3)
    mbCl = MeshBuilder()
    for (x, y, z, s) in [(-2.4, 3.2, 2.5, 0.5), (2.6, 3.0, 2.7, 0.6)]:
        mbCl.add(cyl_template(8, 0.02, 0.02, 1.0), lib.mat4((x, y, top), scale=(1, 1, z - top)), 1)
        for k, (dx, dz, r) in enumerate(((-0.45, 0, 0.32), (0, 0.15, 0.45), (0.45, 0, 0.32), (0.2, -0.12, 0.3),
                                         (-0.22, -0.1, 0.3))):
            mbCl.add(sph, lib.mat4((x + dx * s * 2, y, z + dz * s * 2), scale=r * s * 2 * np.array([1, 0.7, 0.85])), 0)
    mbCl.build("C_Clouds", coll, [cloud_m, stick_m])
    fence_m = plastic("C_Fence", "#FFF8EC", 0.3)
    mbFe = MeshBuilder()
    rb = sphere_template(16, 8)
    for k, a in enumerate(np.linspace(math.radians(25), math.radians(110), 7)):
        x, y = 2.95 * math.cos(a), 0.6 + 2.95 * math.sin(a) * 0.82
        mbFe.add(cyl_template(14, 1, 1, 1), lib.mat4((x, y, top), scale=(0.045, 0.045, 0.32)), 0)
        mbFe.add(rb, lib.mat4((x, y, top + 0.33), scale=0.05), 0)
    for zz in (0.12, 0.24):
        a = np.linspace(math.radians(25), math.radians(110), 40)
        P = np.c_[2.95 * np.cos(a), 0.6 + 2.95 * np.sin(a) * 0.82, np.full(40, top + zz)]
        mbFe.add(path_tube_template(P, np.full(40, 0.025), seg=8), np.eye(4), 0)
    mbFe.build("C_Fence", coll, [fence_m])

    # little toy butterflies
    wing_ms = [plastic(f"C_Wing{i}", c, 0.2) for i, c in enumerate(["#FF7AC8", "#FFC93C", "#7B9CFF"])]
    butterflies(coll, [((-1.95, -0.7, 1.35), 0.5, 0.6, 0.13, 0), ((1.75, -0.2, 2.05), -0.5, 0.9, 0.12, 1)], wing_ms)

    lib.world_hdri_plus_backdrop(sc, HDRI / "studio_small_09_1k.hdr", 0.7,
                                 [(0.0, "#FFE1EC"), (0.4, "#FFEBD9"), (1.0, "#D4ECFF")])
    light("C_Key", coll, "AREA", (-4.5, -6.0, 6.0), 2400, color=(1.0, 0.96, 0.92), size=4.5,
          target=(0, 0.4, 0.8))
    light("C_Rim", coll, "AREA", (4.5, 5.0, 4.0), 900, color=(1.0, 0.80, 0.90), size=3.0,
          target=(0, 0.4, 0.9))
    light("C_Fill", coll, "AREA", (5.0, -4.5, 2.0), 380, color=(0.80, 0.90, 1.0), size=4.0,
          target=(0, 0.4, 0.8))
    for l in ("C_Key", "C_Rim", "C_Fill"):
        bpy.data.lights[PREFIX + l].shape = "DISK"
    return dict(elephant=(0.0, 0.05, top + 0.005), camera=(-3.0, -11.6, 4.9), target=(0.0, 0.55, 1.05),
                lens=58, fstop=0.25, look="AgX - Punchy", exposure=-0.1, bloom=0.2,
                bloom_threshold=1.4, volumes=False, angle_offset=0.32, scale=1.15)


# ==========================================================================
# STYLE F - FINAL: A's bright child-friendly jungle + B's cinematic depth,
# lotus pond and magical details, in warm daylight
# ==========================================================================
def build_F(sc, coll):
    lib.seed(404)
    pond_c, pond_r = np.array([-0.7, -2.15]), np.array([3.4, 1.65])
    path = [(4.2, -8), (3.0, -4.2), (2.1, -1.2), (1.5, 1.8), (0.6, 5.0), (-0.6, 8.8), (-1.2, 13)]
    FOG = "#CBEAF8"

    def pond_d(X, Y):
        return np.hypot((np.asarray(X) - pond_c[0]) / pond_r[0], (np.asarray(Y) - pond_c[1]) / pond_r[1])

    def h(X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        z = 0.12 + 0.05 * np.sin(0.6 * X + 0.3) * np.cos(0.5 * Y)
        z -= 0.45 * (1 - smooth(0.75, 1.12, pond_d(X, Y)))
        z += 3.0 * smooth(11, 28, Y) * (0.65 + 0.35 * np.sin(0.16 * X + 0.4))
        z += 1.0 * smooth(6.5, 13, np.abs(X)) * smooth(-3, 6, Y)
        return z

    # ground: bright meadow (A) with sandy path, muddy pond floor
    gm = gradient_mat("F_Ground", [(0, "#2C3A18"), (0.12, "#3E9A1C"), (0.45, "#5CC22A"), (1, "#8BDB3A")],
                      axis="Z", lo=-0.35, hi=2.5, noise_mix=0.3, noise_scale=0.8, rough=0.8, sheen=0.3)
    nt = gm.node_tree
    b = lib.bsdf_of(gm)
    at = lib.node(nt, "ShaderNodeAttribute", attribute_name="path")
    mx = lib.node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(at.outputs["Fac"], mx.inputs["Factor"])
    nt.links.new(b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
    mx.inputs[7].default_value = (*srgb("#F2C98A"), 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    add_fog(gm, FOG, 22, 75, 0.5)
    ground("F_Ground", coll, h, [gm], size=(90, 70), center=(0, 20), res=(240, 200),
           attrs={"path": lambda X, Y: 1 - smooth(0.32, 0.55, path_distance(path, X, Y))})

    # lotus pond (B), brighter daylight water
    water = mat("F_Water", "#0E4650", rough=0.03, spec=0.9)
    lib.add_noise_bump(water, scale=9.0, strength=0.05, detail=2.0)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=96, radius=1.0)
    me = bpy.data.meshes.new(PREFIX + "F_Water")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(water)
    wob = link(bpy.data.objects.new(PREFIX + "F_Water", me), coll)
    wob.location = (pond_c[0], pond_c[1], 0.0)
    wob.scale = (pond_r[0] * 1.15, pond_r[1] * 1.25, 1)
    pad_m = leaf_mat("F_LilyPad", [(0, "#1C6A22"), (1, "#45A33A")], rough=0.5, translucent=0.0, sheen=0.0,
                     vein=False)
    lib.setin(lib.bsdf_of(pad_m), "Specular IOR Level", 0.0)
    pad = leaf_template("round", length=1.0, droop=-0.02, nu=40, nv=6, wave=0.0)
    lotus_m = attr_color_mat("F_Lotus", [(0, "#FFF5F9"), (0.55, "#FF9CCB"), (1, "#FF4C98")], rough=0.4,
                             sss=0.3, emit=0.15, translucent=0.3)
    lotus_mid = mat("F_LotusMid", "#FFD84A", rough=0.4, emit=0.3)
    mbP, lot, lt_mb = MeshBuilder(), MeshBuilder(), lotus_template()
    for k in range(30):
        a = R().uniform(0, 2 * np.pi)
        rr = math.sqrt(R().uniform(0.05, 0.85))
        x, y = pond_c[0] + math.cos(a) * rr * pond_r[0], pond_c[1] + math.sin(a) * rr * pond_r[1]
        s_ = R().uniform(0.18, 0.32)
        mbP.add(pad, lib.mat4((x, y, 0.012), (0, 0, R().uniform(0, 6.28)), (s_, s_, s_)), 0, tint_var(0.15))
    for (x, y, sc_) in [(0.35, -1.05, 1.5), (-1.1, -1.35, 1.3), (1.35, -1.75, 1.15), (-2.3, -1.9, 1.1),
                        (-0.2, -2.9, 1.2)]:
        mbP.add(pad, lib.mat4((x - 0.08, y + 0.05, 0.012), (0, 0, R().uniform(0, 6.28)), 0.3), 0, tint_var(0.1))
        _add_multi(lot, lt_mb.template(), np.array(lt_mb.mi), lib.mat4((x, y, 0.02), (0, 0, R().uniform(0, 6)), sc_),
                   (1, 1, 1))
    mbP.build("F_LilyPads", coll, [pad_m])
    lot.build("F_Lotus", coll, [lotus_m, lotus_mid])

    def keep(X, Y):
        return (pond_d(X, Y) > 0.97) & (path_distance(path, X, Y) > 0.45) & \
            ~((np.abs(X - 0.25) < 0.6) & (np.abs(Y - 0.45) < 0.8))

    grass_m = attr_color_mat("F_Grass", [(0, "#2F8A12"), (0.6, "#63C92C"), (1, "#B6EE58")],
                             rough=0.6, sheen=0.4, translucent=0.15)
    add_fog(grass_m, FOG, 22, 75, 0.5)
    grass_field(coll, "F_Grass", h, 60000, (-8, 8), (-5.5, 9), keep, grass_m,
                height=(0.07, 0.2), width=0.014, bend=0.3)

    # colourful flowers (A)
    pet_m = attr_color_mat("F_DaisyPetal", [(0, "#FFFFFF"), (1, "#FFFFFF")], rough=0.45, sheen=0.3)
    mid_m = mat("F_DaisyMid", "#FFC21A", rough=0.5, bump=(60, 0.3))
    stem_m = mat("F_Stem", "#3C9E1E", rough=0.6)
    pal = [srgb(c) for c in ("#FFFFFF", "#FF4FA3", "#9A6BFF", "#FFD21F", "#FF7A2E", "#3FB8FF")]
    flowers_scatter(coll, "F_Daisies", h, daisy_template(), 300, (-6.5, 6.5), (-4.5, 7), keep,
                    [pet_m, mid_m, stem_m], scale=(1.1, 1.9), stem=(0.08, 0.2), palette=pal, face_up=0.55)

    # flowering bushes (A)
    hib_tpl, hib_mb = hibiscus_template()
    hib_pet = attr_color_mat("F_Hibiscus", [(0, "#B5003D"), (0.35, "#FF2E6E"), (1, "#FF8FB0")],
                             rough=0.4, sheen=0.4, translucent=0.2)
    hib_st = mat("F_HibStamen", "#FFE15A", rough=0.4)
    hib_pal = [(1, 1, 1), srgb("#FFB347"), (1, 0.75, 0.25), (1, 1, 1)]
    bush_m = leaf_mat("F_BushLeaf", [(0, "#1F7A1A"), (0.5, "#3FAE2A"), (1, "#8EE05A")], rough=0.45, sheen=0.25)
    add_fog(bush_m, FOG, 22, 75, 0.5)
    lt = leaf_template("oval", 1.0, 0.45, fold=0.25, droop=0.15, nu=7, nv=9)
    mbB, hibs = MeshBuilder(), MeshBuilder()
    for (x, y, r) in [(-2.6, 1.6, 0.8), (-4.4, 3.4, 1.05), (3.6, 1.2, 0.85), (5.0, 3.8, 1.15),
                      (-1.8, 5.2, 0.95), (2.8, 6.2, 1.0), (-6.4, 7.5, 1.4), (6.6, 8.2, 1.5), (0.6, 9.0, 1.2)]:
        z = float(h(np.array([x]), np.array([y]))[0])
        leaf_ball(mbB, (x, y, z + r * 0.6), r, int(260 * r), lt, 0, size=0.22 + 0.08 * r)
        for k in range(int(6 * r)):
            p_ = fib_sphere(40)[R().integers(40)]
            if p_[2] < -0.1:
                continue
            loc = np.array([x, y, z + r * 0.6]) + p_ * r * np.array([1, 1, 0.85]) * 1.02
            M = look_matrix(loc, p_ + np.array([0, -0.4, 0.3]), scale=R().uniform(1.0, 1.5))
            M = M @ np.array(Matrix.Rotation(math.pi / 2, 4, "Y"))
            _add_multi(hibs, hib_tpl, np.array(hib_mb.mi), M, hib_pal[R().integers(len(hib_pal))])
    mbB.build("F_Bushes", coll, [bush_m])
    hibs.build("F_HibiscusBlooms", coll, [hib_pet, hib_st, hib_st])

    # ferns along the pond bank (B, brighter greens)
    fern_m = attr_color_mat("F_Fern", [(0, "#1E5A14"), (0.5, "#4AA22A"), (1, "#B4E05A")], rough=0.45,
                            sheen=0.3, translucent=0.3)
    fern_tpl = frond_template(1.0, pairs=18, leaflet=0.2, leaflet_w=0.32, droop=0.55, kind="oval")
    mbFern = MeshBuilder()
    for (x, y) in [(-4.4, -0.6), (-3.0, 0.4), (2.6, -0.5), (3.9, -1.4), (-5.0, -2.6), (1.0, 1.6)]:
        z = float(h(np.array([x]), np.array([y]))[0])
        n = R().integers(7, 11)
        for j in range(n):
            a = 2 * np.pi * j / n + R().uniform(-0.3, 0.3)
            mbFern.add(fern_tpl, look_matrix((x, y, z), (math.cos(a), math.sin(a), R().uniform(0.5, 1.2)),
                                             scale=R().uniform(0.6, 1.0)), 0, tint_var(0.15, 0.08))
    mbFern.build("F_Ferns", coll, [fern_m])

    # framing tropical leaves (A/B)
    big_m = leaf_mat("F_BigLeaf", [(0, "#14701C"), (0.5, "#2FA43A"), (1, "#7AD85A")], rough=0.4,
                     sheen=0.15, translucent=0.3)
    stem2 = mat("F_LeafStem", "#2E8A22", rough=0.5)
    mbF = MeshBuilder()
    tropical_plant(mbF, (-3.4, -4.4, h(-3.4, -4.4)), "heart", 5, 1.3, 0, spread=1.0, up=(0.4, 1.1),
                   stem_mi=1, droop=0.12)
    tropical_plant(mbF, (3.6, -3.8, h(3.6, -3.8)), "banana", 6, 1.5, 0, spread=0.9, up=(0.5, 1.2),
                   stem_mi=1, droop=0.3)
    tropical_plant(mbF, (-4.9, 1.6, h(-4.9, 1.6)), "banana", 7, 2.1, 0, stem_mi=1)
    tropical_plant(mbF, (5.0, 2.2, h(5.0, 2.2)), "heart", 7, 1.4, 0, stem_mi=1)
    mbF.build("F_TropicalLeaves", coll, [big_m, stem2])

    # cartoon trees + palms (A) - layered depth, crowns framing the top corners
    bark = gradient_mat("F_Bark", [(0, "#6B3E1E"), (1, "#A8693A")], axis="Z", lo=0, hi=4,
                        rough=0.7, bump=(8, 0.25, 3, "wave"))
    crown = gradient_mat("F_Crown", [(0, "#1E7A1E"), (0.55, "#47B52C"), (1, "#A6EC55")], axis="Z",
                         coord="Object", lo=2.0, hi=6.5, rough=0.5, sheen=0.5, bump=(9, 0.55, 2, "voronoi"),
                         noise_mix=0.25, noise_scale=1.5)
    for m_ in (bark, crown):
        add_fog(m_, FOG, 22, 75, 0.5)
    for i, (x, y, ht, cr) in enumerate([(-7.4, 9.5, 3.2, 2.2), (8.0, 10.5, 3.4, 2.4), (-11.5, 14, 3.6, 2.7),
                                         (12, 15, 3.6, 2.6), (-6.0, 18.5, 3.4, 2.4), (7.0, 19.5, 3.6, 2.5)]):
        z = float(h(np.array([x]), np.array([y]))[0])
        canopy_tree(coll, f"F_Tree_{i}", (x, y, z), ht, cr, bark, crown, bend=R().uniform(-0.5, 0.5), puffs=11)
    palm_bark = gradient_mat("F_PalmBark", [(0, "#8A5A2B"), (1, "#C99A5E")], axis="Z", lo=0, hi=5,
                             rough=0.7, bump=(14, 0.4, 2, "wave"))
    frond_m = attr_color_mat("F_Frond", [(0, "#1D7A1F"), (0.5, "#3DB52C"), (1, "#9BE65A")],
                             rough=0.45, sheen=0.3, translucent=0.15)
    nut_m = mat("F_Coconut", "#6B4423", rough=0.5)
    for m_ in (palm_bark, frond_m):
        add_fog(m_, FOG, 22, 75, 0.5)
    for i, (x, y, ht, lean) in enumerate([(-4.8, 6.5, 3.4, (-0.6, 0.2)), (5.2, 7.5, 3.6, (0.7, 0.3)),
                                          (8.6, 12.5, 4.4, (-0.5, 0)), (-9.0, 12, 4.6, (0.6, 0))]):
        z = float(h(np.array([x]), np.array([y]))[0])
        palm_tree(coll, f"F_Palm_{i}", (x, y, z), ht, lean, palm_bark, frond_m, nut_m)

    # magical touches (B), daylight version: soft sun shafts + floating sparkle motes
    sun_dir = (0.28, -0.77, -0.574)
    light_shafts(coll, "F_SunShafts", sun_dir, [(-1.6, 3.0, 0.45), (0.9, 3.8, 0.55), (-3.2, 5.0, 0.4),
                                                 (2.6, 5.5, 0.4)], strength=1.1, color="#FFE7B0")
    sparkle = mat("F_Sparkle", "#FFF4C8", emit=9.0)
    mbS = MeshBuilder()
    pts = np.c_[R().uniform(-4, 4, 70), R().uniform(-1.0, 5, 70), R().uniform(0.5, 2.8, 70)]
    mbS.add_many(sphere_template(8, 4), mats_from(pts, scale=R().uniform(0.006, 0.012, 70)), 0)
    mbS.build("F_Sparkles", coll, [sparkle])

    cloud_m = mat("F_Cloud", "#FFFFFF", rough=0.9, sss=0.3, sss_radius=(1, 1, 1), emit=0.25)
    clouds(coll, [((-14, 48, 13), 2.6), ((3, 55, 16), 3.4), ((17, 46, 12), 2.4), ((-30, 60, 15), 3.0)], cloud_m)
    wing_ms = [attr_color_mat(f"F_Wing{i}", c, rough=0.35, sheen=0.4, emit=0.1) for i, c in enumerate(
        [[(0, "#FF7A00"), (1, "#FFD23F")], [(0, "#E0218A"), (1, "#FFA6D8")], [(0, "#2D6BFF"), (1, "#8FE3FF")]])]
    butterflies(coll, [((-1.5, -1.2, 1.3), 0.4, 0.45, 0.12, 0), ((1.7, -0.6, 1.6), -0.3, 0.7, 0.11, 1),
                       ((-2.6, 1.6, 1.9), 0.2, 0.3, 0.1, 2)], wing_ms)

    # warm daylight: sun from back-left (cinematic rim + soft shadows), bright front fill
    lib.world_hdri_plus_backdrop(sc, HDRI / "kloofendal_48d_partly_cloudy_puresky_1k.hdr", 0.6,
                                 [(0.0, "#E6F6FF"), (0.04, "#86CFFF"), (0.18, "#3597F2"), (0.5, "#1A63D6")],
                                 rotate_z=math.radians(120))
    light("F_Sun", coll, "SUN", (0, 0, 10), 4.6, color=(1.0, 0.90, 0.74), size=math.radians(4.0),
          rot=(math.radians(55), 0, math.radians(200)))
    for nm, loc, e, col, size, tgt in (("F_Fill", (-1.6, -4.0, 2.2), 260, (1.0, 0.96, 0.90), 3.5, (0.25, 0.4, 0.95)),
                                        ("F_Rim", (2.2, 2.8, 2.4), 300, (1.0, 0.85, 0.65), 1.8, (0.25, 0.45, 1.0))):
        light(nm, coll, "AREA", loc, e, color=col, size=size, target=tgt)
        bpy.data.lights[PREFIX + nm].shape = "DISK"
    return dict(elephant=(0.25, 0.45, h(0.25, 0.45)), camera=(-0.8, -4.85, 1.25),
                target=(0.25, 0.3, 0.8), lens=40, fstop=2.8, look="AgX - Punchy", exposure=0.15,
                bloom=0.35, bloom_threshold=1.0, volumes=False, angle_offset=0.32, samples=80,
                height_fn=h, pond=(pond_c, pond_r))


# ==========================================================================
# STYLE G - open jungle DANCE STAGE (style F look, short lawn, party bunting)
# ==========================================================================
def build_G(sc, coll):
    lib.seed(505)
    FOG = "#CBEAF8"

    def h(X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        z = 0.03 * np.sin(0.6 * X + 0.3) * np.cos(0.5 * Y)
        z += 3.0 * smooth(12, 28, Y) * (0.65 + 0.35 * np.sin(0.16 * X + 0.4))
        z += 1.2 * smooth(8, 14, np.abs(X)) * smooth(-3, 8, Y)
        return z

    path = [(0.5, -18), (0.3, -12), (-0.4, -7.5), (0.1, -4.6), (0.0, -3.0)]      # entrance path to the stage
    on_path = lambda X, Y: path_distance(path, X, Y) < 0.55
    gm = gradient_mat("G_Ground", [(0, "#3E9A1C"), (0.45, "#5CC22A"), (1, "#8BDB3A")], axis="Z", lo=-0.2,
                      hi=2.5, noise_mix=0.3, noise_scale=0.8, rough=0.8, sheen=0.3)
    nt, b = gm.node_tree, lib.bsdf_of(gm)
    at = lib.node(nt, "ShaderNodeAttribute", attribute_name="path")
    mx = lib.node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(at.outputs["Fac"], mx.inputs["Factor"])
    nt.links.new(b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
    mx.inputs[7].default_value = (*srgb("#F2C98A"), 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    add_fog(gm, FOG, 22, 75, 0.5)
    ground("G_Ground", coll, h, [gm], size=(90, 80), center=(0, 15), res=(240, 220),
           attrs={"path": lambda X, Y: 1 - smooth(0.32, 0.55, path_distance(path, X, Y))})
    stage_r = 4.2
    grass_m = attr_color_mat("G_Grass", [(0, "#2F8A12"), (0.6, "#63C92C"), (1, "#B6EE58")], rough=0.6,
                             sheen=0.4, translucent=0.15)
    add_fog(grass_m, FOG, 22, 75, 0.5)
    in_stage = lambda X, Y: np.hypot(X, (Y - 0.6) * 1.25) < stage_r
    grass_field(coll, "G_Lawn", h, 30000, (-4.5, 4.5), (-3.0, 4.2), in_stage, grass_m,
                height=(0.025, 0.05), width=0.012, bend=0.2)            # short lawn: feet visible
    grass_field(coll, "G_Grass", h, 52000, (-9, 9), (-16, 10), lambda X, Y: ~in_stage(X, Y) & ~on_path(X, Y), grass_m,
                height=(0.07, 0.18), width=0.014, bend=0.3)

    # flower border around the stage
    pet_m = attr_color_mat("G_DaisyPetal", [(0, "#FFFFFF"), (1, "#FFFFFF")], rough=0.45, sheen=0.3)
    mid_m = mat("G_DaisyMid", "#FFC21A", rough=0.5, bump=(60, 0.3))
    stem_m = mat("G_Stem", "#3C9E1E", rough=0.6)
    pal = [srgb(c) for c in ("#FFFFFF", "#FF4FA3", "#9A6BFF", "#FFD21F", "#FF7A2E", "#3FB8FF")]
    ring = lambda X, Y: np.abs(np.hypot(X, (Y - 0.6) * 1.25) - (stage_r + 0.5)) < 0.55
    ring_or_path = lambda X, Y: ring(X, Y) | ((np.abs(path_distance(path, X, Y) - 0.85) < 0.3) & (Y < -3.4))
    flowers_scatter(coll, "G_Daisies", h, daisy_template(), 480, (-6, 6), (-16, 6), ring_or_path,
                    [pet_m, mid_m, stem_m], scale=(1.2, 2.0), stem=(0.08, 0.22), palette=pal, face_up=0.55)

    # bushes with hibiscus, palms and puffy trees framing the stage (style F assets)
    hib_tpl, hib_mb = hibiscus_template()
    hib_pet = attr_color_mat("G_Hibiscus", [(0, "#B5003D"), (0.35, "#FF2E6E"), (1, "#FF8FB0")], rough=0.4,
                             sheen=0.4, translucent=0.2)
    hib_st = mat("G_HibStamen", "#FFE15A", rough=0.4)
    bush_m = leaf_mat("G_BushLeaf", [(0, "#1F7A1A"), (0.5, "#3FAE2A"), (1, "#8EE05A")], rough=0.45, sheen=0.25)
    add_fog(bush_m, FOG, 22, 75, 0.5)
    lt = leaf_template("oval", 1.0, 0.45, fold=0.25, droop=0.15, nu=7, nv=9)
    mbB, hibs = MeshBuilder(), MeshBuilder()
    for (x, y, r) in [(-5.4, 2.4, 1.0), (5.6, 2.8, 1.1), (-3.8, 5.6, 1.1), (4.0, 6.0, 1.2), (-7.5, 7.5, 1.5),
                      (7.8, 8.0, 1.5), (0.0, 7.8, 1.3), (-6.2, -1.2, 0.8), (6.4, -0.8, 0.8)]:
        z = float(h(np.array([x]), np.array([y]))[0])
        leaf_ball(mbB, (x, y, z + r * 0.6), r, int(240 * r), lt, 0, size=0.22 + 0.08 * r)
        for k in range(int(6 * r)):
            p_ = fib_sphere(40)[R().integers(40)]
            if p_[2] < -0.1:
                continue
            loc = np.array([x, y, z + r * 0.6]) + p_ * r * np.array([1, 1, 0.85]) * 1.02
            M = look_matrix(loc, p_ + np.array([0, -0.4, 0.3]), scale=R().uniform(1.0, 1.5)) @ \
                np.array(Matrix.Rotation(math.pi / 2, 4, "Y"))
            _add_multi(hibs, hib_tpl, np.array(hib_mb.mi), M, (1, 1, 1))
    mbB.build("G_Bushes", coll, [bush_m])
    hibs.build("G_HibiscusBlooms", coll, [hib_pet, hib_st, hib_st])
    bark = gradient_mat("G_Bark", [(0, "#6B3E1E"), (1, "#A8693A")], axis="Z", lo=0, hi=4, rough=0.7,
                        bump=(8, 0.25, 3, "wave"))
    crown = gradient_mat("G_Crown", [(0, "#1E7A1E"), (0.55, "#47B52C"), (1, "#A6EC55")], axis="Z",
                         coord="Object", lo=2.0, hi=6.5, rough=0.5, sheen=0.5, bump=(9, 0.55, 2, "voronoi"),
                         noise_mix=0.25, noise_scale=1.5)
    palm_bark = gradient_mat("G_PalmBark", [(0, "#8A5A2B"), (1, "#C99A5E")], axis="Z", lo=0, hi=5, rough=0.7,
                             bump=(14, 0.4, 2, "wave"))
    frond_m = attr_color_mat("G_Frond", [(0, "#1D7A1F"), (0.5, "#3DB52C"), (1, "#9BE65A")], rough=0.45,
                             sheen=0.3, translucent=0.15)
    nut_m = mat("G_Coconut", "#6B4423", rough=0.5)
    for m_ in (bark, crown, palm_bark, frond_m):
        add_fog(m_, FOG, 22, 75, 0.5)
    for i, (x, y, ht, cr) in enumerate([(-9.5, 10.5, 3.4, 2.4), (9.8, 11.5, 3.6, 2.5), (-4.5, 16, 3.6, 2.6),
                                         (5.0, 17, 3.6, 2.6), (-13, 15, 3.8, 2.8), (13, 16, 3.8, 2.8)]):
        canopy_tree(coll, f"G_Tree_{i}", (x, y, float(h(np.array([x]), np.array([y]))[0])), ht, cr, bark, crown,
                    bend=R().uniform(-0.5, 0.5), puffs=11)
    palms = [(-5.0, 3.6, 3.8, (0.5, 0.1)), (5.2, 3.9, 4.0, (-0.5, 0.1))]
    for i, (x, y, ht, lean) in enumerate(palms):
        palm_tree(coll, f"G_Palm_{i}", (x, y, float(h(np.array([x]), np.array([y]))[0])), ht, lean, palm_bark,
                  frond_m, nut_m)

    # party bunting strung between the two palms
    flag_cols = ["#FF4B4B", "#FF9F1C", "#FFE23F", "#5BD15B", "#3FA9FF", "#9A6BFF", "#FF5FB0"]
    flag_m = [mat(f"G_Flag{i}", c, rough=0.6, sheen=0.3, sss=0.15) for i, c in enumerate(flag_cols)]
    rope_m = mat("G_Rope", "#F4E7C8", rough=0.8)
    a_ = np.array([palms[0][0] + palms[0][3][0] * 0.8, palms[0][1], palms[0][2] * 0.78])
    b_ = np.array([palms[1][0] + palms[1][3][0] * 0.8, palms[1][1], palms[1][2] * 0.78])
    mbR, mbF = MeshBuilder(), MeshBuilder()
    for row, sag in ((0, 0.9), (1, 1.4)):
        tt = np.linspace(0, 1, 60)
        P = a_[None] + (b_ - a_)[None] * tt[:, None] - np.c_[0 * tt, 0 * tt, sag * 4 * tt * (1 - tt)] + \
            np.array([0, 0.4 * row, -0.35 * row])
        mbR.add(path_tube_template(P, np.full(60, 0.012), seg=6, caps=False), np.eye(4), 0)
        tri = T([(-0.11, 0, 0), (0.11, 0, 0), (0, 0, -0.26)], [(0, 1, 2)], [(0, 0), (1, 0), (0.5, 1)])
        tri2 = T([(-0.11, 0, 0), (0.11, 0, 0), (0, 0, -0.26)], [(0, 2, 1)], [(0, 0), (1, 0), (0.5, 1)])
        for k, i in enumerate(range(3, 57, 3)):
            M = lib.mat4(P[i], (0, 0, 0), 1.0)
            mbF.add(tri, M, (k + row) % len(flag_cols))
            mbF.add(tri2, M, (k + row) % len(flag_cols))
    mbR.build("G_BuntingRope", coll, [rope_m])
    mbF.build("G_BuntingFlags", coll, flag_m, smooth=False)

    cloud_m = mat("G_Cloud", "#FFFFFF", rough=0.9, sss=0.3, sss_radius=(1, 1, 1), emit=0.25)
    clouds(coll, [((-14, 48, 13), 2.6), ((3, 55, 16), 3.4), ((17, 46, 12), 2.4)], cloud_m)
    wing_ms = [attr_color_mat(f"G_Wing{i}", c, rough=0.35, sheen=0.4, emit=0.1) for i, c in enumerate(
        [[(0, "#FF7A00"), (1, "#FFD23F")], [(0, "#E0218A"), (1, "#FFA6D8")]])]
    butterflies(coll, [((-3.4, 0.0, 1.6), 0.3, 0.5, 0.12, 0), ((3.5, 0.6, 1.9), -0.3, 0.7, 0.11, 1)], wing_ms)
    light_shafts(coll, "G_SunShafts", (0.28, -0.77, -0.574), [(-2.2, 4.0, 0.5), (1.8, 4.6, 0.5)], strength=0.9,
                 color="#FFE7B0")
    lib.world_hdri_plus_backdrop(sc, HDRI / "kloofendal_48d_partly_cloudy_puresky_1k.hdr", 0.65,
                                 [(0.0, "#E6F6FF"), (0.04, "#86CFFF"), (0.18, "#3597F2"), (0.5, "#1A63D6")],
                                 rotate_z=math.radians(120))
    light("G_Sun", coll, "SUN", (0, 0, 10), 4.8, color=(1.0, 0.88, 0.70), size=math.radians(5.0),
          rot=(math.radians(52), 0, math.radians(205)))
    for nm, loc, e, col, size in (("G_Fill", (-1.0, -6.0, 3.0), 700, (1.0, 0.96, 0.9), 6.0),
                                   ("G_Rim", (2.0, 4.0, 3.0), 400, (1.0, 0.85, 0.65), 3.0)):
        light(nm, coll, "AREA", loc, e, color=col, size=size, target=(0, 0.6, 0.6))
        bpy.data.lights[PREFIX + nm].shape = "DISK"
    return dict(camera=(0.0, -6.6, 1.55), target=(0.0, 0.55, 0.65), lens=32, fstop=4.0, look="AgX - Punchy",
                exposure=0.15, bloom=0.3, bloom_threshold=1.0, volumes=False, samples=80, height_fn=h)


BUILDERS = {"A": build_A, "B": build_B, "C": build_C, "F": build_F, "G": build_G}
NAMES = {"A": "style_A_premium_preschool_cartoon", "B": "style_B_cinematic_magical_jungle",
         "C": "style_C_cute_3d_toy_world", "F": "final_style_F_production_preview"}
