"""
Shared look-development toolkit (Blender 5.x, EEVEE).

* render settings come from timeline.json (NOT the outdated config.json)
* MeshBuilder: merges thousands of leaves / blades / petals into ONE mesh
  (fast to build, light on memory - important on an 8 GB M1)
* organic templates: leaves, petals, fern fronds, grass blades
* metaball "clay" blobs converted to smooth meshes
* procedural materials, HDRI world (light-only), compositor bloom
"""
import json
import math
import warnings
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "LD_"
rng = np.random.default_rng(11)


def seed(n):
    global rng
    rng = np.random.default_rng(n)


# --------------------------------------------------------------------------
# timeline.json render settings
# --------------------------------------------------------------------------
DEFAULT_RENDER = {"engine": "BLENDER_EEVEE", "width": 1280, "height": 720, "fps": 24}


def timeline_render():
    """Render settings from timeline.json (built by pipeline/build_timeline.py);
    sensible defaults when no timeline has been generated yet."""
    path = ROOT / "timeline.json"
    if not path.exists():
        return dict(DEFAULT_RENDER)
    return json.loads(path.read_text())["render"]


# --------------------------------------------------------------------------
# scene
# --------------------------------------------------------------------------
def new_scene(name):
    old = bpy.data.scenes.get(name)
    if old:
        for ob in list(old.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        if len(bpy.data.scenes) > 1:
            bpy.data.scenes.remove(old)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.metaballs,
                 bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.node_groups,
                 bpy.data.images, bpy.data.textures):
        for b in list(coll):
            if b.name.startswith(PREFIX) and b.users == 0:
                coll.remove(b)
    sc = bpy.data.scenes.new(name)
    if bpy.context.window is not None:
        bpy.context.window.scene = sc
    return sc


def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def collection(sc, name):
    c = bpy.data.collections.new(PREFIX + name)
    sc.collection.children.link(c)
    return c


def empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    ob = bpy.data.objects.new(PREFIX + name, None)
    ob.location, ob.rotation_euler, ob.parent = loc, rot, parent
    return link(ob, coll)


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------
def _tree(mat_or_world):
    if mat_or_world.node_tree is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mat_or_world.use_nodes = True
    return mat_or_world.node_tree


def bsdf_of(mat):
    for n in _tree(mat).nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n


def setin(node, name, val):
    if name in node.inputs:
        node.inputs[name].default_value = val


def srgb(hexstr):
    """'#RRGGBB' -> linear RGB tuple."""
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def mat(name, color, rough=0.5, sss=0.0, sss_radius=(1, 0.4, 0.25), sheen=0.0,
        coat=0.0, coat_rough=0.05, emit=0.0, spec=0.5, metal=0.0, transmission=0.0,
        alpha=1.0, bump=None):
    """Principled material. color: hex string or linear tuple."""
    m = bpy.data.materials.new(PREFIX + name)
    c = srgb(color) if isinstance(color, str) else color
    b = bsdf_of(m)
    setin(b, "Base Color", (*c, 1))
    setin(b, "Roughness", rough)
    setin(b, "Specular IOR Level", spec)
    setin(b, "Metallic", metal)
    if sss:
        setin(b, "Subsurface Weight", sss)
        setin(b, "Subsurface Radius", sss_radius)
        setin(b, "Subsurface Scale", 0.08)
    if sheen:
        setin(b, "Sheen Weight", sheen)
        setin(b, "Sheen Roughness", 0.35)
    if coat:
        setin(b, "Coat Weight", coat)
        setin(b, "Coat Roughness", coat_rough)
    if emit:
        setin(b, "Emission Color", (*c, 1))
        setin(b, "Emission Strength", emit)
    if transmission:
        setin(b, "Transmission Weight", transmission)
    if alpha < 1:
        setin(b, "Alpha", alpha)
    if bump:
        add_noise_bump(m, *bump)
    m.diffuse_color = (*c, 1)
    return m


def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        if k in n.inputs:
            n.inputs[k].default_value = v
        else:
            setattr(n, k, v)
    return n


def add_noise_bump(m, scale=30.0, strength=0.15, detail=4.0, kind="noise"):
    nt = _tree(m)
    b = bsdf_of(m)
    if kind == "voronoi":
        tex = node(nt, "ShaderNodeTexVoronoi", Scale=scale)
        out = tex.outputs["Distance"]
    elif kind == "wave":
        tex = node(nt, "ShaderNodeTexWave", Scale=scale, Distortion=3.0)
        tex.bands_direction = "Z"
        tc = node(nt, "ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        out = tex.outputs["Fac"]
    else:
        tex = node(nt, "ShaderNodeTexNoise", Scale=scale, Detail=detail)
        out = tex.outputs["Fac"]
    bn = node(nt, "ShaderNodeBump", Strength=strength, Distance=0.02)
    nt.links.new(out, bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return bn


def ramp(nt, stops, interp="LINEAR"):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.interpolation = interp
    els = r.color_ramp.elements
    def col(c):
        c = srgb(c) if isinstance(c, str) else c
        return (*c, 1) if len(c) == 3 else c
    els[0].position, els[0].color = stops[0][0], col(stops[0][1])
    els[1].position, els[1].color = stops[-1][0], col(stops[-1][1])
    for p, c in stops[1:-1]:
        e = els.new(p)
        e.color = col(c)
    return r


def attr_color_mat(name, stops, rough=0.5, sheen=0.0, sss=0.0, attr_t="t",
                   tint_attr="tint", emit=0.0, coat=0.0, translucent=0.0):
    """Material whose colour = ramp(attribute t) * tint attribute (per-instance
    variation written by MeshBuilder). Used for grass, leaves, petals."""
    m = mat(name, stops[len(stops) // 2][1], rough=rough, sheen=sheen, sss=sss, coat=coat)
    nt = _tree(m)
    b = bsdf_of(m)
    at = node(nt, "ShaderNodeAttribute", attribute_name=attr_t)
    tn = node(nt, "ShaderNodeAttribute", attribute_name=tint_attr)
    r = ramp(nt, stops)
    mix = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(at.outputs["Fac"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], mix.inputs[6])
    nt.links.new(tn.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    if emit:
        nt.links.new(mix.outputs[2], b.inputs["Emission Color"])
        setin(b, "Emission Strength", emit)
    if translucent:
        # thin-leaf look: a little light passes through
        setin(b, "Subsurface Weight", translucent)
        setin(b, "Subsurface Scale", 0.02)
    return m


def leaf_mat(name, stops, rough=0.4, vein=True, sheen=0.15, translucent=0.15, coat=0.0):
    """Leaf colour from attributes + lighter midrib and veins from UVs."""
    m = attr_color_mat(name, stops, rough=rough, sheen=sheen, translucent=translucent,
                       coat=coat)
    if not vein:
        return m
    nt = _tree(m)
    b = bsdf_of(m)
    uv = node(nt, "ShaderNodeUVMap")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs[0])
    # midrib: |u| small
    absu = node(nt, "ShaderNodeMath", operation="ABSOLUTE")
    nt.links.new(sep.outputs["X"], absu.inputs[0])
    rib = node(nt, "ShaderNodeMapRange")
    rib.inputs["From Min"].default_value, rib.inputs["From Max"].default_value = 0.02, 0.06
    rib.inputs["To Min"].default_value, rib.inputs["To Max"].default_value = 1.0, 0.0
    nt.links.new(absu.outputs[0], rib.inputs["Value"])
    # side veins: sin(v*k - |u|*k2)
    vv = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    vv.inputs[1].default_value = 7.0
    nt.links.new(absu.outputs[0], vv.inputs[0])
    nt.links.new(sep.outputs["Y"], vv.inputs[2])
    k = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    k.inputs[1].default_value = 38.0
    nt.links.new(vv.outputs[0], k.inputs[0])
    s = node(nt, "ShaderNodeMath", operation="SINE")
    nt.links.new(k.outputs[0], s.inputs[0])
    vein_mask = node(nt, "ShaderNodeMapRange")
    vein_mask.inputs["From Min"].default_value, vein_mask.inputs["From Max"].default_value = 0.85, 1.0
    vein_mask.inputs["To Max"].default_value = 0.35
    nt.links.new(s.outputs[0], vein_mask.inputs["Value"])
    tot = node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(rib.outputs[0], tot.inputs[0])
    nt.links.new(vein_mask.outputs[0], tot.inputs[1])
    old = b.inputs["Base Color"].links[0].from_socket
    light = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="SCREEN")
    nt.links.new(tot.outputs[0], light.inputs["Factor"])
    nt.links.new(old, light.inputs[6])
    light.inputs[7].default_value = (0.55, 0.65, 0.3, 1)
    nt.links.new(light.outputs[2], b.inputs["Base Color"])
    return m


def gradient_mat(name, stops, axis="Z", lo=0.0, hi=1.0, coord="Object", rough=0.5,
                 sheen=0.0, sss=0.0, coat=0.0, bump=None, noise_mix=0.0, noise_scale=3.0):
    """Colour ramp along an object-space axis (+ optional noise breakup)."""
    m = mat(name, stops[0][1], rough=rough, sheen=sheen, sss=sss, coat=coat, bump=bump)
    nt = _tree(m)
    b = bsdf_of(m)
    tc = node(nt, "ShaderNodeTexCoord")
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs[coord], sep.inputs[0])
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo, hi
    nt.links.new(sep.outputs[axis], mr.inputs["Value"])
    src = mr.outputs[0]
    if noise_mix:
        nz = node(nt, "ShaderNodeTexNoise", Scale=noise_scale, Detail=3.0)
        nt.links.new(tc.outputs[coord], nz.inputs["Vector"])
        add = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        add.inputs[1].default_value = noise_mix
        nt.links.new(nz.outputs["Fac"], add.inputs[0])
        nt.links.new(mr.outputs[0], add.inputs[2])
        sub = node(nt, "ShaderNodeMath", operation="SUBTRACT")
        sub.inputs[1].default_value = noise_mix * 0.5
        nt.links.new(add.outputs[0], sub.inputs[0])
        src = sub.outputs[0]
    r = ramp(nt, stops)
    nt.links.new(src, r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    return m


def add_fog(m, color, start, end, max_amount=0.85):
    """Aerial perspective: blend the surface toward `color` with view distance."""
    nt = _tree(m)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    surf = out.inputs["Surface"].links[0].from_socket
    cam = node(nt, "ShaderNodeCameraData")
    mr = node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = start, end
    mr.inputs["To Max"].default_value = max_amount
    nt.links.new(cam.outputs["View Distance"], mr.inputs["Value"])
    em = node(nt, "ShaderNodeEmission", Strength=1.0)
    em.inputs["Color"].default_value = (*(srgb(color) if isinstance(color, str) else color), 1)
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(mr.outputs[0], mix.inputs[0])
    nt.links.new(surf, mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


# --------------------------------------------------------------------------
# geometry templates: dict(v=(N,3) float, f=list of tuples, uv=(N,2), t=(N,))
# --------------------------------------------------------------------------
def T(v, f, uv=None, t=None):
    v = np.asarray(v, float)
    n = len(v)
    return {"v": v, "f": f,
            "uv": np.zeros((n, 2)) if uv is None else np.asarray(uv, float),
            "t": np.zeros(n) if t is None else np.asarray(t, float)}


def grid_faces(nu, nv, offset=0):
    f = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = offset + j * nu + i
            f.append((a, a + 1, a + nu + 1, a + nu))
    return f


def leaf_template(kind="oval", length=1.0, width=0.35, fold=0.15, droop=0.25, nu=7, nv=14,
                  twist=0.0, wave=0.0):
    """Leaf lying along +X, width along Y, normal +Z. u in [-1,1], v in [0,1]."""
    us = np.linspace(-1, 1, nu)
    vs = np.linspace(0, 1, nv)
    V, U = np.meshgrid(vs, us, indexing="ij")
    if kind == "banana":
        w = np.sin(np.pi * np.clip(V, 0, 1)) ** 0.45 * (1 - 0.35 * V ** 4)
        x0 = V * length
    elif kind == "heart":                      # alocasia / philodendron: lobes behind the stem
        w = np.sin(np.pi * V) ** 0.55 * (1.0 - 0.25 * V)
        x0 = (V - 0.22) * length
    elif kind == "petal":
        w = np.sin(np.pi * np.clip(V * 0.62, 0, 1)) ** 0.8 + 0.05
        x0 = V * length
    elif kind == "blade":
        w = (1 - V) ** 0.9 * 0.9 + 0.02
        x0 = V * length
    elif kind == "round":                      # lily pad / round leaf (polar)
        ang = U * np.pi * 0.95
        r = V * length
        X = r * np.cos(ang)
        Y = r * np.sin(ang)
        Z = -droop * V ** 2 + wave * np.sin(6 * ang) * V
        v = np.stack([X, Y, Z], -1).reshape(-1, 3)
        uv = np.stack([U * V, V], -1).reshape(-1, 2)
        return T(v, [f[::-1] for f in grid_faces(nu, nv)], uv, V.reshape(-1))   # normals +Z
    else:                                      # oval
        w = np.sin(np.pi * V) ** 0.7
        x0 = V * length
    Y = U * w * width
    Z = -fold * np.abs(U) * w * width - droop * V ** 2 * length
    if wave:
        Z = Z + wave * np.sin(V * 18 + U * 2) * np.abs(U) * width
    X = x0.copy()
    if twist:
        a = twist * V
        Y, Z = Y * np.cos(a) - Z * np.sin(a), Y * np.sin(a) + Z * np.cos(a)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    uv = np.stack([U * w, V], -1).reshape(-1, 2)
    return T(v, [f[::-1] for f in grid_faces(nu, nv)], uv, V.reshape(-1))   # normals +Z (upper side)


def blade_template(length=1.0, width=0.03, bend=0.3, segs=4):
    vs = np.linspace(0, 1, segs + 1)
    v, uv, t = [], [], []
    for s in vs:
        w = width * (1 - s) ** 0.8
        y = bend * s ** 2 * length
        z = s * length
        v += [(-w, y, z), (w, y, z)]
        uv += [(-1, s), (1, s)]
        t += [s, s]
    f = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(segs)]
    return T(v, f, uv, t)


def bm_template(make, **kw):
    bm = bmesh.new()
    make(bm, **kw)
    v = np.array([vv.co[:] for vv in bm.verts])
    f = [tuple(vv.index for vv in face.verts) for face in bm.faces]
    bm.free()
    t = (v[:, 2] - v[:, 2].min()) / (np.ptp(v[:, 2]) + 1e-9)
    return T(v, f, None, t)


def sphere_template(u=16, v=8, r=1.0):
    return bm_template(lambda bm: bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r))


def ico_template(sub=2, r=1.0):
    return bm_template(lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r))


def cyl_template(seg=10, r1=1.0, r2=1.0, depth=1.0):
    t = bm_template(lambda bm: bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False,
                                                     segments=seg, radius1=r1, radius2=r2,
                                                     depth=depth))
    t["v"][:, 2] += depth / 2       # base at z=0
    return t


def mat4(loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    s = scale if hasattr(scale, "__len__") else (scale,) * 3
    m = Matrix.LocRotScale(Vector(tuple(float(x) for x in loc)),
                           Matrix.Rotation(rot[2], 3, "Z") @ Matrix.Rotation(rot[1], 3, "Y") @
                           Matrix.Rotation(rot[0], 3, "X"), Vector(tuple(float(x) for x in s)))
    return np.array(m)


def look_matrix(loc, direction, up=(0, 0, 1), scale=1.0, roll=0.0):
    """Matrix whose +X axis points along `direction` (for leaves/fronds)."""
    d = Vector(direction).normalized()
    upv = Vector(up)
    if abs(d.dot(upv)) > 0.98:
        upv = Vector((0, 1, 0))
    y = upv.cross(d).normalized()
    z = d.cross(y).normalized()
    rot = Matrix((d, y, z)).transposed()
    if roll:
        rot = rot @ Matrix.Rotation(roll, 3, "X")
    s = scale if hasattr(scale, "__len__") else (scale,) * 3
    m = rot.to_4x4() @ Matrix.Diagonal((*s, 1))
    m.translation = Vector(loc)
    return np.array(m)


class MeshBuilder:
    """Accumulate transformed templates; emit one mesh object (or template)."""

    def __init__(self):
        self.v, self.f, self.uv, self.t, self.tint, self.mi = [], [], [], [], [], []
        self.n = 0

    def add(self, tpl, M, mat_index=0, tint=(1, 1, 1)):
        v = tpl["v"]
        h = np.c_[v, np.ones(len(v))] @ np.asarray(M).T
        self.v.append(h[:, :3])
        self.f.extend(tuple(i + self.n for i in face) for face in tpl["f"])
        self.uv.append(tpl["uv"])
        self.t.append(tpl["t"])
        self.tint.append(np.tile(tint, (len(v), 1)))
        self.mi.extend([mat_index] * len(tpl["f"]))
        self.n += len(v)

    def add_many(self, tpl, Ms, mat_index=0, tints=None):
        """Vectorised: add N copies of a template, Ms shape (N,4,4)."""
        Ms = np.asarray(Ms)
        N, n = len(Ms), len(tpl["v"])
        if N == 0:
            return
        vh = np.c_[tpl["v"], np.ones(n)]
        V = np.einsum("kij,nj->kni", Ms, vh)[..., :3].reshape(-1, 3)
        self.v.append(V)
        lens = {len(f) for f in tpl["f"]}
        if len(lens) == 1:
            F = np.asarray(tpl["f"])
            allF = F[None] + (self.n + np.arange(N) * n)[:, None, None]
            self.f.extend(allF.reshape(-1, F.shape[1]).tolist())
        else:
            for k in range(N):
                off = self.n + k * n
                self.f.extend([tuple(i + off for i in face) for face in tpl["f"]])
        self.uv.append(np.tile(tpl["uv"], (N, 1)))
        self.t.append(np.tile(tpl["t"], N))
        if tints is None:
            tints = np.ones((N, 3))
        self.tint.append(np.repeat(np.asarray(tints, float), n, axis=0))
        self.mi.extend([mat_index] * (len(tpl["f"]) * N))
        self.n += N * n

    def template(self):
        return T(np.vstack(self.v), list(self.f), np.vstack(self.uv), np.concatenate(self.t))

    def build(self, name, coll, mats, smooth=True):
        me = bpy.data.meshes.new(PREFIX + name)
        verts = np.vstack(self.v)
        me.from_pydata(verts.tolist(), [], self.f)
        me.update()
        uvs = np.vstack(self.uv)
        lay = me.uv_layers.new(name="UVMap")
        loop_v = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", loop_v)
        lay.data.foreach_set("uv", uvs[loop_v].astype(np.float32).ravel())
        ta = me.attributes.new("t", "FLOAT", "POINT")
        ta.data.foreach_set("value", np.concatenate(self.t).astype(np.float32))
        ca = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
        tint = np.c_[np.vstack(self.tint), np.ones(self.n)]
        ca.data.foreach_set("color", tint.astype(np.float32).ravel())
        me.polygons.foreach_set("material_index", np.array(self.mi, dtype=np.int32))
        if smooth:
            me.shade_smooth()
        for m in mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(PREFIX + name, me)
        return link(ob, coll)


def jitter(base=1.0, amt=0.1):
    return base * (1 + rng.uniform(-amt, amt))


def tint_var(amt=0.12, hue=0.05):
    k = 1 + rng.uniform(-amt, amt)
    return (k * (1 + rng.uniform(-hue, hue)), k, k * (1 + rng.uniform(-hue, hue)))


# --------------------------------------------------------------------------
# metaball clay blobs -> smooth mesh
# --------------------------------------------------------------------------
def metaball_mesh(name, elements, coll, resolution=0.03, threshold=0.6, smooth_iter=6,
                  mats=(), floor=None):
    """elements: list of dicts(type, co, radius, size=(x,y,z), stiffness, rot)."""
    mb = bpy.data.metaballs.new(PREFIX + name + "_mb")
    mb.resolution = resolution
    mb.render_resolution = resolution
    mb.threshold = threshold
    for e in elements:
        el = mb.elements.new(type=e.get("type", "BALL"))
        el.co = e["co"]
        el.radius = e["radius"]
        el.stiffness = e.get("stiffness", 2.0)
        if "size" in e:
            el.size_x, el.size_y, el.size_z = e["size"]
        if "rot" in e:
            el.rotation = e["rot"]
        if e.get("negative"):
            el.use_negative = True
    tmp = bpy.data.objects.new(PREFIX + name + "_tmp", mb)
    bpy.context.scene.collection.objects.link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.metaballs.remove(mb)
    me.name = PREFIX + name
    if floor is not None:
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[:, 2] = np.maximum(co[:, 2], floor)
        me.vertices.foreach_set("co", co.ravel())
    me.shade_smooth()
    for m in mats:
        me.materials.append(m)
    ob = link(bpy.data.objects.new(PREFIX + name, me), coll)
    if smooth_iter:
        sm = ob.modifiers.new("smooth", "CORRECTIVE_SMOOTH")
        sm.iterations = smooth_iter
        sm.smooth_type = "LENGTH_WEIGHTED"
        sm.use_only_smooth = True
        sm.scale = 1.0
    return ob


def apply_modifiers(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = old.name
    if old.users == 0:
        bpy.data.meshes.remove(old)


def displaced_blob(name, coll, loc, scale, mats, sub=4, strength=0.25, noise=1.2, seed_=0):
    """Organic rock / bush / cloud: icosphere + noise displacement."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    me = bpy.data.meshes.new(PREFIX + name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    for m in mats:
        me.materials.append(m)
    ob = link(bpy.data.objects.new(PREFIX + name, me), coll)
    ob.location, ob.scale = loc, scale
    tex = bpy.data.textures.new(PREFIX + name + "_tex", "CLOUDS")
    tex.noise_scale = noise
    tex.noise_depth = 2
    d = ob.modifiers.new("disp", "DISPLACE")
    d.texture = tex
    d.strength = strength
    d.mid_level = 0.5
    d.texture_coords = "GLOBAL" if seed_ == 0 else "LOCAL"
    s = ob.modifiers.new("smooth", "SMOOTH")
    s.iterations = 2
    return ob


# --------------------------------------------------------------------------
# curves (stems, trunks, lashes)
# --------------------------------------------------------------------------
def tube(name, coll, pts, radii, bevel, material, res=10, caps=True, parent=None):
    cu = bpy.data.curves.new(PREFIX + name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = res
    cu.bevel_depth = bevel
    cu.bevel_resolution = 4
    cu.use_fill_caps = caps
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    sp.use_smooth = True
    for bp, co, r in zip(sp.bezier_points, pts, radii):
        bp.co = co
        bp.handle_left_type = bp.handle_right_type = "AUTO"
        bp.radius = r
    cu.materials.append(material)
    ob = link(bpy.data.objects.new(PREFIX + name, cu), coll)
    ob.parent = parent
    return ob


def catmull(points, n=40):
    """Smooth Catmull-Rom sampling through control points."""
    P = np.asarray(points, float)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    segs = len(P) - 3
    for s in range(segs):
        p0, p1, p2, p3 = P[s:s + 4]
        for t in np.linspace(0, 1, max(2, n // segs), endpoint=(s == segs - 1)):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


# --------------------------------------------------------------------------
# world, lights, camera, compositor, render
# --------------------------------------------------------------------------
def world_hdri_plus_backdrop(sc, hdri, strength, sky_stops, rotate_z=0.0, camera_sky=True,
                             sky_strength=1.0):
    """HDRI lights the scene; the camera sees a painted gradient sky instead."""
    w = bpy.data.worlds.new(PREFIX + "World")
    nt = _tree(w)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    bg_light = next(n for n in nt.nodes if n.type == "BACKGROUND")
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, rotate_z)
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdri), check_existing=True)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg_light.inputs["Color"])
    bg_light.inputs["Strength"].default_value = strength
    if not camera_sky:
        sc.world = w
        return w
    sep = node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    r = ramp(nt, sky_stops)
    nt.links.new(sep.outputs["Z"], r.inputs["Fac"])
    bg_cam = node(nt, "ShaderNodeBackground", Strength=sky_strength)
    nt.links.new(r.outputs["Color"], bg_cam.inputs["Color"])
    lp = node(nt, "ShaderNodeLightPath")
    mix = node(nt, "ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg_light.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    sc.world = w
    return w


def world_volume(w, density, color=(1, 1, 1), anisotropy=0.5):
    nt = _tree(w)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    v = node(nt, "ShaderNodeVolumePrincipled", Density=density, Anisotropy=anisotropy)
    v.inputs["Color"].default_value = (*color, 1)
    nt.links.new(v.outputs[0], out.inputs["Volume"])


def light(name, coll, kind, loc, energy, color=(1, 1, 1), size=0.5, target=None,
          rot=None, shadow=True):
    ld = bpy.data.lights.new(PREFIX + name, kind)
    ld.energy = energy
    ld.color = color
    if kind == "SUN":
        ld.angle = size
    elif kind in ("AREA",):
        ld.size = size
    else:
        ld.shadow_soft_size = size
    ld.use_shadow = shadow
    if hasattr(ld, "use_shadow_jitter"):
        ld.use_shadow_jitter = True
    ob = link(bpy.data.objects.new(PREFIX + name, ld), coll)
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    if target is not None:
        aim(ob, target)
    return ob


def aim(ob, target):
    d = Vector(target) - Vector(ob.location)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def camera(sc, coll, loc, target, lens=40, fstop=None, focus=None, sensor=36):
    cd = bpy.data.cameras.new(PREFIX + "Camera")
    cd.lens = lens
    cd.sensor_width = sensor
    cd.clip_start, cd.clip_end = 0.05, 400
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = focus if focus else (Vector(target) - Vector(loc)).length
    ob = link(bpy.data.objects.new(PREFIX + "Camera", cd), coll)
    ob.location = loc
    aim(ob, target)
    sc.camera = ob
    return ob


def compositor(sc, bloom=0.0, bloom_threshold=1.0, bloom_size=6):
    if not bloom:
        return
    ng = bpy.data.node_groups.new(PREFIX + "Comp", "CompositorNodeTree")
    rl = ng.nodes.new("CompositorNodeRLayers")
    out = ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    gout = ng.nodes.new("NodeGroupOutput")
    cur = rl.outputs["Image"]
    if bloom:
        g = ng.nodes.new("CompositorNodeGlare")
        def gi(name, val):
            if name in g.inputs:
                try:
                    g.inputs[name].default_value = val
                except (TypeError, AttributeError):
                    pass
        gi("Type", "Bloom")
        gi("Quality", "High")
        gi("Threshold", bloom_threshold)
        gi("Strength", bloom)
        gi("Size", bloom_size)
        ng.links.new(cur, g.inputs["Image"])
        cur = g.outputs[0]
    ng.links.new(cur, gout.inputs[0])
    sc.compositing_node_group = ng


def configure_render(sc, look="AgX - Punchy", exposure=0.0, samples=64, raytrace=True,
                     volumes=False, preview=False):
    r = timeline_render()
    sc.render.engine = r.get("engine", "BLENDER_EEVEE")
    sc.render.resolution_x, sc.render.resolution_y = r["width"], r["height"]
    sc.render.fps = r["fps"]
    sc.render.resolution_percentage = 50 if preview else 100
    ee = sc.eevee
    ee.taa_render_samples = 8 if preview else samples
    ee.taa_samples = 16
    for attr, val in (("use_raytracing", raytrace), ("ray_tracing_method", "SCREEN"),
                      ("use_shadows", True), ("shadow_pool_size", "512"),
                      ("shadow_ray_count", 2), ("shadow_step_count", 8),
                      ("use_fast_gi", True), ("fast_gi_method", "GLOBAL_ILLUMINATION"),
                      ("volumetric_tile_size", "8"), ("volumetric_samples", 48),
                      ("use_volumetric_shadows", volumes), ("volumetric_end", 60.0)):
        if hasattr(ee, attr):
            try:
                setattr(ee, attr, val)
            except (TypeError, ValueError):
                pass
    if raytrace:
        rto = ee.ray_tracing_options
        rto.resolution_scale = "2"
        rto.use_denoise = True
    sc.render.use_high_quality_normals = True
    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = look
    except TypeError:
        pass
    vs.exposure = exposure
    sc.render.image_settings.media_type = "IMAGE"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"


# --------------------------------------------------------------------------
# vectorised transforms
# --------------------------------------------------------------------------
def mats_from(loc, rz=None, ry=None, rx=None, scale=None):
    """Batch of 4x4 matrices  T @ Rz @ Ry @ Rx @ S  (all args arrays of length N)."""
    loc = np.asarray(loc, float)
    N = len(loc)
    def arr(a, default):
        return np.full(N, default) if a is None else np.asarray(a, float)
    rz, ry, rx = arr(rz, 0), arr(ry, 0), arr(rx, 0)
    sc = np.ones((N, 3)) if scale is None else np.asarray(scale, float)
    if sc.ndim == 1:
        sc = np.repeat(sc[:, None], 3, axis=1)
    cz, sz, cy, sy, cx, sx = np.cos(rz), np.sin(rz), np.cos(ry), np.sin(ry), np.cos(rx), np.sin(rx)
    R = np.zeros((N, 3, 3))
    R[:, 0, 0] = cz * cy
    R[:, 0, 1] = cz * sy * sx - sz * cx
    R[:, 0, 2] = cz * sy * cx + sz * sx
    R[:, 1, 0] = sz * cy
    R[:, 1, 1] = sz * sy * sx + cz * cx
    R[:, 1, 2] = sz * sy * cx - cz * sx
    R[:, 2, 0] = -sy
    R[:, 2, 1] = cy * sx
    R[:, 2, 2] = cy * cx
    M = np.zeros((N, 4, 4))
    M[:, :3, :3] = R * sc[:, None, :]
    M[:, :3, 3] = loc
    M[:, 3, 3] = 1
    return M


def path_tube_template(points, radii, seg=10, caps=True):
    """Mesh tube along a polyline (stems, trunks, vines). t = 0..1 along."""
    P = np.asarray(points, float)
    r = np.asarray(radii, float)
    n = len(P)
    tang = np.gradient(P, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    ref = np.array([0, 0, 1.0]) if abs(tang[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    verts, uv, t = [], [], []
    nrm = np.cross(tang[0], ref)
    nrm /= np.linalg.norm(nrm)
    for i in range(n):
        if i:
            nrm = nrm - tang[i] * np.dot(nrm, tang[i])
            nrm /= np.linalg.norm(nrm) + 1e-9
        bin_ = np.cross(tang[i], nrm)
        for k in range(seg):
            a = 2 * np.pi * k / seg
            verts.append(P[i] + r[i] * (np.cos(a) * nrm + np.sin(a) * bin_))
            uv.append((k / seg, i / (n - 1)))
            t.append(i / (n - 1))
    f = []
    for i in range(n - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            f.append((a, b, b + seg, a + seg))
    if caps:
        verts.append(P[0]); uv.append((0.5, 0)); t.append(0)
        verts.append(P[-1]); uv.append((0.5, 1)); t.append(1)
        c0, c1 = len(verts) - 2, len(verts) - 1
        for k in range(seg):
            f.append((c0, (k + 1) % seg, k))
            last = (n - 1) * seg
            f.append((c1, last + k, last + (k + 1) % seg))
    return T(verts, f, uv, t)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
