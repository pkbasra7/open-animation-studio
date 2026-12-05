"""
Characters v3 - premium children built from Blender Studio's CC0 Human Base Meshes
(stylized body by Julien Kaspar), not from primitives.

The stylized male and female bodies share identical topology (12,502 verts), so each child is:
  1. a per-vertex blend (soft female head + neutral torso),
  2. a smooth child re-proportioning warp (big head pivoting at the neck, short legs, chubby limbs),
  3. childlike facial edits (bigger eyes, smaller nose, fuller cheeks, rounder forehead),
  4. subdivision surface, skin + eye materials.
Clothing, hair and Rigify rigs are added on top of this clean topology.
"""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

import lib
from lib import PREFIX, link

BUNDLE = (lib.ROOT / "assets" / "thirdparty" / "blender_studio" / "human_base_meshes" /
          "human-base-meshes-bundle-v1.4.1" / "human_base_meshes_bundle.blend")

# per child: final height (m), head scale vs adult, crotch height (normalised), torso widen,
# female blend for the body (head always uses the soft female face), chubby inflate, face tweaks
CHILD_SPEC = {
    "baby": dict(height=0.80, head=2.35, crotch=0.20, widen=1.18, fem_body=0.6, chub=0.016, fat=0.030, belly=0.035,
                 eyes=1.75, nose=0.62, cheeks=0.012, chin=0.78, forehead=0.07, jaw=0.16),
    "boy": dict(height=0.97, head=2.05, crotch=0.26, widen=1.10, fem_body=0.45, chub=0.010, fat=0.022, belly=0.025,
                eyes=1.65, nose=0.68, cheeks=0.010, chin=0.82, forehead=0.06, jaw=0.14),
    "girl": dict(height=1.13, head=1.72, crotch=0.32, widen=1.0, fem_body=0.7, chub=0.004, fat=0.012, belly=0.010,
                 eyes=1.62, nose=0.72, cheeks=0.008, chin=0.85, forehead=0.05, jaw=0.12),
}


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def load_bases():
    """Append the stylized male/female bodies (+ eyes) once; return normalised vertex arrays."""
    if not bpy.data.objects.get("GEO-body_female_stylized"):
        with bpy.data.libraries.load(str(BUNDLE), link=False) as (src, dst):
            dst.objects = [n for n in src.objects if n.startswith(("GEO-body_female_stylized", "GEO-body_male_stylized"))]
    out = {}
    for sex in ("female", "male"):
        ob = bpy.data.objects[f"GEO-body_{sex}_stylized"]
        mw = ob.matrix_world.copy() if ob.users_collection else Matrix.Identity(4)
        P = np.array([mw @ v.co for v in ob.data.vertices])
        eyes = []
        for side in ("L", "R"):
            e = bpy.data.objects[f"GEO-body_{sex}_stylized.eye.{side}"]
            emw = (mw @ e.matrix_parent_inverse @ e.matrix_basis) if e.parent else e.matrix_world
            eyes.append(np.array([emw @ v.co for v in e.data.vertices]))
        cx, cy = P[:, 0].mean(), P[:, 1].mean()
        h = P[:, 2].max() - P[:, 2].min()
        z0 = P[:, 2].min()
        norm = lambda A: np.c_[(A[:, 0] - cx) / h, (A[:, 1] - cy) / h, (A[:, 2] - z0) / h]
        out[sex] = dict(P=norm(P), eyes=[norm(E) for E in eyes], mesh=ob.data, eye_mesh=bpy.data.objects[
            f"GEO-body_{sex}_stylized.eye.L"].data)
    return out


def landmarks(P, eyes):
    head = P[P[:, 2] > 0.8]
    ec = [E.mean(0) for E in eyes]
    face_dir = 1 if np.mean([e[1] for e in ec]) > head[:, 1].mean() else -1
    front = head[np.abs(head[:, 0]) < 0.01]
    nose = front[np.argmax(front[:, 1] * face_dir)]
    return dict(nose=nose, eyes=ec, face_dir=face_dir, top=P[:, 2].max())


def neck_height(P):
    """Narrowest core slice between shoulders and chin."""
    best, nz = 9, 0.8
    for z in np.arange(0.74, 0.86, 0.005):
        s = P[(P[:, 2] >= z) & (P[:, 2] < z + 0.01) & (np.abs(P[:, 0]) < 0.08)]
        if len(s) > 8:
            w = np.ptp(s[:, 0])
            if w < best:
                best, nz = w, z
    return nz


def build_body(coll, kind, bases):
    sp = CHILD_SPEC[kind]
    F, M = bases["female"]["P"], bases["male"]["P"]
    neck = neck_height(F)
    # 1. blend: head region = female face, body = mix
    wb = sp["fem_body"] + (1 - sp["fem_body"]) * ss((F[:, 2] - (neck - 0.06)) / 0.06)
    P = F * wb[:, None] + M * (1 - wb[:, None])
    eyes = [E for E in bases["female"]["eyes"]]
    lm = landmarks(P, eyes)
    # 2. child re-proportioning
    nc = sp["crotch"] + (neck - 0.45) * 0.97                    # torso keeps its length, legs shrink
    def warp(A):
        z = A[:, 2]
        below_z = np.interp(z, [0.0, 0.45, neck - 0.045, neck], [0.0, sp["crotch"], nc - 0.012, nc])
        wx = np.interp(z, [0.0, 0.40, 0.55, neck], [1.0, 1.0, sp["widen"], sp["widen"] * 0.95])
        B = np.c_[A[:, 0] * wx, A[:, 1] * wx, below_z]
        piv = np.array([0, 0, neck])
        Hd = np.array([0, 0, nc]) + (A - piv) * sp["head"]
        wh = ss((z - (neck - 0.035)) / 0.05)[:, None]
        return B * (1 - wh) + Hd * wh
    Q = warp(P)
    eyesQ = [warp(E) for E in eyes]
    # 3. childlike face (soft-falloff edits around landmarks, in warped space)
    face = lm["face_dir"]
    hs = sp["head"]
    for ec, E in zip([warp(e[None])[0] for e in lm["eyes"]], eyesQ):
        r = 0.05 * hs
        d = np.linalg.norm(Q - ec, axis=1)
        w = ss(1 - d / r)[:, None]
        drop = np.array([0, 0, -0.004 * hs])
        Q = Q + ((Q - ec) * (sp["eyes"] - 1) + drop) * w           # enlarge (and slightly lower) the eye socket
        E[:] = ec + drop + (E - ec) * sp["eyes"]                  # and the eyeball
    nose = warp(lm["nose"][None])[0]
    d = np.linalg.norm(Q - nose, axis=1)
    w = ss(1 - d / (0.035 * hs))[:, None]
    base = nose + np.array([0, -face * 0.02 * hs, 0.005])
    Q = Q + (base - Q) * (1 - sp["nose"]) * w                     # smaller, softer button nose
    head_c = np.array([0, 0, nc + (lm["top"] - neck) * 0.45 * hs])
    nrm = Q - head_c
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    for sx in (-1, 1):                                            # fuller cheeks
        ck = nose + np.array([0.035 * hs * sx, 0.0, -0.015 * hs])
        w = ss(1 - np.linalg.norm(Q - ck, axis=1) / (0.045 * hs))[:, None]
        Q = Q + nrm * sp["cheeks"] * hs * w
    eye_z = np.mean([warp(e[None])[0][2] for e in lm["eyes"]])
    headw = ss((Q[:, 2] - (nc - 0.005)) / 0.02)[:, None]
    fw = ss((Q[:, 2] - (eye_z + 0.01 * hs)) / (0.06 * hs))[:, None] * headw    # rounder, fuller forehead / cranium
    Q = Q + (Q - head_c) * sp["forehead"] * fw
    lw = ss((nose[2] - Q[:, 2]) / (0.05 * hs))[:, None] * headw                  # narrower, softer lower face
    Q[:, 0:1] = Q[:, 0:1] * (1 - sp["jaw"] * lw)
    chin_w = ss((nose[2] - 0.01 - Q[:, 2]) / 0.05)[:, None] * ss((Q[:, 2] - (nc - 0.01)) / 0.02)[:, None]
    Q = Q + (np.array([0, 0, nose[2]]) - Q) * np.array([0, 0, 1]) * (1 - sp["chin"]) * chin_w   # shorter chin
    # chubby: inflate body below the neck along the outward direction from the body axis
    axis = np.c_[np.zeros(len(Q)), np.zeros(len(Q)), Q[:, 2]]
    out = Q - axis
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    body_w = (1 - ss((Q[:, 2] - (nc - 0.02)) / 0.03))[:, None]
    Q = Q + out * sp["chub"] * body_w
    me_t = bases["female"]["mesh"].copy()
    me_t.vertices.foreach_set("co", Q.astype(np.float32).ravel())
    me_t.update()
    N = np.empty(len(Q) * 3, np.float32)
    me_t.vertex_normals.foreach_get("vector", N)
    N = N.reshape(-1, 3)
    bpy.data.meshes.remove(me_t)
    fat_w = (1 - ss((Q[:, 2] - (nc - 0.03)) / 0.04))[:, None]              # body + limbs, not the head
    Q = Q + N * sp["fat"] * fat_w
    bz0, bz1 = sp["crotch"] + 0.03, nc - 0.12
    bw = ss((Q[:, 2] - bz0) / 0.08) * ss((bz1 - Q[:, 2]) / 0.08) * ss(face * Q[:, 1] / 0.05) * (np.abs(Q[:, 0]) < 0.12)
    Q[:, 1] += face * sp["belly"] * bw
    # 4. final scale to height
    k = sp["height"] / Q[:, 2].max()
    Q *= k
    eyesQ = [E * k for E in eyesQ]
    me = bases["female"]["mesh"].copy()
    me.name = PREFIX + f"{kind}_BodyMesh"
    me.vertices.foreach_set("co", Q.astype(np.float32).ravel())
    me.update()
    me.shade_smooth()
    body = link(bpy.data.objects.new(PREFIX + f"{kind}_Body", me), coll)
    sub = body.modifiers.new("subd", "SUBSURF")
    sub.levels, sub.render_levels = 1, 2
    eye_objs = []
    for side, E in zip(("L", "R"), eyesQ):
        em = bases["female"]["eye_mesh"].copy()
        em.name = PREFIX + f"{kind}_EyeMesh_{side}"
        em.vertices.foreach_set("co", E.astype(np.float32).ravel())
        em.update()
        em.shade_smooth()
        eo = link(bpy.data.objects.new(PREFIX + f"{kind}_Eye_{side}", em), coll)
        eo.modifiers.new("subd", "SUBSURF").levels = 1
        eye_objs.append(eo)
    return dict(body=body, eyes=eye_objs, face_dir=face, neck_z=nc * k, height=sp["height"],
                eye_centers=[E.mean(0) for E in eyesQ], nose=nose * k, P=P, Q=Q, k=k,
                warpk=lambda A: warp(np.atleast_2d(A)) * k, neck_adult=neck, lm=lm, spec=sp)
