"""
Characters v3, part 3: skeleton fitted to landmarks measured on the base mesh,
automatic (heat) weights for the body, clothes take their weights from the body
(Data Transfer), head details ride on the head bone; then the reference-sheet poses.

Bone names are simple and consistent across all children (root, hips, chest, head,
thigh/shin/foot, upper_arm/forearm/hand .L/.R) so poses, actions and NLA clips are reusable;
the Retarget add-on can map them to Rigify / Mixamo skeletons later.
"""
import bpy
from mathutils import Matrix, Vector

import characters_v3_dress as D
from lib import PREFIX, link

HEAD_WORDS = ("Hair", "Curls", "Eye", "Shine", "Lash", "Brow", "Pac", "Teeth", "Tongue", "Bow")


def build_rig(sc, coll, kind, r):
    D.C3_FACE[0] = r["face_dir"]
    J = {nm: Vector(r["warpk"](v)[0]) for nm, v in D.adult_joints(r["P"], r["neck_adult"]).items() if v is not None}
    body = r["body"]
    ad = bpy.data.armatures.new(PREFIX + f"{kind}_RigV3")
    arm = link(bpy.data.objects.new(PREFIX + f"{kind}_RigV3", ad), coll)
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl, active_object=arm, object=arm):
        vl.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = ad.edit_bones

        def bone(n, h, t, par=None):
            b = eb.new(n)
            b.head, b.tail = Vector(h), Vector(t)
            d = (Vector(t) - Vector(h)).normalized()
            b.align_roll(Vector((0, -1, 0)) if abs(d.y) < 0.9 else Vector((0, 0, 1)))
            if par:
                b.parent = eb[par]
        pel = J["pelvis"]
        bone("root", pel - Vector((0, 0, 0.08)), pel)
        bone("hips", pel, J["chest"], "root")
        bone("chest", J["chest"], J["neck"], "hips")
        bone("head", J["neck"], J["head_top"], "chest")
        for s in ("L", "R"):
            bone(f"thigh.{s}", J[f"hip.{s}"], J[f"knee.{s}"], "root")
            bone(f"shin.{s}", J[f"knee.{s}"], J[f"ankle.{s}"], f"thigh.{s}")
            bone(f"foot.{s}", J[f"ankle.{s}"], J[f"toe.{s}"], f"shin.{s}")
            bone(f"upper_arm.{s}", J[f"shoulder.{s}"], J[f"elbow.{s}"], "chest")
            bone(f"forearm.{s}", J[f"elbow.{s}"], J[f"wrist.{s}"], f"upper_arm.{s}")
            bone(f"hand.{s}", J[f"wrist.{s}"], J[f"fingers.{s}"], f"forearm.{s}")
        bpy.ops.object.mode_set(mode="OBJECT")
    with bpy.context.temp_override(scene=sc, view_layer=vl, active_object=arm, object=arm,
                                   selected_objects=[body, arm], selected_editable_objects=[body, arm]):
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    for ob in list(coll.objects):
        if ob in (body, arm) or ob.type not in ("MESH", "CURVE") or ob.parent is not None:
            continue
        shared = ob.type == "MESH" and ob.data.users > 1                  # small rigid details (buttons, patches...)
        if any(w in ob.name for w in HEAD_WORDS) or shared or ob.type == "CURVE":
            mw = ob.matrix_world.copy()
            c = mw.to_translation()
            bn = "head" if any(w in ob.name for w in HEAD_WORDS) else min(
                ad.bones, key=lambda bb: ((bb.head_local + bb.tail_local) / 2 - c).length).name
            ob.parent, ob.parent_type, ob.parent_bone = arm, "BONE", bn
            bb = ad.bones[bn]
            ob.matrix_parent_inverse = (bb.matrix_local @ Matrix.Translation((0, bb.length, 0))).inverted()
            ob.matrix_basis = mw
            continue
        for g in body.vertex_groups:
            ob.vertex_groups.new(name=g.name)
        dt = ob.modifiers.new("dt", "DATA_TRANSFER")
        dt.object, dt.use_vert_data = body, True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        dt.layers_vgroup_select_src, dt.layers_vgroup_select_dst = "ALL", "NAME"
        ob.modifiers.move(len(ob.modifiers) - 1, 0)
        with bpy.context.temp_override(scene=sc, view_layer=vl, object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier="dt")
        am = ob.modifiers.new("rig", "ARMATURE")
        am.object = arm
        ob.modifiers.move(len(ob.modifiers) - 1, 0)
        ob.parent = arm
    return arm, J


def pose(sc, arm, kind, J, face):
    vl = sc.view_layers[0]
    ad = arm.data

    def aim(name, target):
        vl.update()
        pb, b = arm.pose.bones[name], ad.bones[name]
        head = pb.head.copy()
        q = (b.tail_local - b.head_local).normalized().rotation_difference((Vector(target) - head).normalized())
        M = q.to_matrix().to_4x4() @ b.matrix_local.to_3x3().to_4x4()
        M.translation = head
        pb.matrix = M
        vl.update()

    fwd = Vector((0, face, 0))
    if kind == "girl":                                    # hugging her teddy
        chest = J["chest"]
        for s, sx in (("L", 1), ("R", -1)):
            sh = J[f"shoulder.{s}"]
            aim(f"upper_arm.{s}", sh + Vector((0.01 * sx, 0, -0.10)) + fwd * 0.07)
            aim(f"forearm.{s}", chest + Vector((-0.02 * sx, 0, -0.02)) + fwd * 0.12)
        return chest + fwd * 0.13 + Vector((0, 0, -0.01))
    if kind == "boy":                                     # holding the toy car in front
        hips = J["pelvis"]
        for s, sx in (("L", 1), ("R", -1)):
            sh = J[f"shoulder.{s}"]
            aim(f"upper_arm.{s}", sh + Vector((0.01 * sx, 0, -0.10)) + fwd * 0.05)
            aim(f"forearm.{s}", hips + Vector((0.07 * sx, 0, 0.06)) + fwd * 0.16)
        return hips + fwd * 0.18 + Vector((0, 0, 0.07))
    # baby: crawling on hands and knees
    pb = arm.pose.bones["root"]
    vl.update()
    M = pb.matrix.copy()
    M.translation = M.translation - Vector((0, 0, J["knee.L"].z - 0.045))
    pb.matrix = M
    vl.update()
    aim("hips", arm.pose.bones["hips"].head + fwd * 0.30 + Vector((0, 0, 0.09)))
    aim("chest", arm.pose.bones["chest"].head + fwd * 0.30 + Vector((0, 0, 0.12)))
    aim("head", arm.pose.bones["head"].head + Vector((0, 0, 1)) + fwd * 0.25)
    for s in ("L", "R"):
        hp = arm.pose.bones[f"thigh.{s}"].head
        aim(f"thigh.{s}", Vector((hp.x, hp.y, 0.045)) + fwd * 0.01)
        kn = arm.pose.bones[f"shin.{s}"].head
        aim(f"shin.{s}", Vector((kn.x, kn.y, 0.035)) - fwd * 0.20)
        aim(f"foot.{s}", arm.pose.bones[f"foot.{s}"].head - fwd * 0.05 + Vector((0, 0, 0.02)))
        sh = arm.pose.bones[f"upper_arm.{s}"].head
        aim(f"upper_arm.{s}", Vector((sh.x * 1.05, sh.y, 0.0)) + fwd * 0.02)
        el = arm.pose.bones[f"forearm.{s}"].head
        aim(f"forearm.{s}", Vector((el.x, el.y, 0.0)) + fwd * 0.03)
        aim(f"hand.{s}", arm.pose.bones[f"hand.{s}"].head + fwd * 0.06 + Vector((0, 0, -0.01)))
    return None
