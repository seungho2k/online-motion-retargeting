"""Debug tool: visualize which joint world_place.py's per-frame contact_joint()
picks as the ground-contact anchor (paper-sup.pdf Eq. 11/13/15), to diagnose
the world-place Z jittering (CLAUDE.md's StandUp investigation).

contact_joint() is decided purely from the *source*'s own per-joint heights
(build_world_placed_scene's `_, dz = ground_offset(source_heights, ...)`
throws the actual chosen joint away) -- so this only needs to replay the
source armature's own animation, with no target-side placement math at all.
Adds two bright emissive marker spheres, keyframed to snap onto whichever
joint is currently `contact`: one on the source reference (+1.5m X, same
convention as build_source_reference_spheres) and one on the target's own
placed body, so a frame-to-frame flip is visible on both at once. Also
prints (and writes alongside the .blend) a frame -> contact joint table for
an exact, non-visual cross-check.

Not part of the routine pipeline (like check_motion.py) -- always requires
an explicit -o.

Usage:
    uv run python contact_joint_debug.py fbx/motion/StandUp-Ybot.fbx fbx/skin/Ortiz.fbx -o out_debug/contact_joint_StandUp_Ortiz.blend
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from spheres import skeleton
from spheres.blender_export import SPHERE_COLOR, _get_emissive_material, _get_material
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    _joint_head_world,
    action_frame_range,
    apply_motion_copy_pose,
    bone_name_map,
    build_source_reference_spheres,
    ground_offset,
    import_additive,
    joint_heights,
    resolve_bone_name,
    sphere_local_offsets,
)

SOURCE_X_OFFSET = 1.5  # meters, matching build_source_reference_spheres's own convention
PRE_SHIFT_X_OFFSET = -1.5  # meters, opposite side from the source reference
HIGHLIGHT_COLOR = (1.0, 0.05, 0.05, 1.0)  # bright red, unmissable against SPHERE_COLOR
PRE_SHIFT_SPHERE_COLOR = (0.55, 0.55, 0.15, 1.0)  # dim yellow-ish, visually distinct from the white "result" spheres


def main(argv: "list[str] | None" = None) -> None:
    import bpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_fbx", help="Skinned+animated FBX to copy motion from")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", required=True, help="Output .blend file (no default -- see module docstring)")
    args = parser.parse_args(argv)

    specs = skeleton.build_sphere_specs()

    print(f"Fitting spheres on {args.source_fbx} (source's own, for ground height) ...")
    source_fit_scene = load_fbx(args.source_fbx)
    source_result = fit_spheres(source_fit_scene, specs=specs)
    source_offsets = sphere_local_offsets(source_fit_scene, source_result, specs)

    print(f"Fitting spheres on {args.target_skin_fbx} ...")
    fit_scene = load_fbx(args.target_skin_fbx)
    result = fit_spheres(fit_scene, specs=specs)
    offsets = sphere_local_offsets(fit_scene, result, specs)

    print(f"Loading {args.target_skin_fbx} (fresh scene, with mesh) ...")
    target_scene = load_fbx(args.target_skin_fbx)
    target_armature = target_scene.armature

    print(f"Loading {args.source_fbx} (additive, mesh hidden by default) ...")
    source_armature = import_additive(args.source_fbx)

    rotation_bone_map = bone_name_map(target_armature, source_armature)
    for bone in target_armature.pose.bones:
        bone.rotation_mode = "QUATERNION"

    joints = sorted(skeleton.mentioned_bones())
    target_bone_names = [b.name for b in target_armature.data.bones]
    source_bone_names = [b.name for b in source_armature.data.bones]
    target_joint_map = {j: resolve_bone_name(j, target_bone_names) for j in joints}
    source_joint_map = {j: resolve_bone_name(j, source_bone_names) for j in joints}

    target_joint_spheres = {}
    for spec, sphere in zip(specs, result.spheres):
        target_joint_spheres.setdefault(spec.joint_a, []).append(sphere)
    source_joint_spheres = {}
    for spec, sphere in zip(specs, source_result.spheres):
        source_joint_spheres.setdefault(spec.joint_a, []).append(sphere)

    root_joint = "Hips"

    # --- standard world-placed target spheres (same as world_place.py) ---
    root = bpy.data.collections.new("World-Placed Spheres")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("Sphere", SPHERE_COLOR)
    objs = {}
    for sphere in result.spheres:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=sphere.radius, segments=32, ring_count=16)
        obj = bpy.context.active_object
        obj.name = f"Sphere_{sphere.name}"
        obj.data.materials.append(sphere_mat)
        bpy.ops.object.shade_smooth()
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        root.objects.link(obj)
        objs[sphere.name] = obj

    # --- unshifted ("before Z placement") target spheres, -1.5m X so they
    # sit on the opposite side from the +1.5m source reference: shows the
    # raw motion-copied pose (world_place.py's H^B(J) input) before the
    # per-frame rigid shift is applied, so the contact-joint highlight can
    # be compared directly against where that joint naturally sits pre-shift. ---
    pre_root = bpy.data.collections.new("Pre-Shift Target Spheres")
    bpy.context.scene.collection.children.link(pre_root)
    pre_sphere_mat = _get_material("PreShiftSphere", PRE_SHIFT_SPHERE_COLOR)
    pre_objs = {}
    for sphere in result.spheres:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=sphere.radius, segments=32, ring_count=16)
        obj = bpy.context.active_object
        obj.name = f"PreShiftSphere_{sphere.name}"
        obj.data.materials.append(pre_sphere_mat)
        bpy.ops.object.shade_smooth()
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        pre_root.objects.link(obj)
        pre_objs[sphere.name] = obj

    # --- highlight markers: one on the target body, one on the +1.5m source reference ---
    highlight_mat = _get_emissive_material("ContactHighlight", HIGHLIGHT_COLOR)
    highlight_root = bpy.data.collections.new("Contact Joint Highlight")
    bpy.context.scene.collection.children.link(highlight_root)

    def make_highlight(name: str, radius: float) -> "bpy.types.Object":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=24, ring_count=12)
        obj = bpy.context.active_object
        obj.name = name
        obj.data.materials.append(highlight_mat)
        obj.show_in_front = True  # visible through the body/other spheres
        bpy.ops.object.shade_smooth()
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        highlight_root.objects.link(obj)
        return obj

    avg_radius = float(np.mean([s.radius for s in result.spheres])) * 1.4
    target_highlight = make_highlight("ContactHighlight_Target", avg_radius)
    source_highlight = make_highlight("ContactHighlight_Source", avg_radius)
    pre_shift_highlight = make_highlight("ContactHighlight_PreShift", avg_radius)

    start, end = action_frame_range(source_armature)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = start, end

    log_lines = ["frame\tcontact_joint\tdz(m)"]
    prev_contact = None
    flips = 0

    for frame in range(start, end + 1):
        scene.frame_set(frame)  # evaluates source_armature's own action
        apply_motion_copy_pose(target_armature, source_armature, rotation_bone_map)
        for target_name in rotation_bone_map:
            target_armature.pose.bones[target_name].keyframe_insert(
                data_path="rotation_quaternion", frame=frame
            )
        target_armature.location = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        target_world = np.array(target_armature.matrix_world, dtype=np.float64)
        pose_mats = {
            pb.name: target_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in target_armature.pose.bones
        }
        posed_centers = {
            name: (pose_mats[bone_name] @ np.append(local, 1.0))[:3]
            for name, (bone_name, local) in offsets.items()
        }

        source_world = np.array(source_armature.matrix_world, dtype=np.float64)
        source_pose_mats = {
            pb.name: source_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in source_armature.pose.bones
        }
        source_sphere_centers = {
            name: (source_pose_mats[bone_name] @ np.append(local, 1.0))[:3]
            for name, (bone_name, local) in source_offsets.items()
        }

        source_heights = joint_heights(
            source_armature, source_joint_map, source_joint_spheres, sphere_centers=source_sphere_centers
        )
        target_heights = joint_heights(
            target_armature, target_joint_map, target_joint_spheres, sphere_centers=posed_centers
        )
        contact, dz = ground_offset(source_heights, target_heights, previous=prev_contact)

        pre_shift_offset = np.array([PRE_SHIFT_X_OFFSET, 0.0, 0.0])
        for name, obj in pre_objs.items():
            obj.location = tuple(posed_centers[name] + pre_shift_offset)
            obj.keyframe_insert(data_path="location", frame=frame)

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        target_armature.location = (dx, dy, dz)
        target_armature.keyframe_insert(data_path="location", frame=frame)

        shift = np.array([dx, dy, dz])
        for name, obj in objs.items():
            obj.location = tuple(posed_centers[name] + shift)
            obj.keyframe_insert(data_path="location", frame=frame)

        # Highlight: whichever sphere of `contact`'s joint realized the min
        # height (joint_heights' own tie-break -- "lowest of the joint's
        # spheres") is the exact point that decided this frame's placement.
        t_spheres = target_joint_spheres.get(contact)
        if t_spheres:
            t_sphere = min(t_spheres, key=lambda s: posed_centers[s.name][2] - s.radius)
            target_highlight.location = tuple(posed_centers[t_sphere.name] + shift)
        else:
            target_highlight.location = tuple(_joint_head_world(target_armature, target_joint_map[contact]) + shift)
        target_highlight.keyframe_insert(data_path="location", frame=frame)

        # Same joint/sphere choice as target_highlight, just without `shift`
        # -- shows exactly where the chosen contact joint sits in the raw,
        # un-placed pose (i.e. how far H^B(J) actually was from 0 that frame,
        # and how erratically the *choice itself* jumps around the body).
        if t_spheres:
            pre_shift_highlight.location = tuple(posed_centers[t_sphere.name] + pre_shift_offset)
        else:
            pre_shift_highlight.location = tuple(_joint_head_world(target_armature, target_joint_map[contact]) + pre_shift_offset)
        pre_shift_highlight.keyframe_insert(data_path="location", frame=frame)

        s_spheres = source_joint_spheres.get(contact)
        if s_spheres:
            s_sphere = min(s_spheres, key=lambda s: source_sphere_centers[s.name][2] - s.radius)
            src_pos = source_sphere_centers[s_sphere.name]
        else:
            src_pos = _joint_head_world(source_armature, source_joint_map[contact])
        source_highlight.location = tuple(src_pos + np.array([SOURCE_X_OFFSET, 0.0, 0.0]))
        source_highlight.keyframe_insert(data_path="location", frame=frame)

        flip_marker = ""
        if prev_contact is not None and contact != prev_contact:
            flips += 1
            flip_marker = f"  <-- FLIP from {prev_contact}"
        log_lines.append(f"{frame}\t{contact}\t{dz:.4f}{flip_marker}")
        prev_contact = contact

    scene.frame_set(start)

    print(f"Adding source reference spheres + mesh, offset +{SOURCE_X_OFFSET}m X ...")
    build_source_reference_spheres(source_result, source_offsets, source_armature, x_offset=SOURCE_X_OFFSET)

    from spheres.blender_export import save_blend

    save_blend(args.output)

    log_path = str(Path(args.output).with_suffix(".contact_log.txt"))
    Path(log_path).write_text("\n".join(log_lines) + "\n")

    print("\n".join(log_lines))
    print(f"\n{flips} contact-joint flips across {end - start + 1} frames.")
    print(f"Saved {args.output}")
    print(f"Saved per-frame log to {log_path}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
