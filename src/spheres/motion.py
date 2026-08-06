"""TODO 1 (CLAUDE.md): check that fitted spheres stick to the body
correctly under animation, by rigidly attaching each sphere to the bone
that generated it (SphereSpec.joint_a) and re-evaluating that bone's
transform per frame of a separate motion-only FBX (bones + animation, no
mesh/skin -- e.g. fbx/motion/*.fbx).

This is a naive "rigid bind" preview, not the paper's actual motion-copy
algorithm (CLAUDE.md TODO 2) -- it exists purely to sanity-check that step
1's sphere placements are sound before building the real retargeting
pipeline on top of them.
"""

import bpy
import numpy as np

from . import skeleton
from .fbx_io import SceneData, resolve_bone_name
from .kmeans import FitResult, Sphere


def bone_bind_matrices(armature: "bpy.types.Object") -> dict[str, np.ndarray]:
    """detailed bone name -> world-space bind (rest pose) matrix."""
    return {
        bone.name: np.array(armature.matrix_world @ bone.matrix_local, dtype=np.float64)
        for bone in armature.data.bones
    }


def sphere_local_offsets(
    scene: SceneData, result: FitResult, specs: list[skeleton.SphereSpec]
) -> dict[str, tuple[str, np.ndarray]]:
    """sphere name -> (detailed bone name it's rigidly attached to, its
    center expressed in that bone's rest-pose local space). specs and
    result.spheres must be the same list/order fit_spheres() was given."""
    bind = bone_bind_matrices(scene.armature)
    available = list(bind.keys())
    offsets: dict[str, tuple[str, np.ndarray]] = {}
    for spec, sphere in zip(specs, result.spheres):
        bone_name = resolve_bone_name(spec.joint_a, available)
        local = np.linalg.inv(bind[bone_name]) @ np.append(sphere.center, 1.0)
        offsets[sphere.name] = (bone_name, local[:3])
    return offsets


def load_motion_armature(filepath: str) -> "bpy.types.Object":
    """Import a bones+animation-only FBX (no mesh) into a fresh scene and
    return its armature object."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=filepath)
    armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if armature is None:
        raise RuntimeError(f"No armature found in {filepath!r}")
    return armature


def import_additive(filepath: str) -> "bpy.types.Object":
    """Import an FBX into the *current* scene without clearing it first
    (unlike load_fbx/load_motion_armature), so two rigs can coexist --
    returns the newly-added armature object."""
    before = set(bpy.data.objects.keys())
    bpy.ops.import_scene.fbx(filepath=filepath)
    new_armature = next(
        (o for o in bpy.data.objects if o.name not in before and o.type == "ARMATURE"), None
    )
    if new_armature is None:
        raise RuntimeError(f"No armature found in {filepath!r}")
    return new_armature


def action_frame_range(armature: "bpy.types.Object") -> tuple[int, int]:
    action = armature.animation_data.action if armature.animation_data else None
    if action is None:
        raise RuntimeError(f"Armature {armature.name!r} has no animation")
    start, end = action.frame_range
    return int(start), int(end)


def build_animated_spheres(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    armature: "bpy.types.Object",
) -> None:
    """Create one sphere object per fitted sphere, parented under a new
    'Animated Spheres' collection, and keyframe its world-space location
    every frame across the motion armature's action -- computed directly
    from bone.matrix_local (bind) -> pose_bone.matrix (animated) rather
    than Blender bone-parenting, to avoid its tail/roll-space quirks."""
    from .blender_export import SPHERE_COLOR, _get_material

    root = bpy.data.collections.new("Animated Spheres")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("Sphere", SPHERE_COLOR)

    objs = {}
    for sphere in result.spheres:
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=sphere.radius, segments=32, ring_count=16
        )
        obj = bpy.context.active_object
        obj.name = f"Sphere_{sphere.name}"
        obj.data.materials.append(sphere_mat)
        bpy.ops.object.shade_smooth()
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        root.objects.link(obj)
        objs[sphere.name] = obj

    start, end = action_frame_range(armature)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = start, end

    world = np.array(armature.matrix_world, dtype=np.float64)
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        pose_mats = {
            pb.name: world @ np.array(pb.matrix, dtype=np.float64)
            for pb in armature.pose.bones
        }
        for name, (bone_name, local) in offsets.items():
            world_center = pose_mats[bone_name] @ np.append(local, 1.0)
            obj = objs[name]
            obj.location = tuple(world_center[:3])
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)


# paper-sup.pdf Section 6.1 uses Y as the vertical axis and XZ as
# horizontal (game-engine convention); our data is Blender's Z-up after
# FBX import (see fbx_io.py), so throughout this module Z takes the role
# of the paper's Y, and X/Y take the role of the paper's X/Z.
GROUND_EPSILON = 0.05  # meters (paper's epsilon_h = 5cm)


def _joint_head_world(armature: "bpy.types.Object", bone_name: str) -> np.ndarray:
    world = np.array(armature.matrix_world, dtype=np.float64)
    pb = armature.pose.bones[bone_name]
    head = np.array([pb.head.x, pb.head.y, pb.head.z, 1.0])
    return (world @ head)[:3]


def joint_heights(
    armature: "bpy.types.Object",
    joint_map: dict[str, str],
    joint_spheres: dict[str, list[Sphere]] | None = None,
    sphere_centers: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """paper-sup.pdf Eq. 12 (H(j)): canonical joint name -> the height (Z)
    of its lowest associated point. If the joint has fitted spheres
    (G_c(j) != empty -- true for the target, which has `result`/`specs`),
    that's the bottom of the lowest one (center.z - radius, using each
    sphere's *current pose* center from `sphere_centers` when given --
    the fitted centers on Sphere.center are bind-pose only and would
    silently give a stale, un-posed ground height otherwise); if a joint
    has no spheres, height is just the joint's own position (true for the
    source motion armature, which has no mesh/spheres of its own)."""
    heights = {}
    for canonical, bone_name in joint_map.items():
        spheres = (joint_spheres or {}).get(canonical)
        if spheres:
            heights[canonical] = min(
                (sphere_centers[s.name] if sphere_centers is not None else s.center)[2] - s.radius
                for s in spheres
            )
        else:
            heights[canonical] = float(_joint_head_world(armature, bone_name)[2])
    return heights


def contact_joint(heights: dict[str, float]) -> str:
    """paper-sup.pdf Eq. 11, 13, 15: h_A = min height over all joints
    decides whether the character (here, always the source) is grounded.
    If so, the contact joint is the *highest* of the near-ground joints
    (Eq. 13-14); otherwise it's a pseudo contact joint: simply the
    single lowest joint overall (Eq. 15)."""
    h = min(heights.values())
    if h < GROUND_EPSILON:
        landed = {j: hj for j, hj in heights.items() if hj < GROUND_EPSILON}
        return max(landed, key=landed.get)
    return min(heights, key=heights.get)


def ground_offset(
    source_heights: dict[str, float], target_heights: dict[str, float]
) -> tuple[str, float]:
    """paper-sup.pdf Eq. 14: pick the contact joint from the *source*
    heights, then return (that joint, the vertical offset that would put
    the target's version of that same joint at the source's height)."""
    joint = contact_joint(source_heights)
    return joint, source_heights[joint] - target_heights[joint]


def build_world_placed_scene(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    specs: list[skeleton.SphereSpec],
    source_result: FitResult | None = None,
    source_offsets: dict[str, tuple[str, np.ndarray]] | None = None,
    source_specs: list[skeleton.SphereSpec] | None = None,
) -> None:
    """paper-sup.pdf Section 6.1, layered on top of the Section 4 motion
    copy (apply_motion_copy_pose): after copying rotations, place the
    whole target rig in the world every frame by (i) copying the source
    root's horizontal (X, Y) position directly, and (ii) shifting the
    whole body vertically (Z) so its contact joint (see contact_joint())
    lands at the same height the source has it at. This is a single
    rigid per-frame offset applied to the target armature object -- it
    does not, by itself, prevent ground penetration or fix bone lengths
    (that's Section 6.2 / TODO 4-5).

    source_result/source_offsets/source_specs are the source character's
    *own* fitted spheres (see sphere_local_offsets), fit on a skinned
    version of the same rig as source_armature -- e.g. for a
    fbx/motion/*.fbx exported without mesh, the matching fbx/skin/*.fbx.
    Without them, source ground height falls back to bare joint
    positions, which sit a few cm above the true (mesh-aware) surface and
    bias the whole target upward by roughly that gap (confirmed: this
    was the cause of the ~4cm "floating" bug found when this landed --
    see CLAUDE.md TODO 3)."""
    from .blender_export import SPHERE_COLOR, _get_material

    rotation_bone_map = bone_name_map(target_armature, source_armature)
    for bone in target_armature.pose.bones:
        bone.rotation_mode = "QUATERNION"

    joints = sorted(skeleton.mentioned_bones())
    target_bone_names = [b.name for b in target_armature.data.bones]
    source_bone_names = [b.name for b in source_armature.data.bones]
    target_joint_map = {j: resolve_bone_name(j, target_bone_names) for j in joints}
    source_joint_map = {j: resolve_bone_name(j, source_bone_names) for j in joints}

    target_joint_spheres: dict[str, list[Sphere]] = {}
    for spec, sphere in zip(specs, result.spheres):
        target_joint_spheres.setdefault(spec.joint_a, []).append(sphere)

    source_joint_spheres: dict[str, list[Sphere]] = {}
    if source_result is not None and source_specs is not None:
        for spec, sphere in zip(source_specs, source_result.spheres):
            source_joint_spheres.setdefault(spec.joint_a, []).append(sphere)

    root_joint = "Hips"

    root = bpy.data.collections.new("World-Placed Spheres")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("Sphere", SPHERE_COLOR)

    # Visual reference for the Section 6.1 ground-height placement below.
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    root.objects.link(ground)
    for coll in list(ground.users_collection):
        if coll is not root:
            coll.objects.unlink(ground)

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

    start, end = action_frame_range(source_armature)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = start, end

    for frame in range(start, end + 1):
        scene.frame_set(frame)  # evaluates source_armature's own action
        apply_motion_copy_pose(target_armature, source_armature, rotation_bone_map)
        for target_name in rotation_bone_map:
            target_armature.pose.bones[target_name].keyframe_insert(
                data_path="rotation_quaternion", frame=frame
            )
        # Measure heights/root with the target at the origin -- i.e.
        # before this frame's world placement -- matching the paper's
        # H^B(J), which is computed on the motion-copied pose alone.
        target_armature.location = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        target_world = np.array(target_armature.matrix_world, dtype=np.float64)
        pose_mats = {
            pb.name: target_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in target_armature.pose.bones
        }
        # This frame's *posed* (pre-placement) sphere centers -- needed
        # both to measure the target's own ground height correctly (not
        # the static bind-pose Sphere.center) and, below, as the base to
        # shift into the final placed position.
        posed_centers = {
            name: (pose_mats[bone_name] @ np.append(local, 1.0))[:3]
            for name, (bone_name, local) in offsets.items()
        }

        source_sphere_centers = None
        if source_offsets is not None:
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
        _, dz = ground_offset(source_heights, target_heights)

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        target_armature.location = (dx, dy, dz)
        target_armature.keyframe_insert(data_path="location", frame=frame)

        shift = np.array([dx, dy, dz])
        for name, obj in objs.items():
            obj.location = tuple(posed_centers[name] + shift)
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)


SOURCE_REFERENCE_COLOR = (0.15, 0.45, 0.85, 1.0)  # distinct blue, vs. the target's off-white


def build_source_reference_spheres(
    source_result: FitResult,
    source_offsets: dict[str, tuple[str, np.ndarray]],
    source_armature: "bpy.types.Object",
    x_offset: float = 0.0,
) -> None:
    """Visualize the source character's own spheres, following its own
    (un-retargeted) animation verbatim -- like build_animated_spheres,
    but shifted sideways by x_offset so it can sit next to a retargeted
    target character in the same scene for a side-by-side comparison of
    source motion vs. retargeted motion."""
    from .blender_export import _get_material

    root = bpy.data.collections.new("Source Spheres (reference)")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("SourceSphere", SOURCE_REFERENCE_COLOR)

    objs = {}
    for sphere in source_result.spheres:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=sphere.radius, segments=32, ring_count=16)
        obj = bpy.context.active_object
        obj.name = f"SourceSphere_{sphere.name}"
        obj.data.materials.append(sphere_mat)
        bpy.ops.object.shade_smooth()
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        root.objects.link(obj)
        objs[sphere.name] = obj

    start, end = action_frame_range(source_armature)
    scene = bpy.context.scene
    offset = np.array([x_offset, 0.0, 0.0])

    world = np.array(source_armature.matrix_world, dtype=np.float64)
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        pose_mats = {
            pb.name: world @ np.array(pb.matrix, dtype=np.float64)
            for pb in source_armature.pose.bones
        }
        for name, (bone_name, local) in source_offsets.items():
            world_center = (pose_mats[bone_name] @ np.append(local, 1.0))[:3]
            obj = objs[name]
            obj.location = tuple(world_center + offset)
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)


def bone_name_map(
    target_armature: "bpy.types.Object", source_armature: "bpy.types.Object"
) -> dict[str, str]:
    """target detailed bone name -> source detailed bone name, matched by
    canonical (prefix-stripped) name -- lets rotations be copied between
    two differently-prefixed, differently-proportioned Mixamo rigs."""
    source_by_suffix = {b.name.split(":")[-1].lower(): b.name for b in source_armature.data.bones}
    mapping = {}
    for bone in target_armature.data.bones:
        suffix = bone.name.split(":")[-1].lower()
        source_name = source_by_suffix.get(suffix)
        if source_name is not None:
            mapping[bone.name] = source_name
    return mapping


def apply_motion_copy_pose(
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    bone_map: dict[str, str],
) -> None:
    """paper-sup.pdf Section 4: copy every bone's *local rotation only*
    from the source pose to the target (q^B = q^A); target joint positions
    then follow from the target's own rest bone lengths via Blender's own
    FK evaluation of pose_bone.matrix (p^B = FK(q^A, S^B)). Root
    translation is intentionally left alone here -- Section 6.1 (TODO 3)
    handles world position separately, on top of this."""
    for target_name, source_name in bone_map.items():
        target_bone = target_armature.pose.bones[target_name]
        source_bone = source_armature.pose.bones[source_name]
        target_bone.rotation_quaternion = source_bone.matrix_basis.to_quaternion()


def build_motion_copy_scene(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
) -> None:
    """Bake the naive motion-copy retarget (apply_motion_copy_pose) across
    the source action's full frame range: keyframes the target armature's
    bone rotations (so its skinned mesh, still in the scene, deforms too)
    plus each fitted sphere's world position (via the same rigid bone-bind
    as build_animated_spheres)."""
    from .blender_export import SPHERE_COLOR, _get_material

    bone_map = bone_name_map(target_armature, source_armature)
    for bone in target_armature.pose.bones:
        bone.rotation_mode = "QUATERNION"

    root = bpy.data.collections.new("Retargeted Spheres")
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

    start, end = action_frame_range(source_armature)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = start, end

    target_world = np.array(target_armature.matrix_world, dtype=np.float64)
    for frame in range(start, end + 1):
        scene.frame_set(frame)  # evaluates source_armature's own action
        apply_motion_copy_pose(target_armature, source_armature, bone_map)
        for target_name in bone_map:
            target_armature.pose.bones[target_name].keyframe_insert(
                data_path="rotation_quaternion", frame=frame
            )
        bpy.context.view_layer.update()

        pose_mats = {
            pb.name: target_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in target_armature.pose.bones
        }
        for name, (bone_name, local) in offsets.items():
            world_center = pose_mats[bone_name] @ np.append(local, 1.0)
            obj = objs[name]
            obj.location = tuple(world_center[:3])
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)
