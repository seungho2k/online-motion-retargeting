"""TODO 1 (CLAUDE.md): check that fitted spheres stick to the body
correctly under animation, by rigidly attaching each sphere to the bone
that generated it (SphereSpec.joint_a) and re-evaluating that bone's
transform per frame of a separate motion FBX (fbx/motion/*.fbx -- an
animated, skinned export of the same character, e.g. YBot; earlier in
this project these files carried no mesh, hence "motion FBX" throughout
this module, but they're skinned now too).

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
    """Import a motion FBX (fbx/motion/*.fbx -- now skinned, see CLAUDE.md
    TODO 1 follow-up) into a fresh scene and return its armature object,
    hiding any mesh that comes along (this is meant for the driving
    armature only; see import_additive if the mesh is wanted too)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=filepath)
    objs = list(bpy.data.objects)
    armature = next((o for o in objs if o.type == "ARMATURE"), None)
    if armature is None:
        raise RuntimeError(f"No armature found in {filepath!r}")
    for o in objs:
        if o.type == "MESH":
            o.hide_viewport = True
            o.hide_render = True
    return armature


def import_additive(filepath: str, hide_mesh: bool = True) -> "bpy.types.Object":
    """Import an FBX into the *current* scene without clearing it first
    (unlike load_fbx/load_motion_armature), so two rigs can coexist --
    returns the newly-added armature object. Any mesh that comes along
    (fbx/motion/*.fbx now carries its own skin) is hidden by default,
    since most callers only want the driving armature; pass
    hide_mesh=False to keep it visible instead (e.g. for a source-
    reference display -- see build_source_reference_spheres)."""
    before = set(bpy.data.objects.keys())
    bpy.ops.import_scene.fbx(filepath=filepath)
    new_objs = [o for o in bpy.data.objects if o.name not in before]
    new_armature = next((o for o in new_objs if o.type == "ARMATURE"), None)
    if new_armature is None:
        raise RuntimeError(f"No armature found in {filepath!r}")
    if hide_mesh:
        for o in new_objs:
            if o.type == "MESH":
                o.hide_viewport = True
                o.hide_render = True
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


def joint_parent_map() -> dict[str, "str | None"]:
    """paper-sup.pdf Table 5's 22-joint skeleton (== skeleton.mentioned_
    bones()), as a parent map with Hips as the root -- derived from the
    same bone-pair links skeleton.py uses to seed sphere centers, so it
    stays in sync automatically. Arms anchor directly to Spine2 and legs
    directly to Hips, since clavicles/shoulders aren't tracked as their
    own joint in our reduced set."""
    parents: dict[str, str | None] = {"Hips": None}
    for a, b in skeleton.SPINE_LINKS:
        parents.setdefault(b, a)
    for a, b in skeleton.SPINE_STATIC_LINKS:
        parents.setdefault(b, a)
    for side in skeleton.SIDES:
        parents[skeleton._side_name(side, "UpLeg")] = "Hips"
        parents[skeleton._side_name(side, "Arm")] = "Spine2"
        parents[skeleton._side_name(side, "HandMiddle3")] = skeleton._side_name(side, "Hand")
        for a, b in skeleton.LIMB_LINKS:
            parents[skeleton._side_name(side, b)] = skeleton._side_name(side, a)
        for a, b in skeleton.END_EFFECTOR_LINKS:
            parents.setdefault(skeleton._side_name(side, b), skeleton._side_name(side, a))
    return parents


def _ancestors(joint: str, parents: dict[str, "str | None"]) -> list[str]:
    """[joint, parent, grandparent, ..., root]."""
    chain = [joint]
    while parents.get(chain[-1]) is not None:
        chain.append(parents[chain[-1]])
    return chain


def joint_path(a: str, b: str, parents: dict[str, "str | None"]) -> list[str]:
    """The unique tree path from joint a to joint b (inclusive), via
    their lowest common ancestor."""
    ancestors_a = _ancestors(a, parents)
    ancestors_b = _ancestors(b, parents)
    ancestors_b_set = set(ancestors_b)
    lca = next(j for j in ancestors_a if j in ancestors_b_set)
    up = ancestors_a[: ancestors_a.index(lca) + 1]  # a, ..., lca
    down = ancestors_b[: ancestors_b.index(lca)]  # b, ..., child-of-lca (lca itself excluded)
    return up + down[::-1]  # a, ..., lca, ..., b


def rest_edge_lengths(
    target_armature: "bpy.types.Object", joint_map: dict[str, str], parents: dict[str, "str | None"]
) -> dict[str, float]:
    """joint -> straight-line rest-pose distance to its parent (edge
    weight for the geodesic distance below, Geo^B in the paper); the root
    (Hips) maps to 0. Pose-invariant (rest bone lengths never change), so
    this only needs computing once, not per-frame."""
    bind = bone_bind_matrices(target_armature)
    heads = {j: bind[bone_name][:3, 3] for j, bone_name in joint_map.items()}
    lengths = {}
    for j, p in parents.items():
        if j not in heads:
            continue
        lengths[j] = float(np.linalg.norm(heads[j] - heads[p])) if p is not None else 0.0
    return lengths


def geodesic_distance(
    a: str, b: str, parents: dict[str, "str | None"], edge_lengths: dict[str, float]
) -> float:
    """paper-sup.pdf Geo^B(a, b): tree-path distance between two joints,
    i.e. the sum of rest bone lengths along the unique path between
    them."""
    path = joint_path(a, b, parents)
    return sum(edge_lengths[j] for j in path[1:])


def solve_penetrations(
    source_heights: dict[str, float],
    target_heights: dict[str, float],
    contact: str,
    parents: dict[str, "str | None"],
    edge_lengths: dict[str, float],
) -> dict[str, float]:
    """paper-sup.pdf Eq. 16-20: per-joint vertical corrections, on top of
    Section 6.1's single rigid shift, that (a) re-match every joint the
    source also has grounded to the source's own height for it, and (b)
    push any joint still penetrating the ground (target_heights <= 0)
    back up to Z=0. `target_heights` must already include Section 6.1's
    shift (this operates on the "located" character, per the paper's
    intro to Section 6.2). Each correction is propagated to the rest of
    the body by geodesic-distance-weighted interpolation along the chain
    to the anchor `contact` joint, fading out with distance rather than
    only moving the exact joints that needed it; a joint off the direct
    chain just inherits its nearest on-chain ancestor's value, unscaled
    (Eq. 19's "Par(j)" branch -- read here as the *inheriting* joint's
    own ancestry, since inheriting the *source* joint j's parent instead
    would make little sense structurally; the paper's OCR'd notation is
    ambiguous here). Returns a Z-delta per joint in `parents`, all 0 for
    joints that need no correction and exactly 0 for `contact` itself.
    Breaks bone-length rigidity by design -- a FABRIK pass to restore it
    is TODO 5, not applied here."""
    landed_source = {j for j, h in source_heights.items() if h < GROUND_EPSILON}
    penetrating_target = {j for j, h in target_heights.items() if h <= 0}
    to_fix = (landed_source | penetrating_target) - {contact}

    direct: dict[str, float] = {}
    for j in to_fix:
        direct[j] = (source_heights[j] - target_heights[j]) if j in landed_source else -target_heights[j]

    all_joints = set(parents)
    contributions: dict[str, list[float]] = {j: [] for j in all_joints}
    for j, h_j in direct.items():
        chain = joint_path(j, contact, parents)
        chain_set = set(chain)
        geo_j = geodesic_distance(j, contact, parents, edge_lengths)
        for k in all_joints:
            if k in chain_set:
                anchor = k
            else:
                on_chain = next((p for p in _ancestors(k, parents) if p in chain_set), None)
                if on_chain is None:
                    continue
                anchor = on_chain
            geo_anchor = geodesic_distance(anchor, contact, parents, edge_lengths)
            contributions[k].append((geo_anchor / geo_j) * h_j if geo_j > 0 else h_j)

    offsets = {j: 0.0 for j in all_joints}
    for j, h_j in direct.items():
        offsets[j] = h_j
    for j, values in contributions.items():
        if j not in direct and values:
            offsets[j] = max(values)
    offsets[contact] = 0.0
    return offsets


def fabrik_chain(
    positions: dict[str, np.ndarray],
    chain: list[str],
    bone_lengths: list[float],
    target: np.ndarray,
    tol: float = 1e-4,
    max_iterations: int = 10,
) -> dict[str, np.ndarray]:
    """Standard FABRIK (Aristidou & Lasenby 2011): iteratively reposition
    each joint along straight lines so the chain has its original (fixed)
    bone lengths, chain[0] stays exactly at its current position, and
    chain[-1] ends up as close to `target` as possible. `positions` gives
    every joint's starting position (used as the initial pose/"shape"
    prior -- FABRIK doesn't otherwise move joints towards their own
    individual desired positions, only the end effector towards
    `target`); `bone_lengths[i]` is the fixed distance between
    chain[i] and chain[i+1]. If `target` is farther from chain[0] than
    the sum of all bone lengths, it's unreachable -- the chain is simply
    extended in a straight line towards it instead of iterating."""
    pts = [positions[j].copy() for j in chain]
    root = pts[0].copy()
    total_length = sum(bone_lengths)

    if np.linalg.norm(target - root) >= total_length:
        direction = target - root
        dist = np.linalg.norm(direction)
        unit = direction / dist if dist > 1e-9 else np.array([0.0, 0.0, 1.0])
        cumulative = 0.0
        for i in range(1, len(pts)):
            cumulative += bone_lengths[i - 1]
            pts[i] = root + cumulative * unit
        return dict(zip(chain, pts))

    for _ in range(max_iterations):
        # Forward pass: end effector snaps to the target, then each joint
        # in turn is pulled back onto the sphere of its own bone length
        # around its (just-moved) neighbor, along the direction it was
        # already at relative to that neighbor.
        pts[-1] = target.copy()
        for i in range(len(pts) - 2, -1, -1):
            d = pts[i] - pts[i + 1]
            dist = np.linalg.norm(d)
            direction = d / dist if dist > 1e-9 else np.array([0.0, 0.0, 1.0])
            pts[i] = pts[i + 1] + bone_lengths[i] * direction
        # Backward pass: root snaps back to its fixed position, then each
        # joint out to the end effector is re-pulled the same way. This
        # generally leaves pts[-1] slightly off `target` again (it's
        # re-derived from pts[-2] here, not re-snapped), which is exactly
        # the residual error the next iteration (if any) corrects.
        pts[0] = root.copy()
        for i in range(1, len(pts)):
            d = pts[i] - pts[i - 1]
            dist = np.linalg.norm(d)
            direction = d / dist if dist > 1e-9 else np.array([0.0, 0.0, 1.0])
            pts[i] = pts[i - 1] + bone_lengths[i - 1] * direction

        # Checked *after* a full pass, not before -- both passes must run
        # at least once even when pts[-1] already equals `target` on
        # entry (our caller always feeds the end effector's own desired
        # position as the target, so that's the common case here), since
        # the point is to fix the *intermediate* joints' bone lengths,
        # not just early-exit on an already-trivially-true distance check.
        if np.linalg.norm(pts[-1] - target) < tol:
            break

    return dict(zip(chain, pts))


def apply_fabrik(
    desired_positions: dict[str, np.ndarray],
    parents: dict[str, "str | None"],
    edge_lengths: dict[str, float],
) -> dict[str, np.ndarray]:
    """paper-sup.pdf Section 6.2's closing FABRIK step: restore bone-length
    rigidity to solve_penetrations()'s per-joint-corrected (and therefore
    bone-length-violating) `desired_positions`, running standard FABRIK
    (fabrik_chain()) per limb chain. The spine (Hips -> Head) is solved
    first, anchored at Hips; each limb chain is then solved anchored at
    its own already-FABRIK'd proximal joint (Hips for legs, the
    just-solved Spine2 for arms) rather than its original desired
    position, so results agree at shared joints instead of each chain
    clobbering them independently."""
    resolved = dict(desired_positions)

    def solve(chain_root: str, leaf: str) -> None:
        chain = joint_path(chain_root, leaf, parents)
        bone_lengths = [edge_lengths[chain[i + 1]] for i in range(len(chain) - 1)]
        positions = {j: resolved[j] for j in chain}
        target = desired_positions[leaf]
        resolved.update(fabrik_chain(positions, chain, bone_lengths, target))

    solve("Hips", "Head")
    for side in skeleton.SIDES:
        solve("Hips", skeleton._side_name(side, "ToeBase"))
        solve("Spine2", skeleton._side_name(side, "HandMiddle3"))

    return resolved


def _joint_depth_order(parents: dict[str, "str | None"]) -> list[str]:
    """The 22 tracked joints (skeleton.mentioned_bones()), ordered by tree
    depth (Hips first) -- so a parent always comes before its children."""
    depth: dict[str, int] = {}

    def get_depth(j: str) -> int:
        if j not in depth:
            p = parents.get(j)
            depth[j] = 0 if p is None else get_depth(p) + 1
        return depth[j]

    joints = [j for j in parents if j in skeleton.mentioned_bones()]
    for j in joints:
        get_depth(j)
    return sorted(joints, key=lambda j: depth[j])


def apply_fabrik_to_armature(
    target_armature: "bpy.types.Object",
    target_joint_map: dict[str, str],
    parents: dict[str, "str | None"],
    resolved_positions: dict[str, np.ndarray],
) -> None:
    """Rotate each bone (spanning parent_joint -> child_joint) to aim from
    its current head towards resolved_positions[child_joint], processing
    joints top-down (a parent's correction is applied, and takes effect,
    before its children are read) so the *armature* -- and therefore its
    skinned mesh, which deforms off it -- visually reflects apply_fabrik's
    result, not just the separately-drawn sphere visualization.

    This is a pure swing (minimal-rotation-between-two-vectors) rotation,
    no twist added, which is also consistent with the paper's own
    "minimal twist" assumption (paper-sup.pdf Section 2). Since
    resolved_positions is already bone-length-consistent (the whole
    point of FABRIK), aiming bone `parent_joint` at its child's resolved
    position necessarily lands the child's own head *exactly* there:
    |resolved[child] - resolved[parent]| already equals the bone's own
    rigged length by construction, so parent_head + bone_length *
    normalize(resolved[child] - resolved[parent]) == resolved[child]."""
    from mathutils import Matrix, Vector

    for child in _joint_depth_order(parents):
        parent = parents.get(child)
        if parent is None or parent not in resolved_positions:
            continue
        bone_name = target_joint_map[parent]
        pose_bone = target_armature.pose.bones[bone_name]

        world = np.array(target_armature.matrix_world, dtype=np.float64)
        world_inv = np.linalg.inv(world)
        current_matrix = world @ np.array(pose_bone.matrix, dtype=np.float64)
        parent_head = current_matrix[:3, 3]
        child_head = _joint_head_world(target_armature, target_joint_map[child])

        old_dir = child_head - parent_head
        old_len = np.linalg.norm(old_dir)
        new_dir = resolved_positions[child] - resolved_positions[parent]
        new_len = np.linalg.norm(new_dir)
        if old_len < 1e-9 or new_len < 1e-9:
            continue
        old_dir, new_dir = old_dir / old_len, new_dir / new_len

        axis = np.cross(old_dir, new_dir)
        axis_len = np.linalg.norm(axis)
        angle = float(np.arccos(np.clip(np.dot(old_dir, new_dir), -1.0, 1.0)))
        if axis_len < 1e-9 or angle < 1e-9:
            continue

        rot = np.array(Matrix.Rotation(angle, 4, Vector(axis / axis_len)))
        # Rotate current_matrix about parent_head (world space), then
        # convert back to armature space for assignment.
        to_origin = np.eye(4)
        to_origin[:3, 3] = -parent_head
        back = np.eye(4)
        back[:3, 3] = parent_head
        new_world_matrix = back @ rot @ to_origin @ current_matrix

        pose_bone.matrix = Matrix((world_inv @ new_world_matrix).tolist())
        bpy.context.view_layer.update()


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
    source motion vs. retargeted motion. The source armature itself
    (visible by default -- Blender draws its bones as octahedra), and
    its skinned mesh (auto-parented to it by the FBX importer, now that
    fbx/motion/*.fbx carries its own skin -- see CLAUDE.md TODO 1
    follow-up), are moved by the same x_offset, so neither is left
    behind at x=0 while the spheres show up next to the target."""
    from .blender_export import _get_material

    source_armature.location = (x_offset, 0.0, 0.0)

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
            obj.location = tuple(world_center)
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)


def build_penetration_solved_scene(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    specs: list[skeleton.SphereSpec],
    source_result: FitResult,
    source_offsets: dict[str, tuple[str, np.ndarray]],
    source_specs: list[skeleton.SphereSpec],
) -> None:
    """paper-sup.pdf Section 6.2, layered on top of Section 6.1's rigid
    world placement (build_world_placed_scene): per frame, after the
    single rigid (dx, dy, dz) shift, apply an *additional* per-joint
    vertical correction (see solve_penetrations()) that re-matches every
    joint the source also has grounded to the source's height for it, and
    pushes any joint still penetrating the ground back to Z=0 -- smoothly
    propagated to the rest of the body by geodesic-distance-weighted
    interpolation, rather than moving only the exact joints that needed
    it. All of a joint's spheres get the same additional Z shift; this
    breaks bone-length rigidity by design (neighboring joints can end up
    correcting by different amounts) -- restoring it via FABRIK is
    TODO 5, not applied here."""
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
    for spec, sphere in zip(source_specs, source_result.spheres):
        source_joint_spheres.setdefault(spec.joint_a, []).append(sphere)

    parents = joint_parent_map()
    edge_lengths = rest_edge_lengths(target_armature, target_joint_map, parents)

    root_joint = "Hips"

    root = bpy.data.collections.new("Penetration-Solved Spheres")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("Sphere", SPHERE_COLOR)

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
        contact, dz = ground_offset(source_heights, target_heights)

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        target_armature.location = (dx, dy, dz)
        target_armature.keyframe_insert(data_path="location", frame=frame)

        # Eq. 16-20 operate on the "located" character (post Section 6.1
        # shift), not the pre-shift pose -- the shift is uniform across
        # the whole rigid body, so it's just += dz on every height.
        shifted_heights = {j: h + dz for j, h in target_heights.items()}
        joint_offsets = solve_penetrations(source_heights, shifted_heights, contact, parents, edge_lengths)

        shift = np.array([dx, dy, dz])
        for spec, sphere in zip(specs, result.spheres):
            pos = posed_centers[sphere.name] + shift
            pos[2] += joint_offsets.get(spec.joint_a, 0.0)
            obj = objs[sphere.name]
            obj.location = tuple(pos)
            obj.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(start)


def build_fabrik_scene(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    specs: list[skeleton.SphereSpec],
    source_result: FitResult,
    source_offsets: dict[str, tuple[str, np.ndarray]],
    source_specs: list[skeleton.SphereSpec],
) -> None:
    """paper-sup.pdf Section 6.2's closing FABRIK step, layered on top of
    solve_penetrations()'s per-joint corrections (build_penetration_
    solved_scene): per frame, treat that per-joint-corrected pose as a
    set of *desired* joint positions (still bone-length-violating), run
    apply_fabrik() to restore rigidity, then rotate the actual armature
    bones to match (apply_fabrik_to_armature) -- so the skinned mesh, and
    the skeleton itself, visually move to the FABRIK result too, not just
    a separately-drawn sphere visualization. Spheres are then placed by
    reading the now-corrected bone poses directly, same as every other
    stage -- no more separate delta-shifting needed once the armature
    itself is right."""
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
    for spec, sphere in zip(source_specs, source_result.spheres):
        source_joint_spheres.setdefault(spec.joint_a, []).append(sphere)

    parents = joint_parent_map()
    edge_lengths = rest_edge_lengths(target_armature, target_joint_map, parents)

    root_joint = "Hips"

    root = bpy.data.collections.new("FABRIK-Solved Spheres")
    bpy.context.scene.collection.children.link(root)
    sphere_mat = _get_material("Sphere", SPHERE_COLOR)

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
        # Un-shifted (location=(0,0,0)) joint head positions, needed to
        # build `desired_positions` below the same way posed_centers was
        # built above for spheres.
        joint_positions_unshifted = {
            j: _joint_head_world(target_armature, bone_name) for j, bone_name in target_joint_map.items()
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
        contact, dz = ground_offset(source_heights, target_heights)

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        shift = np.array([dx, dy, dz])
        shifted_heights = {j: h + dz for j, h in target_heights.items()}
        joint_offsets = solve_penetrations(source_heights, shifted_heights, contact, parents, edge_lengths)

        desired_positions = {}
        for j, pos in joint_positions_unshifted.items():
            desired = pos + shift
            desired[2] += joint_offsets.get(j, 0.0)
            desired_positions[j] = desired

        # Hips can itself pick up a solve_penetrations() correction (e.g.
        # if it's landed in the source, or still penetrating) -- that has
        # to land on the armature's actual root placement too, not just
        # desired_positions["Hips"] in Python, or apply_fabrik's fixed
        # anchor (which reads *that*) silently disagrees with where the
        # armature's Hips bone really sits, and every chain inherits the
        # same constant error from its root outward.
        target_armature.location = (dx, dy, dz + joint_offsets.get(root_joint, 0.0))
        bpy.context.view_layer.update()

        resolved_positions = apply_fabrik(desired_positions, parents, edge_lengths)

        # Rotate the actual armature bones to match the FABRIK result --
        # so the skeleton and its skinned mesh move too, not just the
        # spheres below (which are placed from a *fresh* read of the
        # now-corrected pose, no more manual delta-shifting needed).
        apply_fabrik_to_armature(target_armature, target_joint_map, parents, resolved_positions)

        for target_name in rotation_bone_map:
            target_armature.pose.bones[target_name].keyframe_insert(
                data_path="rotation_quaternion", frame=frame
            )
        target_armature.keyframe_insert(data_path="location", frame=frame)

        target_world = np.array(target_armature.matrix_world, dtype=np.float64)
        pose_mats = {
            pb.name: target_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in target_armature.pose.bones
        }
        for name, (bone_name, local) in offsets.items():
            world_center = (pose_mats[bone_name] @ np.append(local, 1.0))[:3]
            obj = objs[name]
            obj.location = tuple(world_center)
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
