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

from pathlib import Path

import bpy
import numpy as np

from . import skeleton
from .fbx_io import SceneData, resolve_bone_name
from .kmeans import FitResult, Sphere


def motion_and_source_name(source_fbx: str) -> tuple[str, str]:
    """Derive (motion, source rig) from a fbx/motion/<Motion>-<Rig>.fbx
    path, e.g. 'Praying-Ybot.fbx' -> ('Praying', 'Ybot'), 'Taunt-Xbot.fbx'
    -> ('Taunt', 'Xbot') -- used to name output folders so a run's motion
    and source rig are visible without having to pass -o by hand."""
    stem = Path(source_fbx).stem
    motion, _, rig = stem.partition("-")
    return motion, rig or "Source"


def character_name(skin_fbx: str) -> str:
    """Derive a display character name from a fbx/skin/<Character>.fbx
    path, e.g. 'Ortiz.fbx' -> 'Ortiz'."""
    return Path(skin_fbx).stem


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


def sticky_contact_joint(heights: dict[str, float], previous: "str | None") -> str:
    """Not from the paper (paper-sup.pdf Eq. 11-15 picks the contact
    joint fresh every frame purely from that frame's own heights, with
    no memory of the previous frame's choice at all). User-proposed
    fix for the world-place Z jittering documented in CLAUDE.md: once a
    joint is locked on, keep using it -- regardless of whether some other
    joint would currently score higher/"more landed" under the paper's own
    fresh-pick rule -- for as long as it stays in L_A (Eq. 13's own landed
    set, H_A(j) < epsilon_h). Only once the locked joint itself rises out
    of L_A do we fall back to a fresh contact_joint() pick. This targets
    exactly the flip-flopping between two joints hovering near-tied around
    the threshold; a joint genuinely lifting off (leaving L_A) still causes
    an immediate, un-smoothed re-pick, same as the paper's own rule."""
    if previous is not None and heights.get(previous, float("inf")) < GROUND_EPSILON:
        return previous
    return contact_joint(heights)


def _is_looping_motion(source_armature: "bpy.types.Object", start: int, end: int, tol: float = 1e-3) -> bool:
    """Whether the source action's pose at `end` matches its pose at
    `start` (compares every bone's local rotation quaternion; object-level
    location/rotation isn't checked, since that's not what sticky_contact_
    joint's own decision depends on) -- used by compute_dz_sequence to
    decide whether contact selection and dz smoothing should treat the
    sequence as circular. A perfect loop (checked here with a tight
    tolerance) is common for clips meant to play back-to-back."""
    scene = bpy.context.scene
    scene.frame_set(start)
    rot_start = {pb.name: np.array(pb.rotation_quaternion, dtype=np.float64) for pb in source_armature.pose.bones}
    scene.frame_set(end)
    return all(
        np.linalg.norm(rot_start[pb.name] - np.array(pb.rotation_quaternion, dtype=np.float64)) < tol
        for pb in source_armature.pose.bones
    )


def ground_offset(
    source_heights: dict[str, float], target_heights: dict[str, float], previous: "str | None" = None
) -> tuple[str, float]:
    """paper-sup.pdf Eq. 14: pick the contact joint from the *source*
    heights, then return (that joint, the vertical offset that would put
    the target's version of that same joint at the source's height).

    `previous` threads sticky_contact_joint()'s sticky selection through
    (see its own docstring) -- the default None matches a frame with no
    prior contact yet (sticky_contact_joint(heights, None) reduces to a
    fresh contact_joint() pick, same as the paper's own Eq. 11-15)."""
    joint = sticky_contact_joint(source_heights, previous)
    return joint, source_heights[joint] - target_heights[joint]


LOWPASS_DZ_SIGMA_FRAMES = 2.0  # Gaussian sigma, in frames


def _apply_lowpass_dz(raw: dict[int, tuple[str, float]], circular: bool = False) -> dict[int, tuple[str, float]]:
    """Not from the paper. Zero-phase Gaussian smoothing of the
    world-place vertical shift (dz) across the *whole* animation --
    reduces frame-to-frame jitter left over even after sticky_contact_
    joint (residual noise in the contact joint's own height, or the
    occasional still-unavoidable contact-joint switch sticky_contact_
    joint doesn't cover, e.g. one genuinely leaving L_A) without the lag
    a causal (forward-only, current-and-past-only) filter would add.
    Deliberately non-causal: `compute_dz_sequence` already computes every
    frame's raw dz *before* any of it is applied, so there's no streaming
    constraint here forcing a causal filter's latency trade-off -- future
    frames can smooth past ones same as past frames smooth future ones.
    `raw`'s per-frame contact choice is passed through unchanged -- only
    dz is smoothed, since downstream callers (solve_penetrations) still
    need to know which joint the shift is nominally *for*, not just the
    shift amount.

    `circular=False` (the default) edge-pads (not zero-pads) so the very
    first/last frames aren't biased towards dz=0 -- appropriate for a
    clip that doesn't loop, where frame `start`'s neighborhood genuinely
    has no frame before it. `circular=True` (see compute_dz_sequence's
    own looping-detection follow-up) instead wraps the padding around to
    the *other* end of the sequence, since for a genuinely looping clip
    frame `start`'s true neighbor is frame `end`, not a clamped copy of
    itself -- edge-padding a loop would otherwise still leave a small
    residual kink in dz right at the seam even after the sticky-contact
    circular-seeding fix, since the smoothing itself wouldn't reach
    across it.

    Bug fixed here (found while checking the loop-seam fix under
    `sticky=False, smooth=True`; a smaller version of the same bug was
    already present, just less visible, in the originally-shipped
    `sticky=True` circular fix too): a looping clip's frame `end` is
    typically an exact *duplicate* of frame `start` (confirmed: raw dz at
    frame 1 and frame 47 of PushUp-Ybot match exactly, to the last
    printed digit) -- i.e. the clip's true period is `end - start`
    frames, not `end - start + 1`. Naively `np.pad(dz, radius,
    mode="wrap")` on the *full* array still treats frame `end` as a
    distinct sample, wrapping it right next to frame `start` again --
    double-counting that one frame's worth of content and making frame
    `start`'s and frame `end`'s own smoothing windows subtly asymmetric,
    which left a small residual seam mismatch (~1mm on the original
    sticky+PushUp case tested, since sticky already suppresses most raw
    noise there; ~2cm on `sticky=False, smooth=True`, where fresh
    per-frame contact picks add much more raw noise for the asymmetry to
    amplify). Fixed by wrapping the *unique* period (`dz[:-1]`, dropping
    the duplicate final sample) when frame `end` is confirmed to exactly
    duplicate frame `start`, then setting frame `end`'s own smoothed
    value equal to frame `start`'s (provably correct for a true loop,
    not just a good approximation)."""
    frames = sorted(raw)
    dz = np.array([raw[f][1] for f in frames])
    radius = max(1, round(3 * LOWPASS_DZ_SIGMA_FRAMES))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / LOWPASS_DZ_SIGMA_FRAMES) ** 2)
    kernel /= kernel.sum()

    if circular and len(dz) > 1 and abs(dz[-1] - dz[0]) < 1e-6:
        period = dz[:-1]
        padded = np.pad(period, radius, mode="wrap")
        smoothed_period = np.convolve(padded, kernel, mode="valid")
        smoothed = np.append(smoothed_period, smoothed_period[0])
    else:
        padded = np.pad(dz, radius, mode="wrap" if circular else "edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
    return {f: (raw[f][0], float(smoothed[i])) for i, f in enumerate(frames)}


def compute_dz_sequence(
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    rotation_bone_map: dict[str, str],
    target_joint_map: dict[str, str],
    source_joint_map: dict[str, str],
    target_joint_spheres: dict[str, list[Sphere]],
    source_joint_spheres: dict[str, list[Sphere]],
    offsets: dict[str, tuple[str, np.ndarray]],
    source_offsets: "dict[str, tuple[str, np.ndarray]] | None",
    start: int,
    end: int,
    sticky: bool = True,
    smooth: "bool | None" = None,
) -> dict[int, tuple[str, float]]:
    """Pre-pass, run once before any of the build_*_scene per-frame loops:
    reproduces exactly the same (contact, dz) computation every one of
    them used to do inline (pose the target at the origin, measure
    source/target joint heights, call ground_offset with sticky_contact_
    joint selection), then Gaussian-smooths the resulting dz sequence
    (_apply_lowpass_dz) -- factored out into its own pre-pass so the
    smoothing can see the *entire* sequence before any per-frame loop
    starts consuming it, which a single combined pose-and-apply pass
    could never do (smoothing frame N needs frame N+1's raw value too,
    not yet computed if dz were being applied as each frame was posed).
    Each build_*_scene caller still re-poses the target itself in its own
    main loop afterward (this pre-pass's own poses are fully overwritten
    there) -- this only returns the (contact, dz) values, not any lasting
    scene state.

    `sticky` and `smooth` are two independent axes, not one:
    - `sticky` controls contact *identity* -- whether the same locked-on
      joint is kept across frames (True, the default) or picked fresh
      every single frame with no memory at all (False, matching the
      paper's own Eq. 11-15 unmodified).
    - `smooth` controls whether the resulting dz *value* is Gaussian-
      smoothed (_apply_lowpass_dz) or returned raw. Defaults to `None`,
      which means "match `sticky`" -- so the two long-standing, already-
      verified configurations (`sticky=True` -> smoothed; `sticky=False`
      -> raw, matching the paper exactly) are both still reachable
      without passing `smooth` at all.

    User-identified third combination, not previously possible:
    `sticky=False, smooth=True` -- fresh per-frame contact identity
    (kinematically honest: always agrees with whatever `landed_source`/
    contact_joint() would independently compute for that exact frame,
    unlike a locked-on `sticky` identity that can persist past the point
    it still reflects the current pose) *plus* dz's own high-frequency
    noise still smoothed out. Motivation (user's own observation,
    comparing `sticky=True` vs `sticky=False, smooth=False` output on
    PushUp-Ybot): with `sticky`, later stages (solve_penetrations, FABRIK)
    would sometimes show jumps even when world_place's own dz looked
    smooth -- because a stale-but-still-technically-in-L_A locked contact
    can disagree with what solve_penetrations' own (always-fresh)
    `landed_source` computation sees for that same frame, feeding an
    inconsistency into later stages that has nothing to do with dz's
    smoothness. With `sticky=False` (fresh identity), no such
    inconsistency is possible by construction -- but then dz itself
    carries whatever raw jitter a fresh per-frame pick has (the original
    problem `sticky` was invented to solve for TODO 3, see the follow-up
    just below). `sticky=False, smooth=True` combines the good half of
    each: contact identity that's always current, dz that's still
    smoothed. Not yet the default -- exists for this comparison; see this
    project's CLAUDE.md for the outcome once evaluated (TODO 3's own
    follow-up documents why `sticky=True` was originally promoted to the
    default in the first place, before this alternative was found).

    Bug fixed here (user report: PushUp-Ybot -> Ortiz, a source clip
    that's meant to loop -- verified frame `start`'s and frame `end`'s
    local bone rotations are bit-for-bit identical -- has a world-placed
    Z that's completely different between those two frames, ~15.5cm on
    Hips). Root cause: sticky_contact_joint's memory of the previously-
    locked contact is inherently open-ended, not circular -- frame
    `start` always begins with `previous=None` (a fresh, memory-less
    contact_joint() pick), while frame `end` inherits whatever got locked
    on somewhere earlier in the clip and never had a reason to let go.
    For PushUp specifically, frame `start`'s fresh pick lands on "Spine"
    (the highest of ~18 simultaneously near-ground joints at that pose),
    while frame `end` -- the *identical* pose, reached via the sticky
    rule's memory of the whole clip -- stays locked on "RightForeArm"
    (landed on and locked much earlier, never left L_A since). Both are
    individually correct per sticky_contact_joint's own rule; the rule
    just was never designed with the possibility of the sequence wrapping
    back around to its own start.

    Fixed by, when `_is_looping_motion` confirms the clip's pose actually
    repeats: (a) computing every frame's own (source_heights,
    target_heights) once (needed regardless of how many times the sticky
    pass itself runs), (b) running the sticky pass a first time seeded
    with `previous=None` same as before, purely to discover what contact
    naturally ends up locked at frame `end`, then (c) re-running the
    sticky pass, this time seeded with *that* frame `end` contact instead
    of None -- i.e., treating "the frame before `start`" as `end` itself,
    consistent with the clip actually looping. Repeated (capped at 5
    iterations, converges immediately in every case tested) until the
    seed used and the contact the pass ends on agree, since re-seeding
    can itself shift which joint ends up locked partway through and
    therefore what the pass's own ending contact is -- the fixed point is
    what a truly circular, self-consistent sticky pass would produce.
    `_apply_lowpass_dz` is then also told to pad circularly rather than
    by edge-clamping, so the Gaussian smoothing itself reaches across the
    seam rather than leaving a residual kink there even after the contact
    seeding is fixed. Non-looping clips (checked first, cheaply) are
    completely unaffected -- exactly the prior single-pass, edge-padded
    behavior, verified byte-for-byte unchanged on Praying/Stand (neither
    loops)."""
    scene = bpy.context.scene
    heights_by_frame: dict[int, tuple[dict[str, float], dict[str, float]]] = {}
    for frame in range(start, end + 1):
        scene.frame_set(frame)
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
        heights_by_frame[frame] = (source_heights, target_heights)

    def run_pass(seed: "str | None") -> dict[int, tuple[str, float]]:
        result: dict[int, tuple[str, float]] = {}
        prev_contact = seed
        for frame in range(start, end + 1):
            source_heights, target_heights = heights_by_frame[frame]
            contact, dz = ground_offset(source_heights, target_heights, previous=prev_contact)
            prev_contact = contact
            result[frame] = (contact, dz)
        return result

    looping = _is_looping_motion(source_armature, start, end)

    if sticky:
        raw = run_pass(None)
        if looping:
            for _ in range(5):
                seed = raw[end][0]
                candidate = run_pass(seed)
                raw = candidate
                if candidate[end][0] == seed:
                    break
    else:
        # paper-sup.pdf Eq. 11-15, unmodified: contact_joint's own fresh
        # pick every single frame, no memory of any prior frame's choice
        # -- i.e. `previous=None` unconditionally, not just on frame
        # `start`. Not the default; exists for direct experimentation/
        # comparison against the sticky behavior above (see CLAUDE.md's
        # TODO 3 follow-up for why that behavior was added and later
        # promoted to default). Loop-seam continuity is moot here: a
        # memory-less pick is automatically self-consistent around a loop
        # by construction (identical poses -> identical picks), so
        # `looping` only matters below, for `_apply_lowpass_dz`'s own
        # padding mode, not for anything about contact selection itself.
        raw = {frame: ground_offset(*heights_by_frame[frame], previous=None) for frame in range(start, end + 1)}

    # `smooth` defaults to matching `sticky` (preserving both prior
    # behaviors exactly: sticky+lowpass, or fresh+unsmoothed matching the
    # paper exactly) but can be set independently -- see this function's
    # docstring for why (`sticky=False, smooth=True`: fresh, kinematically
    # honest per-frame contact identity, still with dz's own high-
    # frequency noise smoothed out).
    if smooth is None:
        smooth = sticky
    if not smooth:
        return raw
    return _apply_lowpass_dz(raw, circular=looping)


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
        parents[skeleton.hand_tip_bone(side)] = skeleton._side_name(side, "Hand")
        for a, b in skeleton.LIMB_LINKS:
            parents[skeleton._side_name(side, b)] = skeleton._side_name(side, a)
        for a, b in skeleton.end_effector_links():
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
) -> tuple[dict[str, float], set[str]]:
    """paper-sup.pdf Eq. 16-20: per-joint vertical corrections, on top of
    Section 6.1's single rigid shift, that (a) re-match every joint the
    source also has grounded (L^A: H^A(j) < GROUND_EPSILON, the paper's
    epsilon_h) to the source's own height for it, and (b) push any joint
    still penetrating the ground (L^B: H^B(j) <= 0) back up to Z=0.
    `target_heights` must already include Section 6.1's shift (this
    operates on the "located" character, per the paper's intro to
    Section 6.2). Both L^A and L^B are the paper's own literal binary
    conditions -- no smoothing/blending of either boundary is applied
    here; see CLAUDE.md's TODO 4 follow-ups for the ramp/blend variants
    that were tried and ultimately dropped again (measured, on the exact
    cases that motivated building them, to perform no better than -- and
    on the whole slightly worse than -- this plain paper-original design
    once the propagation fix below is in place).

    Each L^A correction is propagated to the rest of the body by
    geodesic-distance-weighted interpolation along the chain to the
    anchor `contact` joint (Eq. 19-20), fading out with distance rather
    than only moving the exact joints that needed it. A receiver that
    sits directly on a correcting joint's own chain to `contact` gets
    that joint's real distance-decayed ("scaled") contribution; a
    receiver off every correcting joint's chain instead inherits its
    nearest on-chain ancestor's value ("inherited", Eq. 19's ambiguous,
    likely-OCR-garbled "Par(j)" branch -- read here as the *inheriting*
    joint's own ancestry, since inheriting the *source* joint's parent
    instead would make little structural sense). When a receiver has
    both scaled and inherited candidates from different correcting
    joints, scaled contributions win outright and inherited ones are
    ignored for it -- fixed here (user report: frame 1 of a retarget,
    LeftFoot flying ~22cm up). Root-caused: the original implementation
    took a plain max() over every candidate regardless of kind, so an
    unrelated joint's (e.g. Hips's) *inherited*, unscaled contribution to
    LeftFoot could outrank LeftFoot's own, much smaller *scaled*
    contribution from its own chain, purely because "inherited" values
    are never distance-decayed at all. Since a scaled value is always the
    geometrically meaningful one for a receiver actually on that chain,
    inherited candidates are only consulted when a receiver has no scaled
    candidate at all.

    Any joint still penetrating the ground after L^A's propagation
    (target_heights[j] <= 0, excluding contact and every L^A joint) is
    then snapped up via `offsets[j] = max(offsets[j], -target_heights[j])`
    -- continuous by construction at the target_heights[j] == 0 boundary,
    since -target_heights[j] -> 0 there and the max() simply keeps
    whatever the propagated value already was on the non-penetrating
    side; a genuinely deeply-penetrating joint still gets the exact
    hard-snap-to-zero value via the same max(). A joint is only added to
    `hard_joints` when this penetration term actually wins the max, so a
    joint a propagated value already covers keeps propagating its
    correction onward normally (unlike an L^A joint, which is `direct`
    and therefore fixed exactly).

    Returns (a) a Z-delta per joint in `parents`, 0 for joints needing no
    correction and exactly 0 for `contact` itself, and (b) the set of
    joints whose correction is *exact* rather than merely
    interpolated/propagated -- callers that later re-solve bone lengths
    (apply_fabrik) need to know which joints must be hit exactly, since
    more than one can land on the same limb chain at once (e.g. a
    kneeling pose can ground both a knee and its own toe simultaneously)
    -- see CLAUDE.md's TODO 5 follow-up on apply_fabrik's multi-contact
    fix. Breaks bone-length rigidity by design -- a FABRIK pass to
    restore it is TODO 5, not applied here."""
    landed_source = {j for j, h in source_heights.items() if h < GROUND_EPSILON}
    to_fix = landed_source - {contact}

    direct: dict[str, float] = {}
    for j in to_fix:
        direct[j] = source_heights[j] - target_heights[j]

    all_joints = set(parents)
    contributions_scaled: dict[str, list[float]] = {j: [] for j in all_joints}
    contributions_inherited: dict[str, list[float]] = {j: [] for j in all_joints}
    for j, h_j in direct.items():
        chain = joint_path(j, contact, parents)
        chain_set = set(chain)
        geo_j = geodesic_distance(j, contact, parents, edge_lengths)
        for k in all_joints:
            if k in chain_set:
                anchor = k
                scaled = True
            else:
                anchor = next((p for p in _ancestors(k, parents) if p in chain_set), None)
                if anchor is None:
                    continue
                scaled = False
            geo_anchor = geodesic_distance(anchor, contact, parents, edge_lengths)
            value = (geo_anchor / geo_j) * h_j if geo_j > 0 else h_j
            (contributions_scaled if scaled else contributions_inherited)[k].append(value)

    offsets = {j: 0.0 for j in all_joints}
    for j, h_j in direct.items():
        offsets[j] = h_j
    for j in all_joints:
        if j in direct:
            continue
        if contributions_scaled[j]:
            offsets[j] = max(contributions_scaled[j])
        elif contributions_inherited[j]:
            offsets[j] = max(contributions_inherited[j])

    penetrating_hard: set[str] = set()
    for j in all_joints & set(target_heights):
        if j == contact or j in landed_source:
            continue
        pen_candidate = -target_heights[j]
        if pen_candidate > offsets[j]:
            offsets[j] = pen_candidate
            penetrating_hard.add(j)

    offsets[contact] = 0.0
    hard_joints = set(direct) | penetrating_hard | {contact}

    return offsets, hard_joints


def fabrik_chain(
    positions: dict[str, np.ndarray],
    chain: list[str],
    bone_lengths: list[float],
    target: np.ndarray,
    tol: float = 1e-6,
    max_iterations: int = 5000,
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
    extended in a straight line towards it instead of iterating.

    Bug fixed here (user report: a single-frame Hips-area position spike
    on Praying->Ortiz, frame 166): `tol`/`max_iterations` used to default
    to 1e-4/10. Root-caused via a diagnostic script that dumped this
    function's inputs/outputs frame-by-frame around the reported frame --
    the reachable/unreachable branch above is a hard binary switch, and
    right where a limb chain is nearly fully extended (this animation's
    right leg straightening out of a kneel), `norm(target-root)` hovers
    within *fractions of a millimeter* of `total_length`, flipping which
    branch runs from one frame to the next on essentially insignificant
    numeric noise. That alone wouldn't be visible -- in exact arithmetic
    both branches agree at the boundary -- except the iterative branch's
    old defaults (10 iterations, 0.1mm tol) converge far too slowly for a
    near-fully-extended chain specifically (confirmed directly: 10
    iterations left the leaf a measured 4.7mm short of `target`, i.e. it
    was hitting the iteration cap, not the tolerance, every single frame
    in this stretch), so reachable frames were stuck ~1.5-1.7cm away from
    the correct position while the one frame that happened to compute as
    (barely) unreachable jumped straight to the exact, fully-converged
    straight-line answer -- a real, large, one-frame-wide discontinuity,
    not a rendering artifact. Confirmed by direct comparison: rerunning
    the same reachable-frame inputs with a much larger iteration budget
    converges to within ~1mm of the neighboring unreachable frame's exact
    value (vs. the original ~1.7cm gap), consistent with genuine motion
    rather than noise. Raised to 5000/1e-6 -- confirmed via the same
    diagnostic that this is enough for the reported near-degenerate case
    to fully converge (further raising either value changes nothing, i.e.
    it's not iteration-starved anymore at these defaults). Measured
    runtime cost: a full single-character fabrik.py run went from ~11.9s
    to ~14.0s (Praying->Ortiz) -- a real but modest ~15-20% increase, not
    zero, since a handful of frames per animation do sit near a limb's
    full-extension singularity and now spend meaningfully more iterations
    converging there; judged acceptable for a batch/offline pipeline in
    exchange for removing a visible one-frame position snap."""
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
    hard_joints: "set[str] | None" = None,
    warm_start: "dict[str, np.ndarray] | None" = None,
) -> dict[str, np.ndarray]:
    """paper-sup.pdf Section 6.2's closing FABRIK step: restore bone-length
    rigidity to solve_penetrations()'s per-joint-corrected (and therefore
    bone-length-violating) `desired_positions`, running standard FABRIK
    (fabrik_chain()) per limb chain. The spine (Hips -> Head) is solved
    first, anchored at Hips; each limb chain is then solved anchored at
    its own already-FABRIK'd proximal joint (Hips for legs, the
    just-solved Spine2 for arms) rather than its original desired
    position, so results agree at shared joints instead of each chain
    clobbering them independently.

    `hard_joints` (typically solve_penetrations()'s own second return
    value) names joints whose `desired_positions` entry is an *exact*
    ground/contact correction, not just interpolated filler -- plain
    single-target FABRIK only ever pins a chain's root (fixed) and its
    leaf (the fabrik_chain() target), silently overriding any such
    correction that lands on an *interior* joint of the same chain (e.g.
    a kneeling pose grounding both a knee -- interior to the leg chain --
    and its own toe -- the chain's leaf -- at once; or a push-up
    grounding both a hand -- interior to the arm chain, one joint short
    of the fingertip leaf -- and the fingertips themselves). Confirmed by
    measurement (see CLAUDE.md's TODO 5 follow-up): before this, such an
    interior hard joint would drift by ~2-4cm post-FABRIK even though it
    matched its source exactly right after solve_penetrations, and could
    even throw off the leaf's own convergence (an already-inconsistent
    interior "shape prior" can push the single-chain target out of
    FABRIK's reach, falling back to its straight-line-extension case).

    Fixed by, for each chain, splitting it into consecutive sub-chains at
    every hard joint that lies on it (in root-to-leaf order, always
    including the leaf itself even if it isn't otherwise flagged) and
    running fabrik_chain() on each sub-chain independently, anchored at
    the *previous* sub-chain's own now-fixed endpoint. Every hard joint
    -- not just the final leaf -- is therefore hit exactly (when
    reachable from its own, now much shorter, sub-chain), and passing no
    hard_joints at all (the default) degenerates to exactly one segment
    per chain (root directly to leaf), i.e. the original single-target
    behavior -- so this is a strict generalization, not a behavior
    change for chains with zero interior hard joints.

    `warm_start` (opt-in, off by default -- typically the *previous
    frame's* own return value): seeds fabrik_chain's initial shape guess
    for *free* (non-hard) joints from it instead of from this frame's
    own `desired_positions`, in an attempt to bias a genuinely
    underdetermined free joint (e.g. a knee with no ground contact of
    its own, mid-chain between a fixed root and a hard/exact leaf) toward
    the same "elbow" solution as the previous frame rather than an
    arbitrary one. Hard/root joints are never overridden -- fabrik_chain
    always takes a segment's chain[0] verbatim as a fixed anchor and
    never reassigns it, so warm-starting *that* would permanently stick
    the whole segment to a stale prior-frame root position (a real bug
    hit and fixed while developing this).

    NOT promoted to an unconditional default (unlike
    FabrikHardTransitionSmoother, see its own docstring): measured to
    reduce jitter substantially in combination with that smoother on
    PushUp's worst frames (where many joints are simultaneously free and
    underdetermined), but *increases* jitter on ordinary, previously-
    clean motions with fast single-limb movement (measured: Praying ->
    Ortiz's LeftHandMiddle3/LeftHand jaggedness got 40%/220% *worse*) --
    biasing a free joint toward the *previous* frame's elbow fights
    against genuinely fast, large frame-to-frame motion instead of just
    damping noise. Intended to be enabled only for specific problem
    motions (PushUp) via each build_*_scene function's own
    `fabrik_warm_start` parameter, not left on globally."""
    resolved = dict(desired_positions)
    hard_joints = hard_joints or set()
    if warm_start is not None:
        for j in resolved:
            if j not in hard_joints:
                resolved[j] = warm_start.get(j, resolved[j])

    def solve_segment(anchor: str, leaf: str) -> None:
        chain = joint_path(anchor, leaf, parents)
        bone_lengths = [edge_lengths[chain[i + 1]] for i in range(len(chain) - 1)]
        positions = {j: resolved[j] for j in chain}
        target = desired_positions[leaf]
        resolved.update(fabrik_chain(positions, chain, bone_lengths, target))

    def solve(chain_root: str, leaf: str) -> None:
        chain = joint_path(chain_root, leaf, parents)
        hard_on_chain = [j for j in chain[1:] if j in hard_joints]
        if leaf not in hard_on_chain:
            hard_on_chain.append(leaf)

        anchor = chain[0]
        for h in hard_on_chain:
            solve_segment(anchor, h)
            anchor = h

    solve("Hips", "Head")
    for side in skeleton.SIDES:
        solve("Hips", skeleton._side_name(side, "ToeBase"))
        solve("Spine2", skeleton.hand_tip_bone(side))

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


def _swing_rotation(old_dir: np.ndarray, new_dir: np.ndarray) -> "np.ndarray | None":
    """3x3 minimal rotation matrix taking unit vector old_dir to unit
    vector new_dir (pure swing, no twist around the resulting axis).
    None if the vectors already coincide (no rotation needed) or are
    exactly opposite (undefined axis -- practically never hit here)."""
    from mathutils import Matrix, Vector

    axis = np.cross(old_dir, new_dir)
    axis_len = np.linalg.norm(axis)
    angle = float(np.arccos(np.clip(np.dot(old_dir, new_dir), -1.0, 1.0)))
    if axis_len < 1e-9 or angle < 1e-9:
        return None
    return np.array(Matrix.Rotation(angle, 4, Vector(axis / axis_len)))[:3, :3]


def _best_fit_rotation(
    old_dirs: list[np.ndarray], new_dirs: list[np.ndarray], weights: "list[float] | None" = None
) -> "np.ndarray | None":
    """3x3 rotation minimizing sum_i weights[i] * |R @ old_dirs[i] -
    new_dirs[i]|^2 (the weighted Kabsch / orthogonal Procrustes
    solution, via SVD), for when a single bone has more than one tracked
    child and therefore can't be exactly aimed at all of them
    individually -- see apply_fabrik_to_armature's docstring for why
    this is needed. With exactly one direction pair this reduces to the
    same minimal swing _swing_rotation gives regardless of weight (both
    are the unique minimal rotation aligning one vector to another), so
    this subsumes the single-child case too; kept as a separate simpler
    path there purely because it doesn't need an SVD for one pair."""
    if weights is None:
        weights = [1.0] * len(old_dirs)
    h = np.zeros((3, 3))
    for old_dir, new_dir, w in zip(old_dirs, new_dirs, weights):
        h += w * np.outer(old_dir, new_dir)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _slerp_rotation_matrix(rot_a: np.ndarray, rot_b: np.ndarray, t: float) -> np.ndarray:
    """Quaternion slerp between two 3x3 rotation matrices, used to blend
    apply_fabrik_to_armature's per-bone rotation across a hard_joints
    topology transition (see that function's `resolved_positions_prev`
    docstring). A slerp between two valid rotations is itself always a
    valid rotation, so posing a bone from it via FK still preserves that
    bone's own rest length exactly, regardless of t -- unlike lerping the
    two topologies' raw *positions*, which is not itself bond-length
    exact in general (bone length is a nonlinear function of endpoint
    positions)."""
    from mathutils import Matrix

    if t >= 1.0 - 1e-9:
        return rot_b
    if t <= 1e-9:
        return rot_a
    qa = Matrix(rot_a.tolist()).to_quaternion()
    qb = Matrix(rot_b.tolist()).to_quaternion()
    if qa.dot(qb) < 0.0:
        qb = -qb
    return np.array(qa.slerp(qb, t).to_matrix())


class FabrikHardTransitionSmoother:
    """Smooths the position discontinuity apply_fabrik()/apply_fabrik_to_
    armature() otherwise show when a joint enters or leaves solve_
    penetrations()'s hard_joints set between consecutive frames (CLAUDE.md
    TODO 5 follow-up, "PushUp stage-3 jitter"). apply_fabrik()'s chain-
    splitting is a *discrete* function of hard_joints membership: a joint
    transitioning from "exact anchor" to "free interior point" (or back)
    can visibly jump several cm even when its own *desired* position
    barely changed (solve_penetrations' own penetrating_hard value is
    already continuous at its own H^B==0 boundary via its max() trick) --
    because the rest of its chain
    is now solved under a fundamentally different topology, and a
    genuinely underdetermined free joint (e.g. a knee/elbow with no
    ground contact of its own) has no unique FABRIK solution to begin
    with, so it can land in a different, similarly bond-length-valid
    "elbow" configuration each frame.

    Root-caused via a frame-by-frame diagnostic on PushUp-Ybot -> Ortiz
    (its worst case: ~17 of 22 tracked joints simultaneously near the
    ground at the pose's extremes, so several joints' hard_joints
    membership changes across the ~6-frame window where the body lifts
    off or settles back onto the ground): contact-joint identity itself
    (sticky_contact_joint) stays perfectly stable there, so the earlier-
    documented "contact re-picking" explanation for this region's
    instability was imprecise -- the real mechanism is this hard_joints
    topology churn, confirmed directly (a joint's raw FABRIK position
    jumped several cm between two consecutive frames whose hard_joints
    set was *identical*, ruling out a pure per-frame-independent-solve
    coincidence and pointing at the free-joint elbow-ambiguity mechanism
    above).

    Fix: maintain a `reference_hard` set (the topology last fully
    settled on). Each frame whose own hard_joints differs from it opens
    (or extends) a `window`-frame blend, with a cosine-eased weight
    ramping 0->1, always retargeting toward the *latest* observed
    hard_joints so a "busy" stretch of several back-to-back sub-
    transitions (exactly PushUp's case) blends smoothly against the
    original pre-streak topology throughout, rather than snapping to
    each intermediate topology in turn or restarting the ramp from
    scratch on every sub-transition (both tried and found to reintroduce
    steps of their own). `reference_hard` only updates, to whatever the
    latest target was, once the window fully closes.

    Verified via before/after jaggedness (mean |second-difference| of
    world-space joint position, the same jitter metric used throughout
    this project) on PushUp-Ybot -> Ortiz's opening frames: 5-58%
    reduction across the affected joints (largest wins on RightLeg
    -39%/58% combined-mode, LeftLeg, LeftFoot, LeftToeBase, Neck; more
    modest ~5-15% on Hips/UpLeg/Spine, which sit closest to the anchor
    and therefore inherit the least benefit from smoothing a *child*
    topology's transition). Confirmed numerically *identical* (matching
    to sub-micrometer resolved positions) on every other tested motion
    (Praying/Stand/Thinking x Ortiz/Kaya) -- those rarely have more than
    one joint's hard-status changing at a time, so the window opens and
    fully closes again before any second transition can even occur,
    making this a strict improvement with no observed downside anywhere
    it was tested, unlike apply_fabrik's own optional `warm_start` (see
    its docstring) which is NOT similarly safe as an unconditional
    default."""

    def __init__(self, initial_hard: "set[str]", window: int = 5):
        self.reference_hard = set(initial_hard)
        self.window = window
        self._window_start: "int | None" = None

    def weight_for(self, frame: int, current_hard: "set[str]") -> "tuple[float, set[str]]":
        """Returns (blend_weight, old_hard) for this frame -- old_hard is
        a snapshot of `reference_hard` taken *before* any update this
        call might make (so a caller computing an "old-topology" FABRIK
        result always blends against the topology actually in effect
        going into this frame, not one already advanced past it)."""
        old_hard = set(self.reference_hard)
        if current_hard == self.reference_hard:
            self._window_start = None
            return 1.0, old_hard
        if self._window_start is None:
            self._window_start = frame
        t = (frame - self._window_start + 1) / self.window
        t = max(0.0, min(1.0, t))
        weight = 0.5 - 0.5 * np.cos(np.pi * t)
        if t >= 1.0:
            self.reference_hard = set(current_hard)
            self._window_start = None
        return weight, old_hard


def _subtree_needs_exact_placement(parents: dict[str, "str | None"], hard_joints: "set[str]") -> dict[str, bool]:
    """For every joint, whether it or any joint in its own subtree
    (its descendants, per `parents`) is in `hard_joints` -- used to
    weight apply_fabrik_to_armature's Kabsch fit so a parent with
    multiple children (Hips -> Spine/LeftUpLeg/RightUpLeg; Spine2 ->
    Neck/LeftArm/RightArm) favors whichever child actually leads to an
    exact ground/contact correction over one that doesn't (e.g. a
    kneeling pose's legs over its spine), rather than treating every
    child as equally important."""
    children: dict[str, list[str]] = {}
    for j, p in parents.items():
        if p is not None:
            children.setdefault(p, []).append(j)

    result: dict[str, bool] = {}

    def compute(j: str) -> bool:
        if j in result:
            return result[j]
        needs = j in hard_joints or any(compute(c) for c in children.get(j, []))
        result[j] = needs
        return needs

    for j in parents:
        compute(j)
    return result


def apply_fabrik_to_armature(
    target_armature: "bpy.types.Object",
    target_joint_map: dict[str, str],
    parents: dict[str, "str | None"],
    resolved_positions: dict[str, np.ndarray],
    hard_joints: "set[str] | None" = None,
    damp_large_corrections: bool = False,
    resolved_positions_prev: "dict[str, np.ndarray] | None" = None,
    blend_weight: float = 1.0,
    prioritize_small_angles: bool = False,
) -> None:
    """Rotate each bone (spanning parent_joint -> child_joint(s)) to aim
    from its current head towards resolved_positions[child_joint],
    processing joints top-down (a parent's correction is applied, and
    takes effect, before its children are read) so the *armature* -- and
    therefore its skinned mesh, which deforms off it -- visually
    reflects apply_fabrik's result, not just the separately-drawn sphere
    visualization.

    This is a pure swing (minimal-rotation) rotation, no twist added,
    which is also consistent with the paper's own "minimal twist"
    assumption (paper-sup.pdf Section 2). Since resolved_positions is
    already bone-length-consistent (the whole point of FABRIK), aiming
    bone `parent_joint` at its child's resolved position necessarily
    lands the child's own head *exactly* there: |resolved[child] -
    resolved[parent]| already equals the bone's own rigged length by
    construction.

    Bug fixed here: some parent joints have *more than one* tracked
    child at once (Hips -> Spine/LeftUpLeg/RightUpLeg; Spine2 ->
    Neck/LeftArm/RightArm) -- a single bone only has one orientation, so
    rotating it once per child (the original approach) meant each
    child's rotation silently overwrote the previous child's, leaving
    only the *last*-processed child correctly aligned and every earlier
    sibling thrown off by however much the later rotation(s) moved the
    shared parent bone afterward. This was invisible to bond-length-only
    checks (a rotation always preserves the bone's own length from
    wherever the parent *currently* is, correct or not) but produced
    exactly the multi-contact symptom reported against apply_fabrik
    (see its docstring) once more than one joint on the same chain
    started actually needing an exact position. Fixed by grouping
    children by their shared parent bone first, then applying *one*
    rotation per parent bone that best-fits *all* of that bone's tracked
    children at once (_best_fit_rotation, Kabsch/SVD) instead of one
    (mutually overwriting) rotation per child. For the common
    single-child case this reduces to exactly the previous minimal-swing
    behavior; multi-child parents (Hips, Spine2) now get the least-
    squares-optimal single compromise rotation instead of an arbitrary
    processing-order-dependent one -- some residual per-child direction
    error is unavoidable there (one rotation can't hit three independent
    targets exactly).

    `hard_joints` (typically solve_penetrations()'s own second return
    value, threaded through from apply_fabrik) weights that compromise:
    a child whose own subtree contains an exact ground/contact
    correction (e.g. a kneeling pose's leg, leading down to a grounded
    knee or toe) is weighted far more heavily than a sibling that
    doesn't (e.g. the spine, when nothing torso-level is grounded) --
    without this, an equal-weight compromise still visibly favors
    whichever sibling happens to need the *least* correction, at the
    direct expense of the one the whole point of the ground-contact fix
    was to get right. Falls back to equal weighting (1.0 for every
    child) when not given.

    Bug fixed here (CLAUDE.md TODO 6 follow-up, "hand near knee" pose
    collapse on Clap-Ybot): that subtree-membership boost used to be a
    flat 4x regardless of *how far* the child's own target had drifted
    from its current direction, or of *why* it had drifted that far.
    Whether trusting a big drift heavily is safe turns out to depend on
    which caller is asking:

    - This function's first, post-FABRIK caller (build_fabrik_scene, and
      build_semantic_optimized_scene's own intermediate re-pose used only
      to seed the optimizer) feeds in `resolved_positions` straight from
      apply_fabrik's FABRIK-chain solve -- which is itself already
      obligated to chase the hard joints as exactly as the chain topology
      allows. A big rotation there (measured up to ~55-63 deg on
      StandUp's sit-to-stand transition) reflects a genuine, deliberate
      pose change the FABRIK solve worked out on purpose, and trusting it
      heavily is exactly the point -- damping it here was tried and
      measured to *increase* the grounded leg's own positional error
      (vs. its own resolved_positions target) by up to ~4.5cm on
      StandUp, for no corresponding benefit. `damp_large_corrections`
      defaults to False (flat HARD_WEIGHT, the original behavior) for
      this reason, and both of this caller's call sites leave it at that
      default.
    - This function's second, post-optimize_frame/regularize_chain
      caller (build_semantic_optimized_scene's *final* re-pose) instead
      feeds in `final_positions`, where only the exact hard joints
      themselves are still pinned (optimize_frame zeroes their offset,
      regularize_chain skips them) -- an *intermediate* joint like UpLeg
      is a free variable the optimizer can and does move for reasons
      (cross-limb semantic proximity to an unrelated body part) that
      have nothing to do with keeping its grounded descendant correct.
      On Clap's hand-near-knee frames this pulled UpLeg through a
      ~50-58 deg rotation with no FABRIK-style obligation behind it --
      trusting *that* at 4x weight dragged the entire Spine/Neck/Head
      chain (Hips's non-hard sibling) through nearly the same angle,
      measured up to ~29cm of pure torso distortion, while the leg's own
      error wasn't even meaningfully reduced (same "symmetric conflict"
      floor noted below, reached via a different root cause: a single
      rotation fundamentally cannot cheaply honor one child's *large*
      reorientation without dragging a low-weight sibling almost as
      far). This caller passes `damp_large_corrections=True`.

    When `damp_large_corrections` is True, each hard child's weight
    scales down as the rotation angle its own target actually demands
    grows past a small-correction range: full HARD_WEIGHT trust below
    ~20 deg (covers a genuinely grounded hand/foot surviving semantic
    optimization with only a few degrees of drift, e.g. StandUp's
    planted hand: 3.6-6.8 deg, still fully boosted), decaying smoothly to
    no boost at all (equal 1.0 weight, same as any ordinary joint) by
    ~45 deg -- exactly the Clap failure mode's regime. Verified this
    fixes Clap (measured torso-vs-FABRIK displacement 25-29cm -> under
    1.4-6.3cm across sampled frames, both targets) without regressing
    StandUp's legitimate small-angle grounded-hand case.

    `resolved_positions_prev`/`blend_weight` (CLAUDE.md TODO 5 follow-up,
    "PushUp stage-3 jitter" -- see FabrikHardTransitionSmoother's own
    docstring for the full root-cause writeup): when given, each bone's
    rotation is computed *twice* -- once aiming at `resolved_positions`
    (as always) and once at `resolved_positions_prev` -- and the two
    rotations are quaternion-slerped by `blend_weight` (0 = fully the
    "prev"/old-topology result, 1 = fully the normal result, the
    default) before being applied. This is exact regardless of weight:
    slerping two valid rotations is itself always a valid rotation, so
    FK from it still preserves every bone's own rest length exactly --
    unlike lerping the two topologies' raw positions, which would not
    be bond-length exact in general.

    `prioritize_small_angles` (CLAUDE.md TODO 5 follow-up, "Spine
    ground-penetrates during PushUp even though its own solve_
    penetrations target is correct"): user report, PushUp-Ybot -> Ortiz
    -- the Spine sphere sits correctly on the ground through frame 4,
    then sinks progressively deeper through frame 7 (-1.1cm -> -5.9cm)
    even though solve_penetrations' own desired height for Spine stays
    exactly 0 the whole time. Root-caused: Hips has three tracked
    children (Spine, LeftUpLeg, RightUpLeg), and during this stretch the
    legs are leaving hard_joints (see FabrikHardTransitionSmoother's own
    docstring) and each demanding a large reorientation (measured
    30-56 deg) while Spine, already correctly placed, needs almost none
    (2-6 deg) -- but `needs_exact` is True for all three, so they get
    equal HARD_WEIGHT in the compromise rotation, and the legs' much
    larger demanded angles dominate the least-squares fit, dragging
    Spine (rigidly attached to the same Hips bone) away from its own
    already-correct position and into the ground. This is the same
    underlying "single rotation can't satisfy multiple children with
    very different demands" limitation already documented above for
    `damp_large_corrections` (which *reduces* trust in a large angle),
    just reached from the opposite direction here: instead of damping
    the legs' large, genuinely-needed corrections (tried implicitly by
    reusing `damp_large_corrections` for this caller and rejected in an
    earlier follow-up -- it measurably *increases* leg error for no
    benefit, since a large angle here reflects deliberate FABRIK work,
    not noise), this *boosts* trust in whichever child needs the
    *smallest* angle -- full PRIORITY_BOOST (5x) at <=5 deg, fading to
    no boost by 30 deg. Cheap to satisfy a near-zero-angle child (it
    barely constrains the compromise rotation at all), so there's no
    equivalent downside to boosting it the way damping a large one has.
    Off by default; see build_fabrik_scene's own use of it for
    verification numbers."""
    from mathutils import Matrix

    needs_exact = _subtree_needs_exact_placement(parents, hard_joints) if hard_joints else {}
    # Modest, not extreme: measured directly (see CLAUDE.md's TODO 5
    # follow-up) that when a parent's multiple hard children conflict
    # with *each other* (e.g. a symmetric kneel grounding both legs),
    # their mutual incompatibility is a hard geometric floor no
    # reweighting can cross -- a single rotation preserves the angle
    # between any two of a bone's children exactly, so if solve_
    # penetrations/FABRIK independently corrected two siblings to a
    # mutually-inconsistent angle, raising their weight (even to 1000)
    # doesn't measurably improve either of them, it just needlessly
    # sacrifices the *other* (non-conflicting) siblings' accuracy (e.g.
    # the spine) for nothing. This value mainly helps the asymmetric
    # case (one hard child, one soft sibling), where it's unambiguously
    # beneficial and has no such floor.
    HARD_WEIGHT = 4.0
    # Angle range (see this function's docstring for how these were
    # picked) over which a hard child's weight decays from full
    # HARD_WEIGHT trust down to no boost at all: comfortably above every
    # legitimate case measured (kneeling legs ~4-11 deg, a genuinely
    # grounded hand surviving semantic optimization ~4-7 deg) and
    # comfortably below the Clap failure mode (~50-58 deg).
    ANGLE_FULL_TRUST = np.radians(20.0)
    ANGLE_NO_TRUST = np.radians(45.0)
    # See `prioritize_small_angles`'s use below.
    PRIORITY_BOOST = 5.0
    PRIORITY_ANGLE_FULL = np.radians(5.0)
    PRIORITY_ANGLE_NONE = np.radians(30.0)

    depth_order = _joint_depth_order(parents)
    children_by_parent: dict[str, list[str]] = {}
    parent_first_seen: dict[str, int] = {}
    for i, child in enumerate(depth_order):
        parent = parents.get(child)
        if parent is None or parent not in resolved_positions:
            continue
        children_by_parent.setdefault(parent, []).append(child)
        parent_first_seen.setdefault(parent, i)

    for parent in sorted(children_by_parent, key=lambda p: parent_first_seen[p]):
        children = children_by_parent[parent]
        bone_name = target_joint_map[parent]
        pose_bone = target_armature.pose.bones[bone_name]

        world = np.array(target_armature.matrix_world, dtype=np.float64)
        world_inv = np.linalg.inv(world)
        current_matrix = world @ np.array(pose_bone.matrix, dtype=np.float64)
        parent_head = current_matrix[:3, 3]

        old_dirs, new_dirs, prev_dirs, weights = [], [], [], []
        for child in children:
            child_head = _joint_head_world(target_armature, target_joint_map[child])
            old_dir = child_head - parent_head
            old_len = np.linalg.norm(old_dir)
            # Aimed from the *actual* current parent_head, not
            # resolved_positions[parent] -- for a parent whose own
            # parent had multiple children (see this function's
            # docstring), parent_head can only ever land close to, not
            # exactly on, resolved_positions[parent]. Using the ideal
            # (unreachable) value here instead of where the bone
            # actually is would aim this child in a subtly wrong
            # direction on top of that already-unavoidable error,
            # compounding it further down the chain for no reason --
            # aiming from parent_head is the provably closest this
            # child's own fixed-bond-length placement can get to its
            # target given where its parent actually ended up.
            new_dir = resolved_positions[child] - parent_head
            new_len = np.linalg.norm(new_dir)
            if old_len < 1e-9 or new_len < 1e-9:
                continue
            old_dirs.append(old_dir / old_len)
            new_dirs.append(new_dir / new_len)
            if resolved_positions_prev is not None:
                prev_dir = resolved_positions_prev[child] - parent_head
                prev_len = np.linalg.norm(prev_dir)
                prev_dirs.append(prev_dir / prev_len if prev_len > 1e-9 else new_dir / new_len)
            if not needs_exact.get(child):
                weights.append(1.0)
            elif not damp_large_corrections:
                weights.append(HARD_WEIGHT)
            else:
                angle = float(np.arccos(np.clip(np.dot(old_dir / old_len, new_dir / new_len), -1.0, 1.0)))
                if angle <= ANGLE_FULL_TRUST:
                    trust = 1.0
                elif angle >= ANGLE_NO_TRUST:
                    trust = 0.0
                else:
                    t = (angle - ANGLE_FULL_TRUST) / (ANGLE_NO_TRUST - ANGLE_FULL_TRUST)
                    trust = 0.5 * (1.0 + np.cos(np.pi * t))
                weights.append(1.0 + (HARD_WEIGHT - 1.0) * trust)

            if prioritize_small_angles and needs_exact.get(child):
                # Boost (not damp) a child whose own required rotation is
                # small -- see this function's own docstring, "Spine
                # dragged by conflicting leg corrections" follow-up.
                # Opposite direction from damp_large_corrections above
                # (which reduces trust in a LARGE angle): this instead
                # increases trust in a SMALL one, so a child that's
                # already nearly correct (e.g. Spine, needing ~2-6 deg)
                # isn't outvoted by siblings independently demanding a
                # large, mutually-different reorientation (e.g. legs
                # leaving hard_joints mid-transition, needing 30-56 deg)
                # -- satisfying the small-angle child costs the
                # compromise rotation almost nothing, so there's no
                # reason not to prioritize it.
                angle_small = float(np.arccos(np.clip(np.dot(old_dir / old_len, new_dir / new_len), -1.0, 1.0)))
                if angle_small <= PRIORITY_ANGLE_FULL:
                    small_trust = 1.0
                elif angle_small >= PRIORITY_ANGLE_NONE:
                    small_trust = 0.0
                else:
                    t = (angle_small - PRIORITY_ANGLE_FULL) / (PRIORITY_ANGLE_NONE - PRIORITY_ANGLE_FULL)
                    small_trust = 0.5 * (1.0 + np.cos(np.pi * t))
                weights[-1] *= 1.0 + (PRIORITY_BOOST - 1.0) * small_trust

        if not old_dirs:
            continue
        rot = _swing_rotation(old_dirs[0], new_dirs[0]) if len(old_dirs) == 1 else _best_fit_rotation(old_dirs, new_dirs, weights)
        if rot is None:
            rot = np.eye(3)

        if resolved_positions_prev is not None and blend_weight < 1.0:
            rot_prev = _swing_rotation(old_dirs[0], prev_dirs[0]) if len(old_dirs) == 1 else _best_fit_rotation(old_dirs, prev_dirs, weights)
            if rot_prev is None:
                rot_prev = np.eye(3)
            rot = _slerp_rotation_matrix(rot_prev, rot, blend_weight)

        # Rotate current_matrix about parent_head (world space), then
        # convert back to armature space for assignment.
        to_origin = np.eye(4)
        to_origin[:3, 3] = -parent_head
        back = np.eye(4)
        back[:3, 3] = parent_head
        rot4 = np.eye(4)
        rot4[:3, :3] = rot
        new_world_matrix = back @ rot4 @ to_origin @ current_matrix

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
    sticky: bool = True,
    smooth: "bool | None" = None,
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

    The vertical shift's own contact-joint selection and dz value both go
    through compute_dz_sequence, which (not from the paper -- see its own
    and sticky_contact_joint's/_apply_lowpass_dz's docstrings) sticks with
    a locked contact joint across frames rather than re-picking fresh each
    frame, and Gaussian-smooths the resulting dz sequence across the whole
    animation, to suppress the world-place Z jittering documented in
    CLAUDE.md.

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

    dz_sequence = compute_dz_sequence(
        target_armature, source_armature, rotation_bone_map, target_joint_map, source_joint_map,
        target_joint_spheres, source_joint_spheres, offsets, source_offsets, start, end,
        sticky=sticky, smooth=smooth,
    )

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

        _, dz = dz_sequence[frame]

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
    follow-up; hidden by default per import_additive's own hide_mesh
    default, toggle it in Blender's outliner to show it), are moved by
    the same x_offset, so neither is left behind at x=0 while the
    spheres show up next to the target."""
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
    sticky: bool = True,
    smooth: "bool | None" = None,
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
    TODO 5, not applied here.

    The vertical shift's contact-joint selection/dz smoothing: see
    build_world_placed_scene's own docstring / compute_dz_sequence's."""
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

    dz_sequence = compute_dz_sequence(
        target_armature, source_armature, rotation_bone_map, target_joint_map, source_joint_map,
        target_joint_spheres, source_joint_spheres, offsets, source_offsets, start, end,
        sticky=sticky, smooth=smooth,
    )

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
        contact, dz = dz_sequence[frame]

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        target_armature.location = (dx, dy, dz)
        target_armature.keyframe_insert(data_path="location", frame=frame)

        # Eq. 16-20 operate on the "located" character (post Section 6.1
        # shift), not the pre-shift pose -- the shift is uniform across
        # the whole rigid body, so it's just += dz on every height.
        shifted_heights = {j: h + dz for j, h in target_heights.items()}
        joint_offsets, _hard_joints = solve_penetrations(source_heights, shifted_heights, contact, parents, edge_lengths)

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
    sticky: bool = True,
    smooth: "bool | None" = None,
    fabrik_warm_start: bool = False,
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
    itself is right.

    The vertical shift's contact-joint selection/dz smoothing: see
    build_world_placed_scene's own docstring / compute_dz_sequence's.

    A FabrikHardTransitionSmoother (see its own docstring) is always
    applied -- verified as a strict improvement with no observed
    downside on every tested motion, so unlike sticky/smooth it isn't
    exposed as a toggle. `fabrik_warm_start` (opt-in, off by default --
    see apply_fabrik's own docstring for why) additionally seeds each
    frame's free-joint FABRIK shape prior from the previous frame's own
    result; pass True only for motions with many simultaneous hard/free
    joint transitions (PushUp), not as a general default."""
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

    dz_sequence = compute_dz_sequence(
        target_armature, source_armature, rotation_bone_map, target_joint_map, source_joint_map,
        target_joint_spheres, source_joint_spheres, offsets, source_offsets, start, end,
        sticky=sticky, smooth=smooth,
    )

    hard_transition_smoother: "FabrikHardTransitionSmoother | None" = None
    prev_resolved: "dict[str, np.ndarray] | None" = None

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
        contact, dz = dz_sequence[frame]

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        shift = np.array([dx, dy, dz])
        shifted_heights = {j: h + dz for j, h in target_heights.items()}
        joint_offsets, hard_joints = solve_penetrations(source_heights, shifted_heights, contact, parents, edge_lengths)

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

        if hard_transition_smoother is None:
            hard_transition_smoother = FabrikHardTransitionSmoother(hard_joints)
        weight, old_hard = hard_transition_smoother.weight_for(frame, hard_joints)

        warm_start = prev_resolved if fabrik_warm_start else None
        resolved_positions = apply_fabrik(desired_positions, parents, edge_lengths, hard_joints, warm_start=warm_start)
        prev_resolved = resolved_positions

        # Rotate the actual armature bones to match the FABRIK result --
        # so the skeleton and its skinned mesh move too, not just the
        # spheres below (which are placed from a *fresh* read of the
        # now-corrected pose, no more manual delta-shifting needed).
        if weight < 1.0:
            resolved_old = apply_fabrik(desired_positions, parents, edge_lengths, old_hard, warm_start=warm_start)
            apply_fabrik_to_armature(
                target_armature, target_joint_map, parents, resolved_positions, hard_joints,
                resolved_positions_prev=resolved_old, blend_weight=weight,
            )
        else:
            apply_fabrik_to_armature(target_armature, target_joint_map, parents, resolved_positions, hard_joints)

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


def build_semantic_optimized_scene(
    result: FitResult,
    offsets: dict[str, tuple[str, np.ndarray]],
    target_armature: "bpy.types.Object",
    source_armature: "bpy.types.Object",
    specs: list[skeleton.SphereSpec],
    source_result: FitResult,
    source_offsets: dict[str, tuple[str, np.ndarray]],
    source_specs: list[skeleton.SphereSpec],
    num_iterations: int = 10,
    alternate_sweep: bool = False,
    sticky: bool = True,
    smooth: "bool | None" = None,
    fabrik_warm_start: bool = False,
) -> None:
    """TODO 6 (CLAUDE.md): paper.pdf Section 3.4's semantic-aware
    optimization loop + Section 3.4.3 regularization, layered on top of
    TODO 5's FABRIK-solved "Good Initialization" (build_fabrik_scene) --
    per frame, everything through `resolved_positions = apply_fabrik(...)`
    is identical to build_fabrik_scene; this then hands that result to
    semantic.optimize_frame (Section 3.2's semantic-aware objective,
    minimized via Section 8's heuristic K-link joint update, restricted
    to limb joints per Section 3.4.2) and semantic.regularize_chain
    (Section 8.2) before reconstructing rotations (apply_fabrik_to_
    armature, reused as-is -- it already implements the same
    minimal-twist swing-to-target idea as Eq. 16) and baking the final
    pose + spheres.

    The armature is posed *twice* per frame with apply_fabrik_to_armature:
    once right after FABRIK, purely to read off consistent (bone-matrix-
    derived, not incrementally-offset-tracked) sphere centers to seed
    optimize_frame's per-iteration semantic-loss evaluation; then again
    with the final optimized+regularized positions, which is what
    actually gets keyframed. The intermediate sphere centers optimize_
    frame tracks internally (via Eq. 7's linear offset accumulation) are
    otherwise discarded once the loop ends -- only the final joint
    positions matter for the second, authoritative pose.

    alternate_sweep is passed straight through to semantic.optimize_frame
    -- see its own docstring and update_chain's `reverse` docs. Off by
    default (matching the paper's own algorithm exactly); pass True for
    the experimental variant that lets knee/ankle/elbow/wrist actually
    respond to the semantic objective instead of staying frozen.

    The vertical shift's contact-joint selection/dz smoothing: see
    build_world_placed_scene's own docstring / compute_dz_sequence's.

    A FabrikHardTransitionSmoother is always applied to the *first*
    (FABRIK-seeding) apply_fabrik_to_armature call only, same as
    build_fabrik_scene -- see FabrikHardTransitionSmoother's own
    docstring. Not applied to the second (final, post-optimize_frame/
    regularize_chain) call: that would require re-running the whole
    optimize_frame+regularize_chain pipeline a second time per blend-
    window frame under the old topology too, and by the time execution
    reaches that second call, the smoothed `resolved_positions`/
    `fabrik_sphere_centers` already seeded a less-discontinuous starting
    point for the optimizer, which is judged sufficient without that
    extra cost. `fabrik_warm_start` (opt-in, off by default): see
    build_fabrik_scene's own docstring and apply_fabrik's."""
    from .blender_export import SPHERE_COLOR, _get_material
    from . import semantic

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
    chains = semantic.limb_chains(parents)

    all_bone_names = {spec.joint_a for spec in specs} | {spec.joint_b for spec in specs if spec.joint_b}
    bind = bone_bind_matrices(target_armature)
    bind_positions = {name: bind[resolve_bone_name(name, target_bone_names)][:3, 3] for name in all_bone_names}
    l = semantic.sphere_axial_fractions(specs, result.spheres, bind_positions)
    mask = semantic.penetration_mask(result.spheres)
    target_radii = np.array([s.radius for s in result.spheres])

    root_joint = "Hips"

    root = bpy.data.collections.new("Semantic-Optimized Spheres")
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

    dz_sequence = compute_dz_sequence(
        target_armature, source_armature, rotation_bone_map, target_joint_map, source_joint_map,
        target_joint_spheres, source_joint_spheres, offsets, source_offsets, start, end,
        sticky=sticky, smooth=smooth,
    )

    hard_transition_smoother: "FabrikHardTransitionSmoother | None" = None
    prev_resolved: "dict[str, np.ndarray] | None" = None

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
        contact, dz = dz_sequence[frame]

        source_root_xy = _joint_head_world(source_armature, source_joint_map[root_joint])[:2]
        target_root_xy = _joint_head_world(target_armature, target_joint_map[root_joint])[:2]
        dx, dy = source_root_xy - target_root_xy

        shift = np.array([dx, dy, dz])
        shifted_heights = {j: h + dz for j, h in target_heights.items()}
        joint_offsets, hard_joints = solve_penetrations(source_heights, shifted_heights, contact, parents, edge_lengths)

        desired_positions = {}
        for j, pos in joint_positions_unshifted.items():
            desired = pos + shift
            desired[2] += joint_offsets.get(j, 0.0)
            desired_positions[j] = desired

        target_armature.location = (dx, dy, dz + joint_offsets.get(root_joint, 0.0))
        bpy.context.view_layer.update()

        if hard_transition_smoother is None:
            hard_transition_smoother = FabrikHardTransitionSmoother(hard_joints)
        weight, old_hard = hard_transition_smoother.weight_for(frame, hard_joints)

        warm_start = prev_resolved if fabrik_warm_start else None
        resolved_positions = apply_fabrik(desired_positions, parents, edge_lengths, hard_joints, warm_start=warm_start)
        prev_resolved = resolved_positions

        # Pose once with the FABRIK result, purely to read off consistent
        # (bone-matrix-derived) sphere centers to seed this frame's
        # optimization loop -- see docstring.
        if weight < 1.0:
            resolved_old = apply_fabrik(desired_positions, parents, edge_lengths, old_hard, warm_start=warm_start)
            apply_fabrik_to_armature(
                target_armature, target_joint_map, parents, resolved_positions, hard_joints,
                resolved_positions_prev=resolved_old, blend_weight=weight,
            )
        else:
            apply_fabrik_to_armature(target_armature, target_joint_map, parents, resolved_positions, hard_joints)
        target_world = np.array(target_armature.matrix_world, dtype=np.float64)
        pose_mats = {
            pb.name: target_world @ np.array(pb.matrix, dtype=np.float64)
            for pb in target_armature.pose.bones
        }
        fabrik_sphere_centers = np.array(
            [
                (pose_mats[offsets[sphere.name][0]] @ np.append(offsets[sphere.name][1], 1.0))[:3]
                for sphere in result.spheres
            ]
        )

        source_sphere_centers_arr = np.array([source_sphere_centers[s.name] for s in source_result.spheres])
        source_radii_arr = np.array([s.radius for s in source_result.spheres])

        final_positions, _ = semantic.optimize_frame(
            specs,
            l,
            source_sphere_centers_arr,
            source_radii_arr,
            target_radii,
            mask,
            resolved_positions,
            fabrik_sphere_centers,
            edge_lengths,
            chains,
            num_iterations,
            alternate_sweep=alternate_sweep,
            hard_joints=hard_joints,
        )

        # Section 8.2: regularize against the pre-optimization (FABRIK)
        # pose -- "the copied motion" the paper refers to as a valid
        # reference, already in the target's own bone-length scale.
        # hard_joints is threaded through here too (see regularize_chain's
        # own docstring) -- otherwise a grounded ankle/wrist that
        # optimize_frame correctly left untouched gets its height
        # perturbed right back out by the twist regularization pass.
        for chain in chains:
            final_positions.update(semantic.regularize_chain(final_positions, resolved_positions, chain, hard_joints=hard_joints))

        apply_fabrik_to_armature(
            target_armature, target_joint_map, parents, final_positions, hard_joints, damp_large_corrections=True
        )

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


def build_pipeline_comparison_scene(
    source_fbx: str,
    target_skin_fbx: str,
    specs: list[skeleton.SphereSpec],
    num_iterations: int = 10,
    stage_spacing: float = 1.0,
    sticky: bool = True,
    smooth: "bool | None" = None,
    fabrik_warm_start: bool = False,
    alternate_sweep: bool = False,
) -> None:
    """Every retargeting stage's result, side by side in one file, each
    offset along +X so they don't overlap -- lets TODO 6's before/after
    (3_fabrik vs. 4_optimize) be compared directly, plus every earlier
    stage for the full picture. solve_penetrations is intentionally
    skipped as its own column: fabrik.py's build_fabrik_scene already
    runs it internally as FABRIK's own starting point (see
    apply_fabrik's caller in build_fabrik_scene), so a separate column
    would just repeat 3_fabrik's own input, not show anything new.

    Column order (0, stage_spacing, 2*stage_spacing, ... along +X):
    source reference, motion copy, world place, fabrik, optimize. Each
    target column is produced by freshly re-importing the target skin
    FBX (import_additive -- mesh hidden by default, same as every other
    output now) and running that stage's own build_*_scene function
    completely unmodified; the only difference from running each script
    standalone is a final rigid +X shift. That shift is applied by
    parenting every *new*, still-unparented object the build call
    created (the armature, its spheres -- the skin mesh is already
    parented to the armature, so it rides along automatically) to a
    per-stage Empty positioned at that column's X --
    the already-baked per-frame location/rotation keyframes never need
    touching, since a parent's static offset composes with the child's
    own animated local transform for free."""
    from mathutils import Matrix

    from .fbx_io import load_fbx
    from .kmeans import fit_spheres

    fit_scene = load_fbx(target_skin_fbx)
    result = fit_spheres(fit_scene, specs=specs)
    offsets = sphere_local_offsets(fit_scene, result, specs)

    source_fit_scene = load_fbx(source_fbx)
    source_result = fit_spheres(source_fit_scene, specs=specs)
    source_offsets = sphere_local_offsets(source_fit_scene, source_result, specs)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    source_armature = import_additive(source_fbx)
    build_source_reference_spheres(source_result, source_offsets, source_armature, x_offset=0.0)

    stages = [
        ("1_motion_copy", lambda ta: build_motion_copy_scene(result, offsets, ta, source_armature)),
        (
            "2_world_place",
            lambda ta: build_world_placed_scene(
                result, offsets, ta, source_armature, specs, source_result, source_offsets, specs,
                sticky=sticky, smooth=smooth,
            ),
        ),
        (
            "3_fabrik",
            lambda ta: build_fabrik_scene(
                result, offsets, ta, source_armature, specs, source_result, source_offsets, specs,
                sticky=sticky, smooth=smooth, fabrik_warm_start=fabrik_warm_start,
            ),
        ),
        (
            "4_optimize",
            lambda ta: build_semantic_optimized_scene(
                result, offsets, ta, source_armature, specs, source_result, source_offsets, specs,
                num_iterations=num_iterations, sticky=sticky, smooth=smooth, fabrik_warm_start=fabrik_warm_start,
                alternate_sweep=alternate_sweep,
            ),
        ),
    ]

    for i, (label, build_fn) in enumerate(stages, start=1):
        before = set(bpy.data.objects)
        target_armature = import_additive(target_skin_fbx)
        build_fn(target_armature)
        new_objs = [o for o in bpy.data.objects if o not in before]

        anchor = bpy.data.objects.new(f"Stage_{label}", None)
        anchor.location = (i * stage_spacing, 0.0, 0.0)
        bpy.context.scene.collection.objects.link(anchor)
        for obj in new_objs:
            if obj.parent is None:
                obj.parent = anchor
                obj.matrix_parent_inverse = Matrix.Identity(4)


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
