"""SPEC.md sphere fitting.

Every sphere is a link sphere (a joint-only sphere would just be a link
with t=0 degenerate to a point) -- there are no joint spheres at all
anymore; even the end effectors and single-joint torso segments are
defined as the link between two bones, using SphereSpec.t /
init_pos_bone to place the initial center.

1. Set initial center for every sphere (from skeleton.py + fbx_io.py).
2. Sample points from the related mesh of each link (skin-weight
   dominant bone, with a spatial-proximity fallback for bones that carry no
   skin weight, e.g. the *_End marker bones).
3. Assign each point to the nearest center.
4. Move each center to the smallest-enclosing-sphere center of its
   assigned points (see _smallest_enclosing_sphere) -- NOT the centroid.
Steps 3-4 repeat until convergence, as in k-means.

The final reported radius of each sphere is the *mean* distance from its
(smallest-enclosing-sphere) center to its member points, not the max --
a "typical" radius rather than one that's guaranteed to enclose every
point.

Only spheres with SphereSpec.competes=True (limb links, plus the
Hips/Spine/Spine1/LeftSpine2/RightSpine2 torso links) actually run the
nearest-center competition of steps 3-4, and only *within their own
group* (SphereSpec.group): each limb link is its own group (e.g.
"LeftArm-LeftForeArm"'s 3 sub-spheres compete only against each other,
never against "LeftForeArm-LeftHand"'s 3, even though they touch at the
elbow); Hips/Spine/Spine1/LeftSpine2/RightSpine2 likewise only compete
against each other. Within a group, its points (its bone's
skin-weight-dominant vertices) get redistributed among its spheres by
distance. Non-competing spheres (end effectors, and the Neck-Head/
Head-HeadTop_End spine links) skip the competition entirely and just use
their weight-based related-mesh points directly, moving their center to
that fixed set's smallest-enclosing-sphere center once -- otherwise a
sphere whose defining bone has no skin weight of its own (e.g. an
*_End/Middle4 marker bone) and starts out geometrically central to a
wide area ends up winning points that clearly belong to neighboring
spheres.
"""

from dataclasses import dataclass, field

import numpy as np

from . import skeleton
from .fbx_io import SceneData, resolve_bone_name

MIN_POINTS_PER_SPHERE = 20


@dataclass
class Sphere:
    name: str
    center: np.ndarray
    radius: float = 0.0
    point_count: int = 0
    dist_from_head: float = 0.0  # rig-space distance from the Head bone, for visualization


@dataclass
class FitResult:
    spheres: list[Sphere]
    iterations_run: int
    points: np.ndarray = field(repr=False)  # (N, 3) pool used for k-means
    assignment: np.ndarray = field(repr=False)  # (N,) sphere index per pool point

    def member_points(self, sphere_index: int) -> np.ndarray:
        """The final 'related mesh' points owned by one sphere, i.e. the
        points nearest to it after k-means converged."""
        return self.points[self.assignment == sphere_index]


def _resolve_positions(
    scene: SceneData, specs: "list[skeleton.SphereSpec]"
) -> dict[str, np.ndarray]:
    """canonical bone name -> world head position, for every joint
    referenced (as a sphere center or as a link endpoint) by the sphere
    specs."""
    available = list(scene.bone_world_head.keys())
    positions: dict[str, np.ndarray] = {}
    for spec in specs:
        for canonical in (spec.joint_a, spec.joint_b, spec.init_pos_bone, spec.lateral_bone):
            if canonical is None or canonical in positions:
                continue
            full_name = resolve_bone_name(canonical, available)
            positions[canonical] = scene.bone_world_head[full_name]
    return positions


def _dominant_bone_points(scene: SceneData, specs: "list[skeleton.SphereSpec]") -> dict[str, np.ndarray]:
    """mentioned bone -> (N, 3) array of world positions of the mesh
    vertices whose skin weight is dominated by that *exact* bone. No
    folding of child bones (fingers, shoulder, toe base, ...) onto a
    parent -- only vertices actually carried by the mentioned bone's own
    vertex group count.

    Takes `specs` (the actual list fit_spheres() is using) rather than
    calling skeleton.mentioned_bones() itself, so this always matches
    whatever specs a caller passed in -- otherwise a caller-supplied
    `specs` list with different joint_a names than the default would
    silently look up the wrong (stale, default-derived) vertex groups
    here, leaving the affected sphere with zero related points."""
    mentioned = {spec.joint_a for spec in specs}
    # Vertex-group names carry the FBX prefix (e.g. "mixamorig:LeftArm"),
    # so match by suffix.
    lookup = {name.lower(): name for name in mentioned}

    buckets: dict[str, list[np.ndarray]] = {c: [] for c in mentioned}

    for point in scene.points:
        best_bone, best_weight = None, 0.0
        for group_name, weight in point.weights.items():
            suffix = group_name.split(":")[-1].lower()
            canonical = lookup.get(suffix)
            if canonical is None:
                continue
            if weight > best_weight:
                best_bone, best_weight = canonical, weight
        if best_bone is not None:
            buckets[best_bone].append(point.position)

    return {bone: np.array(pts) if pts else np.empty((0, 3)) for bone, pts in buckets.items()}


def _spatial_fallback(center: np.ndarray, all_points: np.ndarray, k: int) -> np.ndarray:
    if len(all_points) == 0:
        return np.empty((0, 3))
    dists = np.linalg.norm(all_points - center, axis=1)
    k = min(k, len(all_points))
    nearest_idx = np.argpartition(dists, k - 1)[:k]
    return all_points[nearest_idx]


def _smallest_enclosing_sphere(
    points: np.ndarray, iterations: int = 2000, tol: float = 1e-7
) -> tuple[np.ndarray, float]:
    """The actual smallest sphere containing every point -- NOT the same
    thing as (centroid, max distance to centroid). The centroid minimizes
    average distance, not the max, so centering on it is only optimal for
    a perfectly symmetric point cloud; any lopsided cluster (the normal
    case for a bone-weighted mesh patch) gets a needlessly large radius.

    Uses the Badoiu-Clarkson iterative scheme: repeatedly step the center
    a shrinking fraction of the way towards whichever point is currently
    farthest away. This provably converges to the true minimum enclosing
    ball as iterations increase (unlike a fixed centroid, which doesn't
    move at all), and every step stays a valid enclosing sphere.
    """
    center = points.mean(axis=0)
    prev_radius = float(np.linalg.norm(points - center, axis=1).max())
    for t in range(1, iterations + 1):
        dists = np.linalg.norm(points - center, axis=1)
        farthest = points[np.argmax(dists)]
        center = center + (farthest - center) / (t + 1)
        radius = float(np.linalg.norm(points - center, axis=1).max())
        if abs(prev_radius - radius) < tol:
            break
        prev_radius = radius
    radius = float(np.linalg.norm(points - center, axis=1).max())
    return center, radius


def _kmeans_loop(
    pool: np.ndarray,
    centers: np.ndarray,
    max_iterations: int,
    tol: float,
    recenter: str = "meb",
) -> tuple[np.ndarray, np.ndarray, int]:
    """SPEC.md steps 3-4: assign each point to its nearest center, move
    each center to the centroid (recenter="centroid") or the smallest-
    enclosing-sphere center (recenter="meb", see _smallest_enclosing_sphere)
    of its assigned points, repeat until the centers stop moving (or
    max_iterations)."""
    assignment = np.empty(0, dtype=int)
    iterations_run = 0
    for iterations_run in range(1, max_iterations + 1):
        dists = np.linalg.norm(pool[:, None, :] - centers[None, :, :], axis=2)
        assignment = np.argmin(dists, axis=1)

        new_centers = centers.copy()
        max_shift = 0.0
        for k in range(len(centers)):
            members = pool[assignment == k]
            if len(members) == 0:
                continue
            new_center = members.mean(axis=0) if recenter == "centroid" else _smallest_enclosing_sphere(members)[0]
            max_shift = max(max_shift, float(np.linalg.norm(new_center - centers[k])))
            new_centers[k] = new_center

        centers = new_centers
        if max_shift < tol:
            break

    dists = np.linalg.norm(pool[:, None, :] - centers[None, :, :], axis=2)
    assignment = np.argmin(dists, axis=1)
    return centers, assignment, iterations_run


def _clamp_to_bone_third(
    center: np.ndarray, joint_a: np.ndarray, joint_b: np.ndarray, t_range: tuple[float, float]
) -> np.ndarray:
    """Keep a limb sub-sphere's fitted center within its own third of the
    bone: project onto the joint_a->joint_b axis, clamp that projection to
    t_range, and rebuild the point from the clamped axial position plus
    the original (unclamped) perpendicular offset -- so a sphere that
    genuinely needs to sit off-axis still can, it just can't slide past
    its neighbor along the bone."""
    bone = joint_b - joint_a
    bone_len = np.linalg.norm(bone)
    if bone_len < 1e-9:
        return center
    bone_dir = bone / bone_len

    t = float(np.dot(center - joint_a, bone_dir) / bone_len)
    t_clamped = min(max(t, t_range[0]), t_range[1])
    if t_clamped == t:
        return center

    perpendicular = center - (joint_a + t * bone_len * bone_dir)
    return joint_a + t_clamped * bone_len * bone_dir + perpendicular


def _symmetrize_left_right(spheres: list[Sphere], base_names: list[str]) -> None:
    """Force each Left<base>/Right<base> pair to share the same radius and
    a mirrored center (mirrored across the body's x=0 midline), averaging
    away whatever small asymmetry independent fitting on each side left
    behind. Mutates the Sphere objects in place."""
    by_name = {s.name: s for s in spheres}
    for base in base_names:
        left = by_name.get(f"Left{base}")
        right = by_name.get(f"Right{base}")
        if left is None or right is None:
            continue

        mirror = np.array([-1.0, 1.0, 1.0])
        avg_center = (left.center + right.center * mirror) / 2.0
        avg_radius = (left.radius + right.radius) / 2.0

        left.center = avg_center
        right.center = avg_center * mirror
        left.radius = avg_radius
        right.radius = avg_radius


def fit_spheres(
    scene: SceneData,
    max_iterations: int = 1,
    tol: float = 1e-4,
    recenter: str = "meb",
    specs: "list[skeleton.SphereSpec] | None" = None,
) -> FitResult:
    specs = specs if specs is not None else skeleton.build_sphere_specs()
    joint_positions = _resolve_positions(scene, specs)
    all_points = np.array([p.position for p in scene.points])

    dominant = _dominant_bone_points(scene, specs)

    # sphere name -> skin-weight-dominant vertices of its defining bone,
    # i.e. its "related mesh" (SPEC.md step 2). For links, the connecting
    # bone is named after the proximal joint (joint_a) in this rig.
    related_points: dict[str, np.ndarray] = {
        spec.name: dominant.get(spec.joint_a, np.empty((0, 3))) for spec in specs
    }

    centers = []
    for spec in specs:
        if spec.init_pos_bone is not None:
            center = joint_positions[spec.init_pos_bone]
        else:
            assert spec.joint_b is not None
            a, b = joint_positions[spec.joint_a], joint_positions[spec.joint_b]
            center = a + spec.t * (b - a)
        if spec.lateral_bone is not None:
            lateral_pos = joint_positions[spec.lateral_bone]
            center = center + spec.lateral_frac * (lateral_pos - center)
        centers.append(center)
    centers = np.array(centers, dtype=np.float64)

    # Rig-space distance from the Head bone, using each sphere's *initial*
    # (pre-k-means) center -- purely a function of the rig's rest-pose
    # geometry, so left/right mirror-symmetric spheres get exactly the
    # same value (unlike the post-fit center, which can drift slightly
    # asymmetrically). Used only for coloring the visualization.
    head_pos = joint_positions["Head"]
    dist_from_head = np.linalg.norm(centers - head_pos, axis=1)

    # Top up sparse/empty related-point sets with the nearest points in the
    # whole cloud so every sphere has something to converge towards.
    for i, spec in enumerate(specs):
        pts = related_points[spec.name]
        if len(pts) < MIN_POINTS_PER_SPHERE:
            fallback = _spatial_fallback(centers[i], all_points, MIN_POINTS_PER_SPHERE)
            pts = np.vstack([pts, fallback]) if len(pts) else fallback
            related_points[spec.name] = pts

    # Competing spheres run k-means, but only *within* their own group
    # (e.g. "LeftArm-LeftForeArm"'s 3 sub-spheres compete only against each
    # other, never against "LeftForeArm-LeftHand"'s; Hips/Spine/Spine1/
    # Spine2 compete only against each other) -- otherwise unrelated
    # points would end up bidding against spheres that aren't actually
    # theirs just because both happen to be flagged as competing.
    competing_groups = sorted({spec.group for spec in specs if spec.competes})

    iterations_run = 0
    pool_parts: list[np.ndarray] = []
    assignment_parts: list[np.ndarray] = []

    for group in competing_groups:
        idx = [i for i, spec in enumerate(specs) if spec.competes and spec.group == group]
        group_pool = np.unique(
            np.vstack([related_points[specs[i].name] for i in idx]), axis=0
        )
        group_centers, group_assignment, group_iterations = _kmeans_loop(
            group_pool, centers[idx], max_iterations, tol, recenter=recenter
        )
        iterations_run = max(iterations_run, group_iterations)
        for local_k, global_i in enumerate(idx):
            centers[global_i] = group_centers[local_k]
        pool_parts.append(group_pool)
        assignment_parts.append(np.array([idx[k] for k in group_assignment], dtype=int))

    # Non-competing spheres: no competition -- the center simply moves to
    # the smallest-enclosing-sphere center of its own weight-based
    # related-mesh points (this value is actually superseded by the final
    # per-sphere fit below whenever the sphere has members; it only
    # matters as the fallback center for a sphere with zero members).
    static_idx = [i for i, spec in enumerate(specs) if not spec.competes]
    for i in static_idx:
        pts = related_points[specs[i].name]
        if len(pts) > 0:
            centers[i], _ = _smallest_enclosing_sphere(pts)
        if len(pts) == 0:
            continue
        pool_parts.append(pts)
        assignment_parts.append(np.full(len(pts), i, dtype=int))

    pool = np.vstack(pool_parts) if pool_parts else np.empty((0, 3))
    assignment = np.concatenate(assignment_parts) if assignment_parts else np.empty(0, dtype=int)

    # The k-means centers above are only used to decide *membership*
    # (clustering needs a recentering rule to converge, per SPEC.md step
    # 4; we use the smallest-enclosing-sphere center, not the centroid --
    # see _smallest_enclosing_sphere). The reported sphere reuses that
    # same well-placed center, but its radius is the *mean* distance to
    # its member points rather than the max -- a "typical" radius, so it
    # will not necessarily enclose every point (unlike a true MEB radius).
    spheres = []
    for i, spec in enumerate(specs):
        members = pool[assignment == i]
        if len(members) > 0:
            center, _ = _smallest_enclosing_sphere(members)
            if spec.axial_clamp is not None:
                assert spec.joint_b is not None
                center = _clamp_to_bone_third(
                    center,
                    joint_positions[spec.joint_a],
                    joint_positions[spec.joint_b],
                    spec.axial_clamp,
                )
            radius = float(np.linalg.norm(members - center, axis=1).mean())
        else:
            center, radius = centers[i], 1.0  # arbitrary default, no members

        if spec.on_midline:
            center = center.copy()
            center[0] = 0.0

        spheres.append(
            Sphere(
                name=spec.name,
                center=center,
                radius=radius,
                point_count=len(members),
                dist_from_head=float(dist_from_head[i]),
            )
        )

    _symmetrize_left_right(spheres, ["Spine2", "Hips"])

    return FitResult(
        spheres=spheres, iterations_run=iterations_run, points=pool, assignment=assignment
    )
