"""TODO 6 (CLAUDE.md): Semantic-Aware Objective, Heuristic Optimization,
Regularization (paper.pdf Section 3.2/3.4/3.4.3, paper-sup.pdf Sections
7-8), layered on top of TODO 5's FABRIK-solved "Good Initialization"
(paper.pdf Section 3.3 preprocessing, done). Reconstructing Rotations
(Section 3.5) is not here -- it reuses motion.py's existing
apply_fabrik_to_armature (a minimal-twist swing reconstruction, which
already implements the same idea as Eq. 16), since resolving joint
*positions* is this module's job and posing the armature from them is
motion.py's.

Pure numpy -- no bpy -- so the geometry here is independently testable
(see check_update_chain.py) before it's wired into a Blender scene by
motion.py's build_semantic_optimized_scene.

paper-sup.pdf's OCR'd pseudocode/equations have a few spots that are
either garbled or, on close reading, internally inconsistent; each is
called out at its point of use below rather than silently guessed at,
matching CLAUDE.md's existing practice for TODO 4/5's own ambiguities.
"""

from __future__ import annotations

import numpy as np

from . import skeleton
from .kmeans import Sphere
from .motion import joint_path

# paper-sup.pdf Eq. 21 constants (Section 7.1 Weighting).
W_MAX = 10.0
W_MIN = 0.0
D_MAX = 0.30  # meters
D_MIN = 0.10  # meters


def _safe_normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        return fallback if fallback is not None else np.array([0.0, 0.0, 1.0])
    return v / n


def limb_chains(parents: dict[str, "str | None"]) -> list[list[str]]:
    """The four limb kinematic chains (paper's "K-link"s) that the
    heuristic joint update (Section 8) and regularization (Section 8.2)
    operate on: each leg from Hips, each arm from Spine2 -- matching
    exactly the chains motion.apply_fabrik already uses, since Section
    3.4.2 explicitly restricts this algorithm to limb joints ("leaving
    the torso adjustments to preprocessing"). chain[0] is always the
    fixed anchor/root (V_1 = 0); chain[1:] are the joints this module
    actually moves."""
    chains = []
    for side in skeleton.SIDES:
        chains.append(joint_path("Hips", skeleton._side_name(side, "ToeBase"), parents))
        chains.append(joint_path("Spine2", skeleton.hand_tip_bone(side), parents))
    return chains


# --- Section 3.2: Semantic-preserving objective -----------------------


def semantic_vectors_source(centers: np.ndarray, radii: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """paper.pdf Eq. 3: (N, N, 3) source semantic vectors d^A_{i,k}, one
    per (i, k) sphere pair (diagonal i==k comes out as the zero vector
    for free, since c_i - c_i = 0 regardless of the max(.) scale term --
    no special-casing needed). The max(., eps) keeps the vector from
    flipping direction when the source self-penetrates (paper's own
    stated reason for the max, not just a divide-by-zero guard)."""
    diff = centers[None, :, :] - centers[:, None, :]  # diff[i, k] = c_k - c_i
    dist = np.linalg.norm(diff, axis=-1)
    dist_safe = np.where(dist < 1e-9, 1.0, dist)
    radius_sum = radii[:, None] + radii[None, :]
    scale = np.maximum((dist - radius_sum) / dist_safe, eps)
    return diff * scale[..., None]


def semantic_vectors_target(
    centers: np.ndarray, radii: np.ndarray, d_source: np.ndarray, d_source_norm: np.ndarray
) -> np.ndarray:
    """paper.pdf Eq. 4: (N, N, 3) target semantic vectors d^B_{i,k},
    built by projecting each target sphere's center inward by its own
    radius along the *source's* pairwise direction (not the target's
    own -- this reuse of d^A's direction is what makes the whole
    objective rotation-free: no per-pair direction needs recomputing on
    the target side)."""
    denom = np.where(d_source_norm < 1e-9, 1.0, d_source_norm)
    unit = d_source / denom[..., None]  # unit[i, k]: direction i -> k, from the source pose
    p_k = centers[None, :, :] - radii[None, :, None] * unit
    p_i = centers[:, None, :] + radii[:, None, None] * unit
    return p_k - p_i


def penetration_mask(spheres: list[Sphere]) -> np.ndarray:
    """paper-sup.pdf Eq. 22: (N, N) m^pen_{i,k}, computed once from the
    target's own bind-pose (T-pose) sphere geometry -- 0 for pairs that
    already overlap in the T-pose (excluded as physically-implausible-
    to-fix self-penetrations), 1 otherwise. Diagonal forced to 0 too, so
    a sphere never weights itself in Eq. 5's sum."""
    centers = np.array([s.center for s in spheres])
    radii = np.array([s.radius for s in spheres])
    dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    overlap = dist < (radii[:, None] + radii[None, :])
    mask = np.where(overlap, 0.0, 1.0)
    np.fill_diagonal(mask, 0.0)
    return mask


def distance_weight(dist: np.ndarray) -> np.ndarray:
    """paper-sup.pdf Eq. 21's w^dist_{i,k}, satisfying its own three
    stated design principles (local/zero beyond d_max, bounded to
    [w_min, w_max], roughly linear over most of the range) via a plain
    clamped linear interpolation between w_max at d_min and w_min at
    d_max.

    This is a deliberate simplification of Eq. 21's literal two-term
    max(...) formula: with the paper's own stated w_min=0, that formula's
    second ("non-linear near contact") term algebraically collapses to
    <= 0 everywhere (its numerator y = w_max*w_min*d_max - d_min reduces
    to just -d_min when w_min=0), making it a no-op against the first
    term's max -- almost certainly an OCR-garbled fraction (a dropped
    factor), not the authors' intent, since it directly contradicts the
    surrounding prose ("increases non-linearly as spheres are close to
    contact"). Rather than guess at the missing factor, this uses the
    single linear term the formula's own first branch already provides,
    which alone satisfies all three stated principles faithfully."""
    w = W_MAX + (W_MIN - W_MAX) * (dist - D_MIN) / (D_MAX - D_MIN)
    return np.clip(w, W_MIN, W_MAX)


def pair_weights(d_source_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """paper.pdf Eq. 5's per-pair weight, already normalized by its own
    row sum (sum_k w^dist_{i,k} * m^pen_{i,k}) so semantic_loss() below
    can just do a weighted sum."""
    num = distance_weight(d_source_norm) * mask
    denom = num.sum(axis=1, keepdims=True)
    denom = np.where(denom < 1e-9, 1.0, denom)
    return num / denom


def semantic_loss(d_target: np.ndarray, d_source: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """paper.pdf Eq. 5: (N, 3) per-sphere semantic loss L_i."""
    return np.sum((d_target - d_source) * weights[..., None], axis=1)


# --- Section 3.4.1/3.4.2: mapping between sphere and joint offsets -----


def sphere_axial_fractions(
    specs: list[skeleton.SphereSpec], spheres: list[Sphere], bind_positions: dict[str, np.ndarray]
) -> np.ndarray:
    """paper-sup.pdf Eq. 8: (N,) l_i, the fixed (pose-invariant, computed
    once from bind-pose geometry) fraction of the way each sphere sits
    from its parent joint (l_i=0) to its child joint (l_i=1), along the
    bone axis."""
    fracs = np.zeros(len(specs))
    for i, (spec, sphere) in enumerate(zip(specs, spheres)):
        assert spec.joint_b is not None, "every sphere is a link sphere (skeleton.py)"
        p_a = bind_positions[spec.joint_a]
        p_b = bind_positions[spec.joint_b]
        axis = p_b - p_a
        denom = float(np.dot(axis, axis))
        fracs[i] = float(np.dot(sphere.center - p_a, axis) / denom) if denom > 1e-12 else 0.0
    return fracs


def sphere_offsets_to_joint_offsets(
    specs: list[skeleton.SphereSpec], sphere_offsets: np.ndarray, l: np.ndarray
) -> dict[str, np.ndarray]:
    """paper-sup.pdf Eq. 9-10: aggregate every sphere's own expected
    offset v_i (Eq. 11) into a consensus offset V_j for each joint j it
    touches (as either parent or child), heuristically weighting by how
    close that sphere sits to j (Eq. 9's (1-l)/(l^2+(1-l)^2) for the
    parent role, l/(l^2+(1-l)^2) for the child role), then averaging.

    Note on paper-sup.pdf's own G_p(j)/G_c(j) naming (Section 3.2.1,
    paper.pdf): it defines G_p(j) = {i | J_c(g_i)=j} ("parent spheres" =
    spheres whose CHILD joint is j) and G_c(j) = {i | J_p(g_i)=j} ("child
    spheres" = spheres whose PARENT joint is j) -- i.e. named after which
    side of the BONE they sit on relative to j, not which role they play
    in Eq. 9. Eq. 10 pairs G_c(j) [spec.joint_a==j] with Eq. 9's
    (1-l)-coefficient and G_p(j) [spec.joint_b==j] with the
    l-coefficient, which -- despite the initially-confusing names -- is
    exactly consistent with Eq. 9's own stated boundary conditions
    (V_p=v_i at l_i=0, i.e. when the sphere sits AT its parent). Spelled
    out here in role terms (parent-of-sphere / child-of-sphere) instead
    of the paper's G_p/G_c to avoid re-introducing that confusion."""
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for i, spec in enumerate(specs):
        assert spec.joint_b is not None, "every sphere is a link sphere (skeleton.py)"
        li = float(l[i])
        denom = li**2 + (1.0 - li) ** 2
        denom = denom if denom > 1e-9 else 1.0
        v = sphere_offsets[i]
        parent_term = (1.0 - li) / denom * v  # this sphere's vote for its own parent joint
        child_term = li / denom * v  # this sphere's vote for its own child joint
        for joint, term in ((spec.joint_a, parent_term), (spec.joint_b, child_term)):
            sums[joint] = sums.get(joint, np.zeros(3)) + term
            counts[joint] = counts.get(joint, 0) + 1
    return {j: sums[j] / counts[j] for j in sums}


def joint_offsets_to_sphere_offsets(
    specs: list[skeleton.SphereSpec], joint_offsets: dict[str, np.ndarray], l: np.ndarray
) -> np.ndarray:
    """paper-sup.pdf Eq. 7: (N, 3) forward mapping, each sphere's offset
    linearly interpolated from its parent's and child's joint offsets.
    Joints not present in `joint_offsets` (torso joints, which never
    move in this module -- Section 3.4.2 -- and untracked marker bones
    like Toe_End/HeadTop_End) contribute zero."""
    out = np.zeros((len(specs), 3))
    for i, spec in enumerate(specs):
        li = float(l[i])
        v_p = joint_offsets.get(spec.joint_a, np.zeros(3))
        v_c = joint_offsets.get(spec.joint_b, np.zeros(3)) if spec.joint_b is not None else np.zeros(3)
        out[i] = v_p * (1.0 - li) + v_c * li
    return out


# --- Section 8: Heuristic Optimization (Algorithm 1/2, generalized) ----


def _heron_project(root: np.ndarray, anchor: np.ndarray, len_root: float, len_anchor: float, target: np.ndarray) -> np.ndarray:
    """Place a point x with |x-root|=len_root and |x-anchor|=len_anchor,
    choosing the position on that circle (the intersection of the two
    spheres) closest to `target`'s direction. This is Algorithm 1/2's
    repeated "calculate the radius using Heron's Formula, project onto
    the axis, project onto the circle" pattern, generalized into one
    function shared by every joint that needs it (Alg. 1's middle joint,
    Alg. 2's second and third joints, and this module's further
    intermediate joints for chains longer than 4).

    paper-sup.pdf's pseudocode literally sets r (labelled "the radius")
    to Heron's formula's *area* term alone (sqrt(S(S-a)(S-b)(S-c))),
    then uses it in sqrt(len_root^2 - r^2) as if it were a length -- area
    and length aren't the same unit, so that can't be r itself. The
    standard identity is height = 2*Area/a (a = |anchor-root|, the
    triangle's base); this uses that corrected form, since it's the only
    reading consistent with both the header comment ("calculate the
    radius") and the dimensional requirement of the very next line."""
    a = max(float(np.linalg.norm(anchor - root)), 1e-9)
    s = (a + len_root + len_anchor) / 2.0
    area_sq = max(s * (s - a) * (s - len_root) * (s - len_anchor), 0.0)
    r = 2.0 * np.sqrt(area_sq) / a
    d_axis = _safe_normalize(anchor - root)
    foot_dist_sq = max(len_root**2 - r**2, 0.0)
    o = root + np.sqrt(foot_dist_sq) * d_axis
    to_target = (target - o)
    to_target = to_target - d_axis * np.dot(d_axis, to_target)
    d_proj = _safe_normalize(to_target, fallback=_safe_normalize(anchor - root))
    return o + r * d_proj


def update_chain(
    positions: dict[str, np.ndarray],
    chain: list[str],
    edge_lengths: dict[str, float],
    desired_offsets: dict[str, np.ndarray],
    reverse: bool = False,
    hard_joints: "set[str] | None" = None,
) -> dict[str, np.ndarray]:
    """paper-sup.pdf Section 8.1, Algorithm 1 ("Update 3-links") and
    Algorithm 2 ("Update 4-links") unified into one routine generalized
    to any chain length K >= 3, following the paper's own suggestion
    ("This algorithm can be generalized to update linkages with more
    joints... treating the segment from the first joint to the j+1-th
    joint as a 3-link... with all preceding bones straightened").

    chain[0] is the fixed root (never moved, V_1=0 by construction --
    any desired_offsets entry for it is ignored). Every other joint is
    updated so its displacement approximates its own desired offset
    while every bone length in `edge_lengths` is preserved *exactly*:
    (1) the end-effector (chain[-1]) is pulled straight onto the sphere
    of its own bone length around chain[-2]'s current position, in the
    direction of its own target; (2) each further-in intermediate joint
    (chain[-2] down to chain[2], only present for K>=4) defaults to
    *not moving* -- algebraically what Algorithm 2's own pseudocode for
    the third joint reduces to once you substitute its end-effector
    step back in (p3 = -||s4||*d_{3->4}+p4, and p4 was itself just set
    to p3_old + ||s4||*d_{3->4}, so p3_new == p3_old) -- unless that
    would leave it unreachable from the root through its own remaining
    (still fully rigid) bones, in which case it's projected via
    _heron_project onto the boundary of what IS reachable (treating the
    root-to-here sub-chain as a single straightened bone of their summed
    rest length -- the paper's own prescribed fallback for this exact
    situation), still steered as close as possible to its own target;
    (3) chain[1] is always resolved via the same _heron_project, as the
    remaining single degree of freedom (rotation around the chain[0]-
    chain[2] axis) once chain[0] and chain[2] are both fixed.

    Note this means a joint's own desired_offsets entry only actually
    gets used if step (2)'s validity check trips, or it's chain[-1] or
    chain[1] -- consistent with Section 3.4's own framing of this as a
    cheap *heuristic* step (not an exact per-joint IK solve), relying on
    repeated outer-loop iteration (see semantic.optimize_frame) for
    joints further from both the root and the end-effector to actually
    converge toward their own targets over time. In practice, for our
    5-joint limb chains, step (2)'s validity check essentially never
    trips for realistic bone-length-preserving poses (confirmed
    empirically), so chain[-2] and chain[2] end up permanently frozen --
    see `reverse` below.

    reverse=True runs a different, simpler single-DOF-per-joint sweep in
    the *opposite* direction (root outward instead of tip inward): each
    joint from chain[1] to chain[-1], in order, is placed at exactly its
    own bond length from the just-placed previous joint, aimed at its
    own target -- p[m] = p[m-1] + s[m-1]*normalize(target[m]-p[m-1]).
    This exactly preserves every bond length by the same construction as
    the default sweep, but lets *every* joint (not just the two ends)
    actually respond to its own desired_offsets entry every time it
    runs, at the cost of no longer specially prioritizing the
    end-effector's own accuracy (it's now resolved last, so it inherits
    whatever drift accumulated along the chain, rather than being pulled
    onto its target directly). This isn't from the paper -- it's this
    project's own reading of paper-sup.pdf's "This process introduces
    bias toward earlier j... which can be mitigated by updating links
    backward and forward iteratively" (the sentence right after the
    K>=4 generalization note): since that bias comes from *which* joints
    the default (tip-to-root) sweep tends to leave frozen, alternating
    calls with reverse=True across optimize_frame's outer iterations
    (see its `reverse` handling) gives every joint a turn to move,
    instead of just the two ends every single iteration.

    hard_joints (typically solve_penetrations()'s own hard set, same as
    optimize_frame's own masking): a plain reverse cascade can't actually
    keep one of these still, even though optimize_frame already zeroes
    its own desired_offsets entry -- p[m] = p[m-1] + s*normalize(target[m]
    -p[m-1]) recomputes p[m] relative to wherever p[m-1] (its own parent)
    just moved *this pass*, not relative to p[m]'s own prior absolute
    position, so a moving parent still drags a "pinned" child along even
    at zero offset (this was a real, reported bug: PushUp-Ortiz's
    ground-contact hand visibly sliding despite being marked hard --
    root-caused to exactly this, previously flagged as a known gap in
    this same docstring but not fixed). Fixed by splitting the chain at
    every hard joint (plus chain[0], always fixed by construction) into
    sub-chains, each solved with motion.fabrik_chain instead of the
    naive cascade: a hard joint's own sub-chain target is its *current*
    position (an exact pin, not just a zero offset), and FABRIK -- unlike
    the one-directional cascade -- actually satisfies both a chain's
    fixed root AND its target end while preserving every bond length in
    between, which a plain cascade can't do when the far end is itself
    externally fixed rather than freely reachable. Falls back to the
    original plain cascade when there are no hard joints in this chain at
    all (the common case), so non-PushUp-like motions are unaffected."""
    p = [positions[j].copy() for j in chain]
    s = [edge_lengths[chain[m]] for m in range(1, len(chain))]  # s[m-1]: bond length chain[m-1]-chain[m]
    k = len(chain)
    target = [p[m] + desired_offsets.get(chain[m], np.zeros(3)) for m in range(k)]

    if reverse:
        frozen = hard_joints or set()
        hard_indices = [m for m in range(1, k) if chain[m] in frozen]
        if not hard_indices:
            for m in range(1, k):
                d = _safe_normalize(target[m] - p[m - 1])
                p[m] = p[m - 1] + s[m - 1] * d
            return dict(zip(chain, p))

        from .motion import fabrik_chain

        anchors = [0] + hard_indices
        for seg_i, start in enumerate(anchors):
            end = anchors[seg_i + 1] if seg_i + 1 < len(anchors) else k - 1
            if end == start:
                continue
            sub_chain = chain[start : end + 1]
            sub_positions = {chain[m]: p[m] for m in range(start, end + 1)}
            sub_lengths = [s[m - 1] for m in range(start + 1, end + 1)]
            sub_target = p[end] if chain[end] in frozen else target[end]
            resolved = fabrik_chain(sub_positions, sub_chain, sub_lengths, sub_target)
            for m in range(start, end + 1):
                p[m] = resolved[chain[m]]
        return dict(zip(chain, p))

    # (1) End-effector.
    d = _safe_normalize(target[k - 1] - p[k - 2])
    p[k - 1] = p[k - 2] + s[k - 2] * d

    # (2) Further intermediate joints (only when K >= 4).
    for m in range(k - 2, 1, -1):
        straightened = sum(s[:m])  # rest length of the root..chain[m] sub-chain, fully extended
        if np.linalg.norm(p[m] - p[0]) > straightened:
            p[m] = _heron_project(p[0], p[m + 1], straightened, s[m], target[m])
        # else: default is to leave p[m] where it started (see docstring).

    # (3) chain[1], the last remaining degree of freedom.
    p[1] = _heron_project(p[0], p[2], s[0], s[1], target[1])

    return dict(zip(chain, p))


# --- Section 3.4: the per-frame iterative optimization loop ------------


def optimize_frame(
    specs: list[skeleton.SphereSpec],
    l: np.ndarray,
    source_centers: np.ndarray,
    source_radii: np.ndarray,
    target_radii: np.ndarray,
    mask: np.ndarray,
    initial_positions: dict[str, np.ndarray],
    initial_sphere_centers: np.ndarray,
    edge_lengths: dict[str, float],
    chains: list[list[str]],
    num_iterations: int = 10,
    alternate_sweep: bool = False,
    hard_joints: "set[str] | None" = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """paper.pdf Section 3.4's four-step iterative loop: (i) estimate
    each sphere's expected offset from the current semantic loss
    (Eq. 11: v_i = L_i); (ii) map sphere offsets to joint offsets
    (Eq. 9-10); (iii) update limb joint positions with the K-link
    heuristic (update_chain), preserving bone lengths -- torso joints
    are held fixed throughout, per Section 3.4.2 ("we restrict this
    algorithm to limb joints, leaving the torso adjustments to
    preprocessing"); (iv) map the *actual* resulting joint deltas (not
    the raw requested offsets -- update_chain doesn't always fully
    achieve those) back to sphere offsets (Eq. 7) to get each sphere's
    updated center for the next iteration's semantic loss.

    hard_joints (typically solve_penetrations()'s own second return
    value, i.e. the joints apply_fabrik already pinned to an *exact*
    ground/contact height): masked to zero exactly like torso joints,
    for the same structural reason -- this loop has no notion of the
    ground plane at all (Section 3.6 "Interaction Control", which would
    give it one, isn't implemented here -- see CLAUDE.md TODO 6's own
    note), so left unmasked it will happily rotate a grounded toe/palm
    away from the source-matched height FABRIK just gave it in pursuit
    of pure sphere-to-sphere consistency, silently undoing TODO 4/5's
    ground-contact fix every single frame. Zeroing a hard joint's own
    desired offset is sufficient to pin it *exactly*, not just
    approximately: update_chain's end-effector step re-derives its
    target from the joint's own *current* position when the offset is
    zero, which (since that position already sits exactly on its own
    bond-length sphere from the previous iteration) reduces to
    reprojecting the point onto itself -- a numerical no-op, not merely
    a small nudge toward it. (This alone is only exact for the default
    sweep; alternate_sweep's own reverse pass used to still be able to
    drag a hard joint via whichever un-pinned neighbor moved immediately
    before it in the same pass -- fixed by update_chain's own
    hard_joints parameter, passed through here, see its docstring.)

    source_centers/source_radii are this frame's posed source spheres
    (fixed for the whole loop -- Q^A isn't being optimized); target_radii
    are the target's own fixed fitted radii; `mask` is the (static,
    T-pose-derived) penetration mask from penetration_mask(). Returns
    the final joint positions (all 22 -- torso ones unchanged from
    `initial_positions`) and final sphere centers (matching `specs`
    order), for the caller to reconstruct rotations from (see
    motion.apply_fabrik_to_armature) and/or feed to regularize_chain.

    alternate_sweep (experimental, off by default -- see update_chain's
    own `reverse` docs): when True, odd-numbered iterations call
    update_chain with reverse=True instead of the default tip-to-root
    sweep, so chain[-2]/chain[2] (the knee/ankle, elbow/wrist -- which
    the default sweep leaves permanently frozen for realistic poses,
    confirmed empirically) get a turn to actually move every other
    iteration."""
    d_source = semantic_vectors_source(source_centers, source_radii)
    d_source_norm = np.linalg.norm(d_source, axis=-1)
    weights = pair_weights(d_source_norm, mask)

    positions = dict(initial_positions)
    sphere_centers = initial_sphere_centers.copy()

    limb_joints: set[str] = set()
    for chain in chains:
        limb_joints.update(chain[1:])

    for it in range(num_iterations):
        d_target = semantic_vectors_target(sphere_centers, target_radii, d_source, d_source_norm)
        loss = semantic_loss(d_target, d_source, weights)  # Eq. 11: v_i = L_i

        joint_offsets = sphere_offsets_to_joint_offsets(specs, loss, l)
        frozen = hard_joints or set()
        joint_offsets = {
            j: (v if (j in limb_joints and j not in frozen) else np.zeros(3))
            for j, v in joint_offsets.items()
        }

        reverse = alternate_sweep and (it % 2 == 1)
        before = {j: positions[j].copy() for j in limb_joints}
        for chain in chains:
            chain_positions = {j: positions[j] for j in chain}
            positions.update(
                update_chain(chain_positions, chain, edge_lengths, joint_offsets, reverse=reverse, hard_joints=frozen)
            )

        actual_offsets = {j: positions[j] - before[j] for j in limb_joints}
        sphere_centers = sphere_centers + joint_offsets_to_sphere_offsets(specs, actual_offsets, l)

    return positions, sphere_centers


# --- Section 3.4.3 / 8.2: Regularization --------------------------------


def _regularize_twist(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p1_ref: np.ndarray, p2_ref: np.ndarray, p3_ref: np.ndarray
) -> np.ndarray:
    """paper-sup.pdf Algorithm 3: nudge the middle joint p2 of a 3-link
    p1-p2-p3 partway back towards the "twist" (rotation of p2 around the
    p1-p3 axis) that a reference triple has, using the two rotation-free
    interpolation approximations the paper prescribes (Approx. 1: angle
    between axis-projected directions standing in for the true twist
    angle theta; Approx. 2: interpolating the *directions* by sin(theta/2)
    standing in for interpolating theta itself). Since the result stays
    on the same circle around the same axis at the same radius as the
    input p2, |p2-p1| and |p2-p3| come out exactly unchanged -- this is
    a pure rotation about the p1-p3 line, not a general 3D move."""
    axis = _safe_normalize(p3 - p1)
    o = p1 + axis * np.dot(axis, p2 - p1)
    d = _safe_normalize(p2 - o, fallback=axis)

    axis_ref = _safe_normalize(p3_ref - p1_ref)
    o_ref = p1_ref + axis_ref * np.dot(axis_ref, p2_ref - p1_ref)
    d_ref = _safe_normalize(p2_ref - o_ref, fallback=axis_ref)

    cos_theta = float(np.clip(np.dot(d, d_ref), -1.0, 1.0))
    sin_half = float(np.sqrt(max((1.0 - cos_theta) / 2.0, 0.0)))

    d_hat = d * sin_half + d_ref * (1.0 - sin_half)
    d_hat = d_hat - axis * np.dot(axis, d_hat)
    d_hat = _safe_normalize(d_hat, fallback=d)

    return o + d_hat * float(np.linalg.norm(p2 - o))


def regularize_chain(
    positions: dict[str, np.ndarray],
    reference_positions: dict[str, np.ndarray],
    chain: list[str],
    hard_joints: "set[str] | None" = None,
) -> dict[str, np.ndarray]:
    """paper-sup.pdf Section 8.2: regularize the twist of every interior
    joint of `chain` (its root and end-effector are left untouched)
    against `reference_positions` -- the paper notes either the source
    motion or "the copied motion" can serve as the reference, since both
    "share the same joint rotations, including twists"; the caller
    (motion.build_semantic_optimized_scene) uses the target's own
    pre-optimization (FABRIK) pose, since it's already in the target's
    own bone-length scale with no extra retargeting needed.

    Each interior joint is regularized independently from the *original*
    (pre-regularization) `positions`/`reference_positions`, not from
    each other's freshly-regularized neighbors -- Algorithm 3 is only
    specified for a single, isolated 3-link, and the paper describes
    regularizing "all the 3-links" of a motion as one idea, not a
    sequential per-chain propagation. This can leave a tiny (sub-Heron-
    correction-scale) bond-length residual exactly at the joint between
    two independently-regularized 3-links, in exchange for order-
    independence; not otherwise corrected here.

    hard_joints, when given, skips any interior joint that's one of
    solve_penetrations()'s exact ground/contact joints -- e.g. for a
    5-joint leg chain (Hips..ToeBase) the ankle (chain[-2]) is an
    *interior* joint here even though optimize_frame's own update_chain
    treats it as chain-external (it's one step further out than
    update_chain's own interior range). A twist rotation preserves both
    of a joint's own bond lengths exactly, but not its absolute height
    -- it rotates the joint around the (possibly non-vertical) axis
    between its two neighbors -- so regularizing a grounded ankle here
    would silently re-introduce the exact ground-penetration
    optimize_frame's own hard_joints masking (see its docstring) was
    just used to eliminate."""
    frozen = hard_joints or set()
    result = dict(positions)
    for m in range(1, len(chain) - 1):
        if chain[m] in frozen:
            continue
        result[chain[m]] = _regularize_twist(
            positions[chain[m - 1]], positions[chain[m]], positions[chain[m + 1]],
            reference_positions[chain[m - 1]], reference_positions[chain[m]], reference_positions[chain[m + 1]],
        )
    return result
