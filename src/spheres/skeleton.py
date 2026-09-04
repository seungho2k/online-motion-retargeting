"""Skeleton/sphere layout as described in SPEC.md.

Bone names below are canonical, unprefixed Mixamo joint names (e.g.
"LeftUpLeg"). The actual armature in the FBX file may prefix these
(e.g. "mixamorig:LeftUpLeg"); resolving that prefix happens in fbx_io.py.
"""

from dataclasses import dataclass

SIDES = ("Left", "Right")

# End effector links: bone pairs -> one sphere each, at the midpoint,
# named after the starting joint. Toe_End and HandIndex4 are marker/tip
# bones with no skin weight of their own (see kmeans.py's spatial
# fallback), so their sphere is defined by the *previous* bone in the
# chain instead (ToeBase, HandIndex3), which does carry real weight.
# Hand and Foot reach one bone further out (toward the tracked finger /
# toe) rather than sitting at a lone joint.
#
# The hand-tip joint/sphere tracks the index finger, not middle: some
# rigs (Peasant.fbx, Mixamo-style) have no middle finger chain at all,
# while every character tested so far does have an index chain, so
# standardizing on index avoids a per-character fallback entirely (this
# used to be middle-by-default with an index-finger fallback just for
# Peasant; simplified to index-always once that was confirmed to work
# uniformly). hand_tip_bone()/end_effector_links() are the single source
# of truth other modules (motion.py's parent-tree + FABRIK chain
# builder, semantic.py's limb_chains) call into, so this only needs
# changing in one place.


def hand_tip_bone(side: str) -> str:
    """Canonical name of the tracked hand-tip joint, e.g. 'LeftHandIndex3'."""
    return f"{side}HandIndex3"


def end_effector_links() -> list[tuple[str, str]]:
    return [
        ("Foot", "ToeBase"),
        ("ToeBase", "Toe_End"),
        ("Hand", "HandIndex1"),
        ("HandIndex3", "HandIndex4"),
    ]

# Limb links: bone pairs -> 3 spheres at 1/6, 1/2 and 5/6 of the way
# between the two joints.
LIMB_LINKS = [
    ("UpLeg", "Leg"),
    ("Leg", "Foot"),
    ("Arm", "ForeArm"),
    ("ForeArm", "Hand"),
]
LIMB_LINK_FRACTIONS = (1 / 6, 1 / 2, 5 / 6)

# Spine chain: bone pairs -> one sphere each, centered at the midpoint,
# named after the starting joint (e.g. the "Hips"-"Spine" pair becomes a
# single sphere named "Hips"). Hips through Spine2-Neck are four adjacent,
# distinctly-weighted torso segments with no natural gap between them, so
# they compete for boundary points the same way limb links do; Neck-Head
# and Head-HeadTop_End don't (unchanged from before).
#
# Spine2 covers the chest/shoulder area and Hips covers the pelvis, which
# both are really bilaterally symmetric halves, not one blob -- fitting
# either with a single sphere let k-means (with meb recentering) drift
# off the body's midline in either direction. Splitting each into a
# left/right pair gives it a genuinely symmetric starting point instead:
# Spine2's pair is seeded right at the actual shoulder joints; Hips has
# no equally-clean anatomical landmark that close, so its pair instead
# starts at the original Hips-Spine midpoint, nudged a little sideways
# towards LeftUpLeg/RightUpLeg (HIPS_LATERAL_FRAC of the way there).
SPINE_LINKS = [
    ("Hips", "Spine"),
    ("Spine", "Spine1"),
    ("Spine1", "Spine2"),
    ("Spine2", "Neck"),
]
SPINE_STATIC_LINKS = [
    ("Neck", "Head"),
    ("Head", "HeadTop_End"),
]
SHOULDER_BONES = {"Left": "LeftShoulder", "Right": "RightShoulder"}
HIP_BONES = {"Left": "LeftUpLeg", "Right": "RightUpLeg"}
HIPS_LATERAL_FRAC = 0.3


@dataclass(frozen=True)
class SphereSpec:
    name: str
    group: str  # k-means competition scope, e.g. "LeftArm", "spine", "end_effector"
    competes: bool  # participates in nearest-center k-means (see fit_spheres())
    joint_a: str  # canonical bone name at (or defining) the initial center
    joint_b: str | None = None  # second joint for links, else None
    t: float = 0.5  # link only: fraction of the way from joint_a to joint_b
    init_pos_bone: str | None = None  # if set, initial center is this bone's position instead
    lateral_bone: str | None = None  # if set, nudge initial center towards this bone...
    lateral_frac: float = 0.0  # ...by this fraction of the distance to it
    axial_clamp: tuple[float, float] | None = None  # if set, clamp final center's projection
    # onto the joint_a->joint_b axis to this (t_min, t_max) range -- keeps a limb sub-sphere's
    # fitted position within its own third of the bone, so e.g. sub-sphere 1 can never drift
    # past sub-sphere 2 and lose its "proximal third" spatial meaning.
    on_midline: bool = False  # if set, force the final center's x (left/right) to exactly 0


def _side_name(side: str, base: str) -> str:
    return f"{side}{base}"


def build_sphere_specs() -> list[SphereSpec]:
    specs: list[SphereSpec] = []

    for side in SIDES:
        for a, b in end_effector_links():
            name_a, name_b = _side_name(side, a), _side_name(side, b)
            specs.append(
                SphereSpec(
                    name=name_a,
                    group="end_effector",
                    competes=False,
                    joint_a=name_a,
                    joint_b=name_b,
                )
            )

    for side in SIDES:
        for a, b in LIMB_LINKS:
            name_a, name_b = _side_name(side, a), _side_name(side, b)
            # Each link is its own competition group -- its 3 sub-spheres
            # split only their own bone's points between themselves, and
            # never compete with the neighboring link (e.g. Arm-ForeArm
            # stays separate from ForeArm-Hand, even though they touch).
            group = f"{name_a}-{name_b}"
            n = len(LIMB_LINK_FRACTIONS)
            for i, t in enumerate(LIMB_LINK_FRACTIONS):
                specs.append(
                    SphereSpec(
                        name=f"{name_a}-{name_b}-{i + 1}",
                        group=group,
                        competes=True,
                        joint_a=name_a,
                        joint_b=name_b,
                        t=t,
                        axial_clamp=(i / n, (i + 1) / n),
                    )
                )

    for a, b in SPINE_LINKS:
        if a == "Spine2":
            for side in SIDES:
                specs.append(
                    SphereSpec(
                        name=f"{side}Spine2",
                        group="spine",
                        competes=True,
                        joint_a=a,
                        joint_b=b,
                        init_pos_bone=SHOULDER_BONES[side],
                    )
                )
        elif a == "Hips":
            for side in SIDES:
                specs.append(
                    SphereSpec(
                        name=f"{side}Hips",
                        group="spine",
                        competes=True,
                        joint_a=a,
                        joint_b=b,
                        lateral_bone=HIP_BONES[side],
                        lateral_frac=HIPS_LATERAL_FRAC,
                    )
                )
        else:
            # Spine/Spine1: single, unsplit torso segments on the body's
            # midline -- unlike Hips/Spine2 there's no bilateral halves to
            # separate, so pin x=0 explicitly rather than just relying on
            # symmetric input data to land there on its own.
            specs.append(
                SphereSpec(
                    name=a, group="spine", competes=True, joint_a=a, joint_b=b, on_midline=True
                )
            )
    for a, b in SPINE_STATIC_LINKS:
        # Neck/Head: same reasoning as Spine/Spine1 above -- single midline
        # segments, so pin x=0 explicitly too.
        specs.append(
            SphereSpec(
                name=a, group="spine", competes=False, joint_a=a, joint_b=b, on_midline=True
            )
        )

    return specs


def mentioned_bones() -> set[str]:
    """The exact bone names SPEC.md refers to (as a joint, or as the bone
    defining a link). A vertex is "related mesh" for one of these only if
    it is itself skin-weighted to that exact bone -- child bones (fingers,
    shoulder, toe base, ...) are not folded into their parent, so e.g. the
    'LeftHand' sphere only sees vertices actually carried by the
    'LeftHand' vertex group, not 'LeftHandIndex1' etc."""
    return {spec.joint_a for spec in build_sphere_specs()}
