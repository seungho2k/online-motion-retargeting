# Spheres

## Methods

1. Set initial center for every sphere.
2. Sample points from related mesh of the link.
3. Assign each point to the nearest center.
4. Move each center to the smallest-enclosing-sphere center of assigned points (not the centroid).

Steps 3-4 repeat until convergence, as in the K-means algorithm.

Final radius of each sphere is the mean of the distances from its center to each assigned point (not the max -- this is a "typical" radius, not a guaranteed enclosure).

Only adjacent spheres that would otherwise fight over the same points compete in steps 3-4 (each limb link's own sub-spheres; the four torso segments Hips through Spine2-Neck). Spheres with no such neighbor (end effector links; Neck-Head; Head-HeadTop_End) skip competition and just take their bone's related-mesh points directly.

## Spheres position

Make 1 sphere for each mentioned below, unless noted otherwise.
Every sphere is a link sphere -- there are no joint spheres.
For links, set the initial center in the middle of the two joints.
(If the link is a limb, make 3 spheres, and set the initial center of the middle sphere in the middle of the two joints, and set the initial center of the other two spheres at 1/6 and 5/6 of the distance between the two joints.)

A link sphere is named after its starting joint (e.g. the Hips-Spine link's sphere is named "Hips"), except limb links, which append a `-1`/`-2`/`-3` suffix for their 3 spheres.

Exceptions to the midpoint rule:
- LeftSpine2/RightSpine2 (from the Spine2-Neck link): initial center is the left/right shoulder joint's position instead of the midpoint, since Spine2 covers the bilaterally symmetric chest/shoulder area.
- Toe_End and HandIndex4 are marker bones with no skin weight of their own, so their sphere uses the *previous* bone in the chain as its related mesh instead (ToeBase, HandIndex3): the Toe link is ToeBase-Toe_End, and the Index4 link is HandIndex3-HandIndex4.
- Hand and Foot links extend one bone further out than the limb chain (toward the index finger / toe) rather than sitting at a lone joint: Foot-ToeBase and Hand-HandIndex1.

### On Links (Between two joints)

- End Effector Links (use 1 sphere): (Left/Right)Foot-ToeBase, ToeBase-Toe_End, Hand-HandIndex1, HandIndex3-HandIndex4 (index finger, not middle -- see skeleton.py's `hand_tip_bone()`; some rigs have no middle finger chain at all, and the paper's own Table 5 doesn't specify which finger)
- Limb Links (use 3 spheres): (Left/Right)UpLeg-Leg, Leg-Foot, Arm-ForeArm, ForeArm-Hand
- Spine Links (use 1 sphere): Hips-Spine, Spine-Spine1, Spine1-Spine2, Spine2-Neck (split into a Left/Right pair, see exceptions above), Neck-Head, Head-HeadTop_End
