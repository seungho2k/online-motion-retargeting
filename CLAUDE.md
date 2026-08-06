# TODOs

Implementing the paper in `references/` (paper.pdf + paper-sup.pdf). Step 1
(fit spheres to a T-pose/bind-pose FBX skeleton via skin-weight-guided
k-means) is done — see SPEC.md.

Remaining steps, in order:

1. [done] Check spheres stick correctly to the body when the skeleton is
   animated (use `fbx/motion/*.fbx` motion data, retarget onto YBot's
   spheres). Implemented as a naive rigid bone-bind in `src/spheres/motion.py`
   + `check_motion.py`: each sphere is expressed in the local rest-pose
   space of its defining bone (SphereSpec.joint_a), then re-evaluated
   through that bone's animated pose matrix per frame. Verified against
   `fbx/motion/Praying-Ybot.fbx` — spheres track the body correctly with
   no drift/detachment. This is a throwaway sanity check, not the paper's
   real algorithm (that's TODO 2 below).
2. [done] Implement naive motion copy (paper-sup.pdf, Section 4). Added
   to `src/spheres/motion.py` (`bone_name_map`, `apply_motion_copy_pose`,
   `build_motion_copy_scene`, `import_additive`) + `motion_copy.py`.
   Copies each bone's *local rotation only* from the source motion FBX
   to the target skin FBX's own skeleton (q^B = q^A), and lets Blender's
   own FK evaluate target joint positions from the target's own rest
   bone lengths (p^B = FK(q^A, S^B)) -- root translation is intentionally
   left alone (world position is Section 6.1 / TODO 3). Both the target's
   skinned mesh and its fitted spheres are kept in the scene and baked
   per-frame, so misalignment is visible directly in Blender. Ran on
   `fbx/skin/Lewis.fbx` and `fbx/skin/Ortiz.fbx` retargeted from
   `fbx/motion/Praying-Ybot.fbx` -> `out/motion_copy_Lewis.blend`,
   `out/motion_copy_Ortiz.blend`. Verified numerically (finite, sane
   bbox, hands move substantially while each character keeps its own
   distinct height) — visual check left to the user in Blender.
3. [done] Implement determining world position, especially for height
   (paper-sup.pdf, Section 6.1). Added to `src/spheres/motion.py`
   (`joint_heights`, `contact_joint`, `ground_offset`,
   `build_world_placed_scene`) + `world_place.py`, layered on top of
   TODO 2's motion copy. Per frame: horizontal (X, Y) is copied directly
   from the source root (Hips); vertical (Z) is solved by picking a
   contact joint (source's own near-ground joint if grounded, else its
   lowest joint) and shifting the whole target body so that joint lands
   at the source's height for it. Ground height for a joint is the
   bottom of its fitted spheres (target) or just the joint position
   (source, which has no mesh/spheres). Includes a Z=0 ground plane for
   visual reference. Ran on Lewis/Ortiz retargeted from
   `fbx/motion/Praying-Ybot.fbx` -> `out/world_place_Lewis.blend`,
   `out/world_place_Ortiz.blend`.
   Two bugs caught + fixed during verification:
   (a) Ground height was initially computed from each sphere's static
   bind-pose `Sphere.center`, not its current per-frame posed position --
   looked fine standing (frame 1) but made the character appear to float
   ~0.5m up once the pose changed (kneeling). Fixed by computing posed
   sphere centers first each frame and using those for the height check.
   (b) Even after (a), grounded frames still floated ~4-10cm too high --
   `fbx/motion/*.fbx` has no mesh, so the source's ground height fell
   back to bare joint position (no sphere padding), while the target's
   used sphere-bottom (with padding); comparing the two gave a
   systematic upward bias roughly equal to the target's own foot-sphere
   radius. Fixed by also fitting the source's *own* spheres from a
   skinned version of the same rig (`fbx/skin/YBot.fbx` for
   `fbx/motion/Praying-Ybot.fbx` -- confirmed same rig/bind pose in
   TODO 1) and using those for source ground height too --
   `build_world_placed_scene()` now takes optional
   `source_result`/`source_offsets`/`source_specs` (fit from the source's
   own file -- see the later TODO 5 follow-up for how that file
   requirement evolved). Verified numerically after the fix:
   lowest sphere's bottom stays within [-5cm, -1cm] of the ground plane
   across the whole animation for both characters (slight, expected
   penetration -- Section 6.2 / TODO 4 fixes that), vs. the previous
   [+3cm, +50cm] floating range. Also: the "contact joint" now correctly
   switches from toe to knee during the kneeling pose, matching what a
   praying animation should actually contact the ground with. Visual
   check left to the user in Blender.
   Follow-up: `world_place.py` now also visualizes the source (YBot)'s
   own spheres, following its own un-retargeted motion verbatim, offset
   +1.5m on X so it sits next to the retargeted target for a
   side-by-side comparison (`build_source_reference_spheres` in
   `src/spheres/motion.py`, distinct blue material). Verified the two
   characters' sphere X-ranges don't overlap across the animation.
4. [done] Implement solving penetrations (paper-sup.pdf, Section 6.2).
   Added to `src/spheres/motion.py` (`joint_parent_map`, `joint_path`,
   `rest_edge_lengths`, `geodesic_distance`, `solve_penetrations`,
   `build_penetration_solved_scene`) + `solve_penetrations.py`, layered
   on top of TODO 3. Per frame, after the single rigid Section-6.1 shift:
   any joint the source also has grounded gets snapped to exactly match
   the source's own height for it (Eq. 18 branch 1); any joint still
   penetrating the ground (height <= 0) gets pushed up to Z=0 (Eq. 18
   branch 2); both corrections propagate to the rest of the body via
   geodesic-distance-weighted interpolation along the skeleton toward the
   anchor contact joint (Eq. 19-20), rather than only moving the exact
   joints that needed it. The 22-joint parent tree (skeleton.mentioned_
   bones()) is derived automatically from skeleton.py's own *_LINKS
   lists, arms anchored to Spine2 and legs to Hips (clavicles aren't
   tracked as their own joint in our reduced set). Note: Eq. 19's
   "Par(j)" branch is ambiguous in the extracted PDF text (garbled
   subscript, likely OCR) -- implemented as "an off-chain joint inherits
   its own nearest on-chain ancestor's value," the structurally sensible
   reading. This intentionally breaks bone-length rigidity (that's what
   FABRIK / TODO 5 restores, not applied here), so some visible
   stretching is expected at this stage, not a bug.
   Ran on Lewis/Ortiz -> `out/solve_penetrations_Lewis.blend`,
   `out/solve_penetrations_Ortiz.blend` (also includes the same YBot
   +1.5m-X reference spheres as TODO 3). Verified numerically against
   TODO 3's output: lowest-sphere-bottom mean penetration improved from
   -1.87cm/-3.36cm (Lewis/Ortiz) to -1.07cm/-1.07cm, and frames with
   >1cm penetration dropped from 201/198 (out of 201) to 56/56 for each
   character respectively. Also double-checked an apparent bug (Lewis
   and Ortiz hitting the *exact* same worst-case value, -3.55cm, at the
   same frame/joint) -- confirmed correct, not a coincidence: that joint
   (LeftFoot) is in the source's own landed set, so both characters'
   corrected height is set to literally equal the source's height for
   it, independent of target proportions, by construction (Eq. 18).
5. [done] Implement FABRIK (paper-sup.pdf, end of Section 6.2). Added to
   `src/spheres/motion.py` (`fabrik_chain`, `apply_fabrik`,
   `build_fabrik_scene`) + `fabrik.py`, layered on top of TODO 4. Textbook
   FABRIK (Aristidou & Lasenby 2011) -- not the Heron's-formula 3-link/
   4-link algorithm from the paper's Algorithm 1/2, which turned out on
   closer reading to be Section 8 material (TODO 6), not Section 6.2;
   Section 6.2 itself just says "a FABRIK step is applied" with no custom
   pseudocode. TODO 4's per-joint-corrected (bone-length-violating) joint
   positions become the input: `apply_fabrik` treats them as the desired
   pose and solves 5 chains -- spine (Hips -> Head) first, anchored at
   Hips, then each limb (anchored at Hips for legs / the just-solved
   Spine2 for arms) -- so the shared spine joints get resolved once, not
   clobbered by multiple independent chain solves. Each joint's sphere
   group gets shifted by however much FABRIK moved that joint, in full
   3D now (generalizing TODO 4's Z-only shift). Handles unreachable
   targets (chain shorter than the distance to reach) by fully extending
   in a straight line instead of iterating.
   Verified `fabrik_chain` in isolation first (reachable target: bone
   lengths preserved exactly, root fixed, end effector converges within
   tolerance; unreachable target: straight-line extension, exact bone
   lengths). Ran on Lewis/Ortiz -> `out/fabrik_Lewis.blend`,
   `out/fabrik_Ortiz.blend` (also includes the YBot +1.5m-X reference).
   Bug caught + fixed during verification: `fabrik_chain`'s convergence
   check ran *before* any forward/backward pass, so when the fed-in
   target already equals the end effector's current position (our
   pipeline's normal case -- TODO 4's desired position for the leaf
   IS the target), the loop exited on iteration 0 without ever running a
   pass, silently leaving intermediate joints untouched (max bone-length
   error unchanged at ~2.1cm across sample frames, both characters).
   Caught via an isolated regression test with a deliberately-violating
   chain + trivial (already-reached) target. Fixed by moving the
   convergence check to *after* the pass, guaranteeing at least one full
   pass always runs. After the fix, max bone-length error across sample
   frames is exactly 0.000000m for both characters (down from ~2.1cm),
   and ground-clearance stayed comparable to TODO 4's (mean -0.94cm/
   -1.01cm vs. TODO 4's -1.07cm/-1.07cm for Lewis/Ortiz) -- confirming
   FABRIK's rigidity fix didn't regress the penetration solving. Visual
   check left to the user in Blender.
   Follow-up (user report: "skeleton isn't moved along with spheres"):
   two real fixes, both in `src/spheres/motion.py`.
   (a) The *target* armature/mesh in `fabrik.py`'s output only ever
   reflected TODO 2's plain motion-copy rotations + TODO 3's rigid
   (dx,dy,dz) shift -- TODO 4/5's additional per-joint corrections only
   ever moved the drawn spheres, never the actual bones, so the skinned
   mesh and skeleton visibly diverged from the spheres. Fixed by adding
   `apply_fabrik_to_armature`: walks the 22-joint tree top-down and
   rotates each bone (a pure swing/minimal-rotation, no twist added --
   consistent with the paper's own "minimal twist" assumption, Section 2)
   to aim from its current head towards `apply_fabrik`'s resolved
   position for its child joint; since that result is already
   bone-length-consistent by construction, this reproduces it exactly.
   `build_fabrik_scene` now reads final sphere positions directly off the
   corrected armature afterward, replacing the old manual delta-shift.
   A second, real bug turned up while verifying this: Hips can itself
   pick up a `solve_penetrations` correction, but `target_armature.
   location` was only ever set to the rigid (dx,dy,dz) shift, never
   including that extra Hips-specific delta -- so FABRIK's fixed anchor
   (`resolved_positions["Hips"]`) silently disagreed with where the
   armature's actual root sat, and every chain inherited that same
   constant error outward from the root. Caught via a per-bone
   before/after-correction debug trace (found repeated identical error
   values across unrelated bones -- the signature of one shared,
   unfixed root error propagating everywhere). Fixed by folding
   `joint_offsets.get("Hips", 0.0)` into `target_armature.location`'s Z
   before running the armature correction. After both fixes, per-edge
   bone-length error measured directly from the posed armature (not the
   Python-side FABRIK result) is exactly 0.00000m across the *entire*
   animation for every leg edge, both characters; a residual 1.6-2.6cm
   remains only at the Spine2->Arm edges (and fades further out to the
   hands) -- a known, separate limitation, not a new bug: clavicles
   aren't tracked as their own joint in our reduced skeleton, so real
   shoulder articulation in the source motion can't be captured by a
   single straight Spine2->Arm edge.
   (b) In *every* "two-character" visualization (world_place.py,
   solve_penetrations.py, fabrik.py -- anywhere build_source_reference_
   spheres is used), the source (YBot) armature itself stayed at x=0
   while only its drawn spheres were shifted +1.5m -- so the (visible by
   default) source skeleton was left behind, disconnected from its own
   spheres. Fixed by setting `source_armature.location = (x_offset, 0, 0)`
   once in `build_source_reference_spheres`, and reading sphere positions
   off `source_armature.matrix_world` (which now naturally includes the
   offset) instead of adding it manually. Verified all 6 affected output
   files (`world_place_{Lewis,Ortiz}`, `solve_penetrations_{Lewis,Ortiz}`,
   `fabrik_{Lewis,Ortiz}`) now show the source armature at exactly
   (1.5, 0, 0), regenerated in place.
   Follow-up (user request: "add ybot(source) mesh for all double
   character vis"): all three "two-character" scripts show the source's
   own mesh alongside its spheres via `build_source_reference_spheres`.
   First attempt (`import_mesh_retargeted`) re-pointed the mesh's
   existing Armature modifier at the scene's already-present source
   motion armature and discarded its own freshly-imported one --
   verification caught that this silently broke the mesh: vertices came
   out ~100x too large and frozen (undeformed) across every frame, since
   each FBX import binds its own global-scale correction to its own
   objects, which reparenting the modifier alone doesn't carry over.
   Second attempt (`import_mesh_driven_by`) worked -- kept the mesh
   parented to its own freshly-imported armature and drove *that*
   armature's pose from the scene's source armature every frame via
   `apply_motion_copy_pose` -- but needed a *separate* skinned FBX
   (fbx/skin/YBot.fbx) purely to get that mesh from, on top of the
   bones-only fbx/motion/*.fbx driving the animation.
   Follow-up (user: "would it be easy if i add the motion fbx with the
   skin of ybot?" / "ive updated the fbx with skin. revert unnecessary
   changes before, and use those files"): `fbx/motion/*.fbx` now ships
   with its own baked-in skin (mesh + weights), not bones-only, making
   `import_mesh_driven_by` and the separate skin-fbx argument entirely
   unnecessary -- reverted back to just `import_additive` (which now
   hides any mesh it pulls in by default via a new `hide_mesh` param,
   since it's auto-parented to the armature it returns and most callers
   still don't want it shown -- e.g. motion_copy.py, check_motion.py),
   with `hide_mesh=False` passed explicitly wherever the source mesh
   should be visible. `world_place.py`/`solve_penetrations.py`/
   `fabrik.py` collapsed from 3 positional args (source_motion_fbx,
   source_skin_fbx, target_skin_fbx) to 2 (source_fbx, target_skin_fbx),
   since one file now covers fitting the source's own ground-height
   spheres, driving the animation, and supplying the reference mesh, all
   at once. `check_motion.py` similarly collapsed from 2 args to 1.
   `fbx/motion/` also gained a second motion clip (Goalkeeper-Ybot.fbx)
   -- per explicit instruction, not used anywhere; only Praying-Ybot.fbx
   is wired into any script or example command. Verified via
   depsgraph-evaluated mesh vertices (not the raw, undeformed base mesh
   data -- the bug caught in the first, wrong verification pass): with
   the reverted/simplified code, full-mesh bbox Z still correctly rises
   from ~0.02 (frame 1, standing, feet on the ground) to ~0.45-0.46
   (frames 60-150, kneeling, feet lift off the floor) while the head
   stays roughly level, and both armatures now show up as exactly two
   objects in the scene (target + source) instead of three (the old
   approach's extra driven copy). Regenerated all 6 output files, plus
   `motion_check_YBot.blend`, `motion_copy_{Lewis,Ortiz}.blend`.
6. Implement Semantic-Aware Objective and heuristic optimization,
   Regularization, Reconstructing Rotations (paper.pdf, Section 8).
