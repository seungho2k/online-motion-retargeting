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
   `source_result`/`source_offsets`/`source_specs`; `world_place.py`
   takes a `source_skin_fbx` arg. Verified numerically after the fix:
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
4. Implement solving penetrations (paper-sup.pdf, Section 6.2).
5. Implement FABRIK (paper-sup.pdf, end of Section 6.2).
6. Implement Semantic-Aware Objective and heuristic optimization,
   Regularization, Reconstructing Rotations (paper.pdf, Section 8).
