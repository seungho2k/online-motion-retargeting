# TODOs

Implementing the paper in `references/` (paper.pdf + paper-sup.pdf). Step 1
(fit spheres to a T-pose/bind-pose FBX skeleton via skin-weight-guided
k-means) is done — see SPEC.md.

Note: this skin-weight-guided k-means approach is itself a deliberate
simplification of the paper's own Step 1 (paper.pdf Eq. 2, paper-sup.pdf
Sec. 5.2): the paper optimizes each sphere by minimizing its volume
*outside* the character mesh (`V_out(g_i) = V_gi ∧ (¬V_mesh)`), sampling
points from both the *surface and interior* of the T-pose mesh and
assigning each to whichever sphere minimizes outside-volume increase
(Eq. 9-10), with an explicit enclosure constraint on the final radius.
Our implementation instead reuses the FBX's own skin weights (surface
vertices only, no interior sampling, no volume computation at all) to
decide each sphere's "related mesh" points, competes only within a
same-limb-link sibling group (not the paper's broader per-point
volume-minimizing assignment), and reports the *mean* distance to member
points as the radius rather than the paper's guaranteed-enclosing one
(kmeans.py's own docstring already flags this last point explicitly).
Sphere count and per-joint distribution (40 spheres across 22 joints)
were checked against paper-sup.pdf's own Table 5 and match exactly. Not
documented anywhere until now (no record of why the volumetric method
wasn't implemented as-is) -- most likely a pragmatic simplification,
since skin weights are already-available rig data while an exact
mesh-volume/boolean-intersection optimizer is substantially more
involved to implement.

Follow-up (user added `fbx/motion/Clap-Ybot.fbx`/`Taunt-Ybot.fbx` and
`fbx/skin/Peasant.fbx`, asked to run them through the pipeline).
`Peasant.fbx` (Mixamo-style, 43 bones) turned out to have no Middle
finger chain at all (only Thumb/Index), while `skeleton.py`'s
end-effector links hardcoded `HandMiddle1`/`HandMiddle3` as every
character's canonical hand-tip joint -- confirmed via a direct bone dump,
not a fuzzy-matching bug. Asked the user how to handle it (substitute
Index for Peasant only / skip Peasant / other) rather than guessing;
user chose "Index로 대체". Fixed with a narrow fallback in
`fbx_io.resolve_bone_name`: only for a `HandMiddle*` canonical name with
no direct match, try the corresponding `HandIndex*` name before raising
-- harmless for every other tested rig (Ortiz/Kaya/YBot all have real
Middle fingers, so the exact/case-insensitive match already succeeds and
the fallback is never reached for them). Verified: Praying->Peasant
FABRIK run succeeded, 0 NaN/Inf.

Follow-up (user, after the FABRIK/optimize hand-strength investigation
below: "손 끝 sphere도 이번에 추가한 peasant처럼 middle finger 대신 index
finger 사용하도록 고쳐서, taunt에 대해서만 새로 돌려서 별개로 저장해줘" --
try switching the hand-tip sphere/joint to the index finger everywhere,
not just as Peasant's fallback, and see if it helps). This turned out to
need more than `resolve_bone_name`'s narrow fallback: the canonical
joint name `HandMiddle3` was hardcoded directly in four places across
three files (`skeleton.py`'s own `END_EFFECTOR_LINKS`, `motion.py`'s
parent-tree builder and FABRIK chain builder, `semantic.py`'s
`limb_chains`) -- all of them needed to agree for FABRIK/optimize's
chain endpoints to stay consistent with whichever finger sphere-fitting
used, not just the sphere's own initial position. Refactored to a single
source of truth (`skeleton.hand_tip_bone()`/`end_effector_links()`,
initially gated behind a monkey-patchable `HAND_TIP_FINGER` module
attribute for the experiment) that every other call site now derives
from. Also fixed a related latent bug in `kmeans._dominant_bone_points`:
it re-derived its own "mentioned bones" set via a fresh
`skeleton.mentioned_bones()` call instead of using the `specs` list
`fit_spheres()` was actually given, so a caller-supplied `specs` with
different joint names (exactly this experiment) would have silently
looked up the wrong, stale vertex groups and gotten zero related points
for the affected sphere -- fixed by deriving `mentioned` from `specs`
directly. Ran Taunt only, for Ortiz/Kaya/Peasant, saved to
`out_experiment_index_finger/` (not `out/`); verified 0 NaN/Inf,
bond-length drift <=0.0002cm, and confirmed via a regenerated
`Praying_Ybot-to-Ortiz` (default Middle) combo that the refactor didn't
change default behavior at all -- Z range matched the prior shipped
output bit-for-bit ([0.0038, 1.7020]).

Follow-up (user: "middle finger 사용은 삭제해도 될 듯. 항상 index finger
사용하게 해" -- promote index to the permanent, only behavior; delete
middle). Simplified `hand_tip_bone()`/`end_effector_links()` back to
plain hardcoded `HandIndex*` strings, removing the `HAND_TIP_FINGER`
toggle entirely (no longer needed once there's only one behavior, same
pattern as this project's other toggle-to-permanent-default promotions).
Removed `resolve_bone_name`'s Peasant-only `HandMiddle`->`HandIndex`
fallback as dead code -- no canonical name can contain `HandMiddle`
anymore, so it could never fire again; Peasant's hand-tip joint now
resolves directly, no fallback needed. Updated `SPEC.md` (still said
`HandMiddle1`/`HandMiddle3`/`HandMiddle4`) to match. Confirmed no other
`HandMiddle` references remain anywhere in the codebase (grepped after
the change; the two hits left are inside historical docstring prose
quoting old measurements from before this change, not live code).

Because sphere fitting itself changes under this promotion (not just the
optimize stage, unlike the alternate-sweep promotion above) -- affecting
every downstream stage -- archived the entire prior `out/` plus the
`out_experiment_alternate_sweep/`/`out_experiment_index_finger/`
experiment folders to `archive/out_20260904_pre-index-finger/`, then
rebuilt the full 5-stage pipeline (`1_motion_copy` through
`compare_all`) for all 18 `out/<Motion>_Ybot-to-{Ortiz,Kaya,Peasant}/`
combos (6 motions x 3 characters) under the new index-only default (still
with alternate-sweep, per the earlier promotion). The first full-batch
attempt was killed by the environment partway through (6 of 18 combos
done, one more mid-flight) with no error in its own log -- resumed in
smaller per-motion chunks instead of one single 90-call batch, which
completed the rest without further interruption. Verified across all 18
regenerated `compare_all.blend`: 0 NaN/Inf, bond-length drift
<=0.0003cm, every file's hand-tip spheres now named `...HandIndex3`
throughout the pipeline (fitting through FABRIK/optimize, not just the
initial fit). Also regenerated the per-character T-pose-only sphere
visualization this file already documents above
(`out/spheres/<Character>.blend`, via `main.py`/`spheres.cli`, unchanged
code -- just re-run since `skeleton.build_sphere_specs()`'s default
output changed) for Ortiz/Kaya/Peasant/YBot: all 4 show exactly 40
spheres (matching paper-sup.pdf Table 5's count), 0 NaN/Inf, hand-tip
spheres named `Sphere_{Left,Right}HandIndex3`.

**Note on `out/` layout**: the flat `out/<N>_<script>_<Motion>_<Character>.blend`
filenames described throughout the TODO entries below are the *original*
layout, kept here as historical record of what was run. `out/` was later
restructured into `out/<Motion>_<Rig>-to-<Character>/<N>_<script>.blend`
folders (motion+source rig as the top-level folder, target character
appended after `-to-`; steps numbered 1=motion copy, 2=world place,
3=solve penetrations/fabrik, 4=optimize -- solve_penetrations.py's own
file isn't generated as part of the routine pipeline, since fabrik.py's
build_fabrik_scene already runs that step internally as its own starting
point, see solve_penetrations.py's docstring), plus `compare_all.py`'s
`compare_all.blend` (every stage + the source reference laid out side by
side in one file). `cli.py`'s standalone per-character sphere-fit
visualization moved to `out/spheres/<Character>.blend`.
`check_motion.py` (the TODO 1 sanity check below) similarly isn't run as
part of the routine pipeline and gets no dedicated `out/` folder of its
own -- every other stage's file already includes a source reference
column (`build_source_reference_spheres`), which covers the same "do
spheres stick to the source body correctly" check; run check_motion.py
standalone (with an explicit `-o`) only if you want to isolate that
check on its own. Characters/motions later archived (see `archive/out/`)
were moved before this restructuring and kept their old flat names. New
runs use the folder layout; `<script>.py -o` still overrides it if a
flat path is ever wanted.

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
   `fbx/motion/Praying-Ybot.fbx` -> `out/2_motion_copy_Praying_Lewis.blend`,
   `out/2_motion_copy_Praying_Ortiz.blend`. Verified numerically (finite, sane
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
   `fbx/motion/Praying-Ybot.fbx` -> `out/3_world_place_Praying_Lewis.blend`,
   `out/3_world_place_Praying_Ortiz.blend`.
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
   Follow-up (user-reported Z jitter on StandUp, not from the paper):
   Eq. 11-15's own contact-joint rule (`contact_joint`) re-picks fresh
   every frame purely from that frame's own heights, with no memory of
   the previous frame's choice -- diagnosed via a throwaway debugging
   tool (`contact_joint_debug.py`, visualizes which joint gets picked
   per frame) that this flip-flops between two joints hovering near-tied
   around `GROUND_EPSILON` (27 flips in 94 StandUp frames, including
   implausible Neck/Hand/Hips picks during the "getting up off the
   ground" phase), producing a visible Z stutter even though each pick
   is individually correct per the paper's own rule. Two independent
   fixes, both opt-in at first and later promoted to the only behavior
   (no longer separately toggled) once verified safe everywhere they're
   used:
   (a) `sticky_contact_joint` (user-proposed): once a joint is locked on,
   keep using it for as long as it stays in L_A (Eq. 13's landed set,
   `H_A(j) < epsilon_h`) regardless of whether some other joint would
   currently score higher under the paper's own fresh-pick rule; only
   once the locked joint itself leaves L_A does a fresh `contact_joint()`
   pick happen. `ground_offset` threads this through via a `previous`
   parameter (defaults to None, i.e. no prior contact, which reduces
   to the paper's own fresh pick on frame 1). Verified: flips dropped
   27 -> 1 on StandUp, jitter reduced 71-94% at the world-place stage.
   (b) `_apply_lowpass_dz` (not from the paper): even with (a), the dz
   *value* itself can still carry residual high-frequency noise (a
   locked joint's own height isn't perfectly smooth, or the rare
   genuine L_A exit still causes a sharp, un-smoothed step) -- fixed by
   Gaussian-smoothing the whole per-frame dz sequence (sigma=2 frames,
   zero-phase/non-causal since the entire sequence is known upfront via
   a new `compute_dz_sequence` pre-pass, so there's no reason to accept
   a causal filter's latency). Verified using dz's second-difference
   ("jaggedness") as the jitter metric, since first-difference mostly
   reflects real motion, not noise: on top of (a) already applied,
   mean|accel| dropped 0.36cm -> 0.14cm and max|accel| dropped
   9.76cm -> 0.68cm on StandUp/Ortiz.
   Both were verified together across all 8 motion x character combos
   existing at the time (Praying/StandUp/Clap/Taunt x Ortiz/Kaya): 0
   NaN/Inf, sub-micrometer bond-length preservation (unaffected, since
   this only changes the rigid world-place shift, not any bone-length
   math), and no regressions to already-good cases.
   Follow-up (user: "sticky lowpass는 기본값으로 하자" -- make sticky+
   lowpass the only behavior, no longer an opt-in): removed the
   `sticky_contact`/`lowpass_dz` boolean toggle parameters entirely from
   every `build_*_scene` function and the `--sticky-contact`/
   `--lowpass-dz` CLI flags from world_place.py/solve_penetrations.py/
   fabrik.py/optimize.py/compare_all.py/contact_joint_debug.py --
   `compute_dz_sequence` now unconditionally uses sticky selection and
   always Gaussian-smooths, since no regression was ever found from
   doing so anywhere they were tested. Deleted `out_experiment_sticky/`
   and `out_debug/` (their whole purpose -- comparing sticky/lowpass
   against the paper's original fresh-pick behavior -- no longer applies
   once there's only one behavior), and regenerated every `out/`
   motion x character combo's full pipeline (`1_motion_copy` through
   `compare_all`) under the new default: Praying/StandUp/Clap/Thinking x
   Ortiz/Kaya. Taunt-Xbot's `out/` results were deleted but *not*
   regenerated -- `fbx/motion/Taunt-Xbot.fbx` (never git-tracked) was
   found missing from disk partway through this cleanup, with no way to
   recover it; the user was informed and explicitly chose to delete its
   stale (pre-sticky) results anyway rather than keep an outdated copy
   around.
   Follow-up (user report: PushUp-Ybot -> Ortiz, "the source clip is a
   loop but world_place already breaks it -- first and last frame have
   completely different Z"). Confirmed the source clip genuinely is a
   perfect loop first (bit-for-bit identical local bone rotations at
   frame 1 vs frame 47), so the reported Z mismatch (~15.5cm on Hips)
   is a real bug, not user error. Root cause: `sticky_contact_joint`'s
   memory of the previously-locked contact is inherently open-ended, not
   circular -- frame 1 always starts with `previous=None` (a fresh,
   memory-less pick, landing on "Spine" here -- the highest of ~18
   simultaneously near-ground joints at this pose), while frame 47
   (the *identical* pose, reached the long way around through the whole
   clip's sticky memory) stays locked on "RightForeArm" (landed on and
   locked much earlier, never had a reason to leave L_A). Both picks are
   individually correct per sticky_contact_joint's own rule -- the rule
   was simply never designed with the sequence wrapping back around to
   its own start. `Thinking-Ybot.fbx` turned out to be a perfect loop
   too (checked once this pattern was suspected); Praying-Ybot.fbx and
   Stand-Ybot.fbx are not (large pose differences start-to-end, expected
   -- those clips genuinely end in a different pose than they start).
   Fixed in `src/spheres/motion.py`: new `_is_looping_motion` (compares
   every bone's local rotation quaternion at frame `start` vs `end`,
   tight tolerance) gates new behavior in `compute_dz_sequence`, which
   was restructured into two phases -- (a) compute every frame's own
   source/target heights once (needed regardless of how many times the
   sticky pass itself runs), (b) run the sticky pass, seeded with
   `previous=None` same as before, purely to discover what contact
   naturally ends up locked at frame `end`. For a confirmed-looping clip
   only, the sticky pass is then re-run seeded with *that* frame `end`
   contact instead of None -- i.e., treating "the frame before `start`"
   as `end` itself, consistent with the clip actually looping -- and
   repeated (capped at 5 iterations, converges immediately in every case
   tested) until the seed used and the pass's own ending contact agree,
   since re-seeding can itself shift which joint ends up locked partway
   through. `_apply_lowpass_dz` also gained a `circular` flag (wrap
   padding instead of edge-clamping) so the Gaussian smoothing itself
   reaches across the seam too, not just the contact selection -- without
   it, a small residual kink in dz's *value* (not just which joint it's
   for) would have remained right at the seam even after the contact fix.
   Non-looping clips take the exact prior single-pass, edge-padded code
   path, unconditionally on `_is_looping_motion` returning False, so
   there's no behavior change possible for them -- verified numerically
   on Praying/Stand anyway (identical (contact, dz) sequences, byte for
   byte). Verified on the reported case: frame 1 and frame 47 now both
   pick `RightForeArm`, with dz differing by ~1mm (was ~15.5cm on the
   resulting Hips Z); Thinking-Ybot's own loop seam similarly tightened
   from whatever gap it had to ~0.03cm. Scanned all 8 current
   `out/<Motion>_Ybot-to-{Ortiz,Kaya}/` combos for regressions: 0
   NaN/Inf, bond-length residuals and jump patterns unchanged from
   already-documented ranges everywhere -- including PushUp's own
   already-flagged opening/closing-frame contact-churn limitation
   (frames ~1-9, ~40-46), confirmed unrelated and untouched by this fix
   (that's an *instability in picking* the contact joint among many
   simultaneously-landed candidates mid-sequence; this fix is about the
   sequence's own start and end *disagreeing* on an otherwise-identical
   pose, a different bug class). Regenerated `out/PushUp_Ybot-to-
   {Ortiz,Kaya}/` and `out/Thinking_Ybot-to-{Ortiz,Kaya}/` (the two
   looping clips, directly affected) plus `out/Praying_Ybot-to-
   {Ortiz,Kaya}/` and `out/Stand_Ybot-to-{Ortiz,Kaya}/` (unaffected, but
   regenerated anyway to keep every `out/` file in sync with the same
   code version, per this project's established practice) -- all 8
   combos in place.
   Follow-up (user comparison, after running both `sticky=True` and a
   `--fresh-contact` experiment -- see the follow-up above this one --
   on PushUp: "with `sticky`, later stages sometimes jump even when
   world_place looks smooth; with fresh, that only happens when
   world_place already looks jittery there too -- fresh seems better
   structurally, can we keep it but remove its own jitter?"). The
   observation matches the architecture: `sticky`'s locked-on contact
   identity can persist past the point it still reflects the current
   frame's pose, disagreeing with solve_penetrations' own always-fresh
   `landed_source` computation for that same frame and feeding an
   inconsistency into later stages unrelated to dz's own smoothness;
   `sticky=False` (fresh identity) can't have that specific problem by
   construction, at the cost of carrying whatever raw per-frame jitter
   the identity pick itself has (the original problem `sticky` was
   invented to fix, see the follow-up above).

   Fixed by decoupling contact *identity* selection from dz *value*
   smoothing in `compute_dz_sequence`, previously tied together as one
   `sticky` flag: gained a second, independent `smooth: bool | None`
   parameter (`None`, the default, matches `sticky` -- preserving both
   previously-existing configurations, sticky+smoothed and fresh+raw,
   without passing `smooth` at all). `sticky=False, smooth=True` is the
   new third combination this enables: fresh per-frame contact identity
   (always agrees with what solve_penetrations independently computes
   for that same frame) with dz's own high-frequency noise still
   Gaussian-smoothed. Threaded through every `build_*_scene` function
   and a new `--smooth-dz` CLI flag (meant to combine with
   `--fresh-contact`) in world_place.py/fabrik.py/optimize.py/
   compare_all.py. Verified on PushUp-Ybot -> Ortiz: dz's own jaggedness
   (mean |second-difference|, the same jitter metric used throughout this
   project) dropped from 4.20cm (`--fresh-contact` alone) to 0.37cm
   (`--fresh-contact --smooth-dz`) -- close to, though not quite as low
   as, `sticky`'s own 0.17cm, since a genuine fresh contact-identity
   switch still shows as a real (if now smoothed-over) step, unlike
   `sticky`'s locked identity which mostly avoids switching at all.

   Second, smaller bug caught while verifying this combination's own
   loop-seam behavior: a looping clip's frame `end` is typically an
   *exact duplicate* of frame `start` (confirmed: PushUp-Ybot's raw dz at
   frame 1 and frame 47 match exactly), i.e. the true period is
   `end - start` frames, not `end - start + 1` -- but `_apply_lowpass_dz`'s
   circular fix (see the follow-up above) wrapped the *full* array,
   double-counting that duplicate frame and leaving frame `start`'s and
   frame `end`'s own smoothing windows subtly asymmetric. Small enough to
   be easy to miss on `sticky=True` (~1mm residual, since sticky already
   suppresses most raw noise going into the smoother) but clearly visible
   once `sticky=False` added much more raw per-frame noise for the
   asymmetry to amplify (~2cm residual, measured on the same PushUp
   case). Fixed by wrapping only the unique period (`dz[:-1]`) when
   frame `end` is confirmed to duplicate frame `start`, then setting
   frame `end`'s own smoothed value equal to frame `start`'s directly
   (provably exact for a true loop, not an approximation) -- verified:
   both `sticky=True` and `sticky=False, smooth=True` now show *exactly*
   0.00000cm difference between frame 1 and frame 47's dz on PushUp,
   down from 0.00012cm and 0.0224cm respectively. Rescanned all 8 current
   `out/` combos for regressions from this precision fix: 0 NaN/Inf, jump
   patterns and bond-length residuals unchanged from their already-
   documented ranges. Regenerated `out/PushUp_Ybot-to-{Ortiz,Kaya}/` and
   `out/Thinking_Ybot-to-{Ortiz,Kaya}/` (the only combos using circular
   smoothing) with the exact fix; Praying/Stand are non-looping and
   therefore untouched by it. Generated the new `sticky=False, smooth=True`
   combination for PushUp x {Ortiz,Kaya} into `out_experiment_fresh_smooth/`
   (mirroring `out_experiment_fresh_contact/`'s naming from the follow-up
   above) for the user to evaluate directly in Blender against both
   `out/` (sticky) and `out_experiment_fresh_contact/` (fresh, unsmoothed)
   -- not yet promoted to the default, pending that evaluation.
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
   Ran on Lewis/Ortiz -> `out/4_solve_penetrations_Praying_Lewis.blend`,
   `out/4_solve_penetrations_Praying_Ortiz.blend` (also includes the same YBot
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
   Follow-up (user report, Praying-Ybot -> Kaya: a knee visibly snaps
   right as it approaches the ground during the kneeling motion, one
   frame before/after, even though the underlying motion is smooth).
   Root-caused as a second, distinct discontinuity from the contact-
   joint jitter fixed above: `landed_source`'s own membership test
   (`h < GROUND_EPSILON`, i.e. Eq. 13's own landed set) is an unsmoothed
   hard cutoff -- once a joint's source height crosses under 5cm, its
   correction formula flips from the geodesic-interpolated ("soft")
   value every not-yet-landed joint gets to the exact ("hard")
   `source_heights[j] - target_heights[j]` snap, with no relationship
   between the two values at the crossing. Measured directly on the
   reported case: source height crossed 5.33cm -> 4.38cm (a perfectly
   ordinary ~1cm/frame kneel-down step), but the target knee's Z
   jumped -3.86cm in that single frame -- clearly visible against the
   surrounding frames' own natural -1.4cm to -2.5cm per-frame movement.
   Not the same bug as the contact-joint fix above (that one is about
   flip-flopping between two joints across *many* frames; this one is a
   single, clean, one-way threshold crossing, so a sticky/hysteresis
   fix wouldn't touch it at all -- the value formula itself needs to be
   continuous across the boundary, not just the joint selection).
   Fixed by blending a landed_source joint's own correction between its
   exact value and a computed "soft fallback" (`_geodesic_contribution`,
   the same interpolation any not-yet-landed joint gets, computed from
   *other* landed joints with this one excluded) as a smooth function of
   how far below GROUND_EPSILON its own height is (`_landed_blend_weight`
   -- cosine ease, weight 0 right at the threshold so it's continuous
   with the pre-crossing soft value, ramping to 1 over a narrow 2cm band
   so a joint solidly grounded for many frames still gets the paper's
   own exact correction, not a permanently-diluted blend). Only the
   `landed_source` criterion is blended -- `penetrating_target` (a joint
   whose shifted height has actually gone negative, i.e. visibly inside
   the ground) is left as an unconditional hard snap, since that one is
   a genuine floor constraint, not an arbitrary epsilon, and smoothing
   it would trade a snap for a few frames of visible ground clipping.
   `hard_joints` membership (used elsewhere, e.g. FABRIK's sub-chain
   splitting) is untouched -- still exactly `to_fix`'s original
   threshold-based set; only the *value* assigned is blended.
   Bug caught during verification: an initial version blended only the
   joint's own final `offsets[j]`, but left the *unblended* value in
   `direct[j]` feeding the geodesic-propagation loop -- so a distant
   joint merely *inheriting* part of the landed joint's correction (e.g.
   the spine, downstream of a newly-landed knee) still saw the same
   discontinuity, just scaled down by geodesic distance instead of
   eliminated. Fixed by blending `direct[j]` itself before the
   propagation loop runs, from a frozen snapshot of the unblended values
   (so multiple simultaneously-blending joints, if that ever happens,
   don't feed each other's already-blended output back in).
   Verified on the exact reported case (Praying -> Kaya): the -3.86cm
   snap at the crossing frame dropped to -1.58cm, indistinguishable from
   the surrounding frames' own natural range. Scanned the whole
   animation for both targets plus Stand-Ybot and Thinking-Ybot (both
   targets): 0 frames with a >2.5cm jump coinciding with a hard-flag
   transition (down from the original 1 confirmed snap plus whatever
   smaller ones existed below the diagnostic's original 3cm net).
   0 NaN/Inf; bond-length residuals unchanged from their already-
   documented range (this only changes `solve_penetrations`'s output
   *before* FABRIK runs, and FABRIK's own rigidity guarantee is
   structurally independent of what target position it's chasing).
   Also found, but explicitly *not* fixed here (different bug, flagged
   to the user, not requested): PushUp-Ybot's opening frames (character
   lying flat, ~17-18 of the skeleton's 22 joints simultaneously inside
   `landed_source` at once) still show large jumps, because `contact`
   itself keeps changing nearly every frame there -- not a sticky_
   contact_joint failure (it's still correctly holding on exactly as
   long as the locked joint stays in L_A), but a case where the locked
   joint itself genuinely, repeatedly exits L_A for a frame or two at a
   time while nearly the whole body hovers right at the threshold,
   forcing legitimate re-picks that can each land somewhere very
   different. This blend fix doesn't address unstable *contact
   selection* under many-simultaneous-landed conditions, only a single
   joint's own value discontinuity at its own threshold crossing.
   Regenerated all 8 `out/<Motion>_<Rig>-to-{Ortiz,Kaya}/` combos in
   full (`1_motion_copy.blend`/`2_world_place.blend` don't call
   solve_penetrations and are numerically unaffected, but were
   regenerated too since fbx/motion/'s available clips had also changed
   since the last full run) for the motions present at the time
   (Praying/PushUp/Stand/Thinking) -- Clap-Ybot/StandUp-Ybot's `out/`
   results were deleted rather than regenerated, since neither source
   fbx exists under those names anymore.
   Follow-up (user report: PushUp-Ybot -> Ortiz/Kaya, a position spike
   already visible -- mildly -- at world_place and clearly wider by
   solve_penetrations/FABRIK). Root-caused, via a diagnostic dumping
   solve_penetrations' own `direct`/`hard_joints` frame by frame, to a
   *third* hard-threshold discontinuity, this time on the
   `penetrating_target` criterion (target_heights <= 0) rather than
   `landed_source`: Hips and Spine -- nowhere near the ground in the
   source (Hips' own source height stayed ~15-19cm there) and not
   semantically a hand/foot contact -- flipped in and out of
   `hard_joints` every few frames anyway, each flip moving the whole
   leg+spine chain 5-6cm at once. Cause: `target_heights` already
   includes the single *uniform* per-frame world-place shift, calibrated
   to whichever joint is sticky-locked as `contact` (here,
   RightForeArm, itself oscillating up and down with the push-up's own
   real motion) -- Hips/Spine's own (unshifted) heights happened to sit
   close enough to that shift's magnitude that the sum wobbled across
   target_height == 0 repeatedly, even though neither joint's true
   position was doing anything unusual (measured: Hips' shifted height
   went -1.10cm -> +0.94cm between two frames of perfectly ordinary
   motion). Distinct from the landed_source fix directly above --
   confirmed a matching weighted blend (mirroring `_landed_blend_weight`)
   does *not* work here, because `penetrating_target`'s own exact formula
   (-target_heights[j]) already goes to exactly 0 at its own boundary
   (correct), while the geodesic-propagated value from other genuinely-
   penetrating joints (feet, hands) sits at a roughly constant, unrelated
   few-cm offset near that same crossing (measured ~-4cm for Hips,
   essentially flat) -- so a weighted average of the two just produces
   its own new, different value partway through the crossing (measured:
   the jump merely spread across one extra frame instead of being
   eliminated). Fixed instead by removing `penetrating_target` from the
   shared `to_fix`/`direct`/propagation pipeline entirely (only
   `landed_source` seeds it now) and, after propagation settles every
   joint's base offset, taking a final per-joint `max()` against
   `penetrating_target`'s own exact formula for every joint not already
   fixed via `landed_source`. This is continuous by construction with no
   band/weight parameter needed: `-target_heights[j]` is already a smooth
   function of a smoothly-moving height and naturally goes to 0 exactly
   at its own threshold, so right at the crossing the max simply keeps
   returning whatever propagated value was already in use a moment
   before (no discontinuity), while a joint that's *genuinely* deeply
   penetrating still gets the old hard-snap-to-zero value via the same
   max. A joint is marked hard only when the penetration term actually
   wins the max, so FABRIK's exact-hit obligation still applies to
   genuinely-penetrating joints but not ones a propagated value already
   covers. Side effect (accepted, low-risk): a `penetrating_target`-only
   joint's correction no longer propagates onward to *other* joints the
   way it used to (it's no longer a member of the shared `direct` pool)
   -- judged acceptable since joints deemed hard purely via this
   criterion are the exception, not the rule (most genuinely-grounded
   extremities are *also* `landed_source` and keep full propagation via
   that path, unaffected). Verified on the exact reported case: the
   frame 13-14 and 37-40 Hips/Spine jumps are gone on both Ortiz and
   Kaya, with solve_penetrations' Hips-Z trajectory now smoothly
   continuous through both crossings (matching the propagated trend on
   one side and the near-zero exact correction on the other, no residual
   step at all). Scanned all 8 current combos for regressions: 0 NaN/Inf,
   bond-length residuals unchanged from their already-documented range,
   and 0 new jumps introduced anywhere outside PushUp's own already-
   flagged opening/closing frames (frames ~1-8 and ~43-47, where nearly
   the whole body is simultaneously near the ground and `contact` itself
   keeps re-picking) -- confirmed those remaining jumps are the *same*,
   already-documented "many simultaneous landed joints destabilize
   contact selection" limitation from the follow-up directly above, not
   a new issue and not something this fix addresses (it's a `contact`-
   selection instability, not a value-formula discontinuity, so it's a
   different bug class entirely). Regenerated `out/PushUp_Ybot-to-
   {Ortiz,Kaya}/` first (the reported case), then the remaining 6
   `out/<Motion>_Ybot-to-{Ortiz,Kaya}/` combos, all in place.
   Follow-up (user: "scaled, inherited 전파 우선순위만 수정한 버전으로 전체
   out 만들어줘" -- rebuild everything using only the scaled/inherited
   propagation-priority fix from prior experimentation, dropping every
   other variant that had accumulated). The shipped `solve_penetrations`
   had drifted out of sync with this project's own experimentation: it
   still carried an even older third design (`_landed_blend_weight`'s
   2cm-band cosine blend for L^A's boundary, plus a `previous_offsets`
   per-frame rate limiter) that was never part of the confirmed-best
   `out_experiment_verify/` 3-way comparison (`1_wide_band`/
   `2_hard_cutoff`/`3_paper_original`). Ported the confirmed-best design
   (`solve_penetrations_paper_original`'s plain binary L^A/L^B + geodesic
   propagation with scaled-over-inherited priority: a receiver joint
   directly on a correcting joint's own chain-to-`contact` gets that
   joint's real distance-decayed value; a receiver off every correcting
   joint's chain instead inherits its nearest on-chain ancestor's value;
   when both exist, scaled wins outright) into the real shipped
   `solve_penetrations`, deleting `_landed_blend_weight`,
   `_geodesic_contribution`, `LANDED_BLEND_BAND`, `MAX_OFFSET_STEP`, and
   the `previous_offsets` parameter entirely (all patches for problems
   specific to the smoothing approaches being dropped). The `penetrating_
   hard` branch's own `max()`-based continuity trick (see above) was
   kept unchanged -- it isn't part of what changed. Archived every prior
   `out/`/`out_experiment_*/` folder except `out_experiment_verify/`
   (the source of the confirmed-best design, kept for reference) to
   `archive/out_20260904_pre-scaled-inherited-only/`, then regenerated
   the full `out/<Motion>_Ybot-to-{Ortiz,Kaya}/` set (1-5 through
   compare_all) under the simplified code. Verified 0 NaN/Inf across all
   regenerated combos.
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
   lengths). Ran on Lewis/Ortiz -> `out/5_fabrik_Praying_Lewis.blend`,
   `out/5_fabrik_Praying_Ortiz.blend` (also includes the YBot +1.5m-X reference).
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
   `1_check_motion_Praying_YBot.blend`, `2_motion_copy_Praying_{Lewis,Ortiz}.blend`.
   Follow-up (user reports, after TODO 6 landed and got run across all
   three motion clips): (1) "praying on Ortiz" -- the knee's H (ground
   height) matches the source almost exactly right after solve_
   penetrations, but jumps far too high immediately after FABRIK; (2) in
   PushUp, where hands and toes both touch the ground at once, the toes
   stay put but the hands slide/bounce frame to frame instead of staying
   planted like the source's do. Root-caused (not one bug, two, both in
   `apply_fabrik`/`apply_fabrik_to_armature`, both about handling
   *multiple* simultaneously-grounded joints, which a kneeling pose
   (knee + toe) or a push-up (hand + fingertip) both produce and a
   simple standing pose doesn't):
   (a) `apply_fabrik`'s per-chain `fabrik_chain()` call only ever
   targeted the *leaf* (e.g. ToeBase/HandMiddle3) -- any *interior*
   joint's own exact solve_penetrations() correction (e.g. a grounded
   knee, or a grounded palm one joint short of the fingertips) was
   silently discarded, since plain single-target FABRIK only pins a
   chain's root and leaf and lets bond-length propagation place
   everything in between however it likes. Fixed by having
   `solve_penetrations()` also return *which* joints got an exact
   (`direct`, i.e. "hard") correction -- `to_fix | {contact}` -- and
   having `apply_fabrik()` split each chain into consecutive sub-chains
   at every hard joint it contains (in root-to-leaf order, always
   including the leaf), running `fabrik_chain()` on each sub-chain
   anchored at the previous one's own now-fixed endpoint, instead of one
   single-target solve for the whole chain. Verified in isolation
   (`check_update_chain.py`-style throwaway script, not committed):
   every hard joint on a chain is now hit exactly when reachable from
   its own (much shorter) sub-chain, degenerating to the exact old
   single-segment behavior when a chain has zero interior hard joints.
   (b) A second, deeper bug surfaced *while verifying fix (a)*:
   `apply_fabrik_to_armature` rotates each *bone* (not joint) to aim at
   its child's resolved position, processing depth-first -- but several
   bones have *more than one* tracked child at once (Hips ->
   Spine/LeftUpLeg/RightUpLeg; Spine2 -> Neck/LeftArm/RightArm). The
   original code rotated the shared parent bone once *per child*.
   only the *last*-processed child ended up correctly aligned, and every
   earlier sibling got silently dragged out of place by whichever
   rotation(s) came after it -- entirely invisible to bond-length-only
   checks (a rotation always preserves the bone's own length from
   wherever the parent *currently* is, correct or not), which is why
   TODO 5's original "0.00000m for every leg edge" verification never
   caught it: nobody had checked *absolute* intermediate-joint accuracy
   before, since fix (a) is what made intermediate joints' absolute
   positions matter for the first time. Caught by instrumenting
   apply_fabrik_to_armature step-by-step and finding LeftUpLeg's
   position measurably changed *again*, wrongly, between the iteration
   that correctly placed it and the iteration that read it back as a
   parent for LeftLeg. Fixed with two changes: (i) group children by
   their shared parent bone and apply *one* rotation per parent bone
   that best-fits *all* of its tracked children at once
   (`_best_fit_rotation`, Kabsch/SVD orthogonal-Procrustes solution,
   `_swing_rotation` kept as the exact-for-one-pair fast path), instead
   of one mutually-overwriting rotation per child; (ii) aim each child
   from the bone's *actual* current head, not the unreachable ideal
   `resolved_positions[parent]` (which a multi-child parent's own
   compromise rotation generally can't hit exactly) -- using the actual
   position is provably the closest that child's own fixed-bond-length
   placement can get to its target, and turned out to have a strong
   error-damping effect down the rest of the chain (see numbers below).
   Measured a hard mathematical floor on how far (a)+(b) can go for a
   *symmetric* multi-hard-child conflict specifically: at the
   frame-61 Ortiz-kneeling example, the angle between Hips's
   LeftUpLeg and RightUpLeg directions is 116.55 deg in the current pose
   but the independently-computed desired positions want 100.48 deg --
   since a single rotation preserves the angle between any two of a
   bone's children exactly, no rotation of Hips (however weighted) can
   satisfy both legs' exact corrections at once when solve_penetrations
   corrected them independently to a mutually-inconsistent angle; raising
   a weighted-Kabsch weight for both conflicting children from 1 to 1000
   was verified to leave their own achieved error *unchanged* (~0.14
   direction error either way) while needlessly sacrificing the (non-
   conflicting) spine's accuracy -- so `apply_fabrik_to_armature`'s
   `hard_joints`-based weighting uses a modest constant (4.0, not 20+),
   which helps the common *asymmetric* case (one hard child, one soft
   sibling) without meaningfully fighting a losing, floor-limited battle
   in the symmetric case.
   Verified numerically, before -> after, on the exact reported
   scenarios (paper-sup.pdf Eq. 12's H, sphere-bottom height, matching
   what solve_penetrations() itself is calibrated against -- not raw
   joint Z, which a first, wrong version of this diagnostic used and
   which gave misleadingly large numbers unrelated to the real bug):
   praying/Ortiz kneeling (41 sampled frames, mean |error| vs. source
   height): LeftToeBase 1.3cm -> 0.15cm, RightToeBase ~0 -> 0.13cm
   (both leaves, now consistent and near-exact); LeftLeg (knee) 2.25cm
   -> 1.92cm, RightLeg 1.8cm -> 2.29cm (still bounded by the proven
   geometric floor above, but now symmetric/predictable instead of
   erratic -- previously RightToeBase's error varied wildly frame to
   frame depending on which of the two legs happened to be processed
   last). PushUp/Ortiz (24 sampled frames): LeftHandMiddle3 (fingertips,
   the true leaf -- the specific joint the "sliding/bouncing" complaint
   was about) mean |error| 4.35cm -> 0.05cm, max 13.2cm -> 0.16cm;
   RightHandMiddle3 2.81cm -> 0.11cm, max 12.9cm -> 0.44cm; LeftHand
   (interior, one joint short of the fingertips, immediately downstream
   of Spine2's own multi-child compromise) 4.69cm -> 2.23cm, max
   11.6cm -> 2.83cm; RightHand 3.74cm -> 2.17cm, max 11.2cm -> 2.98cm.
   PushUp/Lewis showed the same pattern at smaller absolute magnitudes.
   Confirmed no regressions: bond-length drift from each character's own
   frame-1 rest length is numerically identical before and after this
   fix for every regenerated file (still bounded by the pre-existing,
   separately-documented Spine2->Arm/clavicle-less residual, e.g.
   1.65cm/2.57cm/4.82cm/7.40cm/1.07cm/1.68cm across the six
   Praying/Goalkeeper/PushUp x Lewis/Ortiz combinations) and no NaN/Inf
   across any regenerated output. Regenerated all 14 affected files
   (`5_fabrik_Praying_{Lewis,Ortiz}.blend`, `5_fabrik_{Goalkeeper,PushUp}_
   {Lewis,Ortiz}.blend`, and the `6_optimize_*` equivalents -- `3_world_
   place_*`/`4_solve_penetrations_*` outputs are numerically unaffected,
   since neither script calls apply_fabrik/apply_fabrik_to_armature, so
   were left as-is; filenames shown here reflect the later out/ renaming
   pass that added numeric prefixes and dropped the pre-motion-name
   duplicate copies each pair had accumulated).
   Follow-up (user report: Praying->Ortiz, a single frame (166) where
   Hips and nearby joints visibly snap out and back). Root-caused, via a
   diagnostic script dumping `apply_fabrik`'s per-stage inputs/outputs
   frame-by-frame around frame 166, to `fabrik_chain`'s reachable/
   unreachable branch (motion.py): it's a hard binary switch on
   `norm(target-root) >= total_length` -- reachable runs the iterative
   forward/backward FABRIK passes, unreachable instead extends the chain
   in a straight line towards the target. In exact arithmetic both
   branches agree exactly at the boundary, so this shouldn't be visible
   -- except the Praying animation's right leg straightens out of a kneel
   through exactly this stretch, so `norm(target-root)` hovers within
   fractions of a millimeter of `total_length` for several frames, and
   which side of that hairline boundary a given frame lands on flips on
   essentially insignificant per-frame numeric noise. That alone
   wouldn't matter, except the iterative branch's old defaults (10
   iterations, 1e-4 tol) converge far too slowly for a near-fully-
   extended chain specifically -- confirmed directly: with those
   defaults, 10 iterations left the leaf a measured 4.7mm short of its
   target on every reachable frame in this stretch (hitting the
   iteration cap, not the tolerance), stuck close to the chain's
   original bent "shape prior" instead of converging toward the correct
   near-straight configuration -- while the one frame that happened to
   compute as (barely) unreachable jumped straight to the exact,
   fully-converged straight-line answer. So reachable frames sat ~1.5-
   1.7cm away from correct while their unreachable neighbor was exactly
   right, producing a real, one-frame-wide position discontinuity, not
   a rendering artifact -- a third, distinct kind of hard-threshold
   discontinuity from the two already documented above (TODO 3's
   contact-joint flip-flop, TODO 4's landed_source value jump), this
   time inside FABRIK's own convergence rather than solve_penetrations.
   Fixed by raising `fabrik_chain`'s defaults from `tol=1e-4,
   max_iterations=10` to `tol=1e-6, max_iterations=5000`. Verified via
   the same diagnostic: rerunning the same reachable-frame inputs with a
   much larger iteration budget converges to within ~1mm of the
   neighboring unreachable frame's exact value (vs. the original
   ~1.7cm gap), consistent with genuine (imperceptible) motion rather
   than noise -- and increasing either default further doesn't change
   the result, confirming it's no longer iteration-starved. Cost: a
   real but modest runtime increase (~11.9s -> ~14.0s, single-character
   full fabrik.py run, Praying->Ortiz), since only the rare near-fully-
   extended frame/chain pairs actually approach the new cap; judged
   acceptable for this offline/batch pipeline. Verified broadly across
   all 8 current `fbx/motion/` x {Ortiz,Kaya} combos (adapted the
   existing landed_source-blend scan script): 0 NaN/Inf, 0 jumps >2.5cm
   at a hard-flag transition for Praying/Stand/Thinking (the reported
   case's own combo included); bond-length residuals unchanged from
   their already-documented Spine2->Arm-edge range. PushUp still shows
   several such jumps, but these are the already-documented, NOT-fixed
   "many simultaneous landed joints destabilize contact selection"
   caveat from TODO 4's own follow-up (contact itself changes almost
   every frame there, independent of this fix) -- not a regression from
   this change. Regenerated all 8 `out/<Motion>_Ybot-to-{Ortiz,Kaya}/`
   combos (`1_motion_copy` through `compare_all`) in place.
   Follow-up (user: "3단계에서 나타나는 지터링을 해결할 방법을 탐색해봐" --
   explore ways to fix jitter that first appears at the fabrik stage
   (3_fabrik, which internally also runs solve_penetrations), worst on
   PushUp; propose a method, experiment, confirm a large reduction).
   Root-caused, via a frame-by-frame diagnostic dumping solve_
   penetrations' own `hard_joints` set alongside apply_fabrik's raw
   output on PushUp-Ybot -> Ortiz's opening frames (1-12): the earlier
   "contact itself changes almost every frame there" explanation (TODO 4
   follow-up, PushUp's known caveat) turned out to be imprecise --
   `contact` (sticky_contact_joint) stays perfectly stable at
   "RightForeArm" the whole time. The real mechanism is different and
   more specific: as the body lifts off the ground over ~6 frames, one
   or two joints at a time (LeftLeg+RightLeg together, then RightUpLeg,
   then LeftUpLeg+Spine2, then Spine1, ...) drop out of `hard_joints`,
   each transition flipping apply_fabrik's chain-splitting for that
   joint from "exact anchor, chain splits here" to "free interior point
   of a longer chain" -- and a free interior joint of a 3+-bone chain
   reaching a target has no *unique* FABRIK solution to begin with (a
   classic "elbow/knee" ambiguity: the chain can bend to either side of
   the root-target axis and still satisfy every bond length exactly),
   so nothing stops it landing in a different, similarly bond-length-
   valid configuration each frame even when the underlying motion is
   smooth. Confirmed directly: RightUpLeg's raw apply_fabrik output
   jumped several cm between two consecutive frames whose `hard_joints`
   set was *identical* (frames 7->8), ruling out topology-flip alone as
   the sole cause and pointing squarely at this per-frame independent-
   solve non-uniqueness for free joints.

   Three approaches were prototyped and measured (jaggedness = mean
   |second-difference| of world-space joint position, the project's
   established jitter metric throughout; all measured on PushUp-Ybot ->
   Ortiz's worst region unless noted):
   (a) **Hard-transition rotation blending** (shipped, see
   `FabrikHardTransitionSmoother` in motion.py): when a frame's
   `hard_joints` differs from the last-settled-on reference set, blend
   each affected bone's rotation (quaternion slerp, NOT a raw position
   lerp -- lerping two independently bond-length-exact skeletons is not
   itself bond-length exact, since bone length is a nonlinear function
   of endpoint positions; a slerp between two valid rotations is always
   itself a valid rotation, so FK from it preserves every bone's own
   rest length exactly regardless of blend weight) between the old and
   new topology's resolved result, ramped by a cosine ease over a
   5-frame window, always retargeting toward the *latest* observed
   hard_joints so a busy multi-transition stretch (exactly PushUp's
   case) blends smoothly against the original pre-streak topology
   throughout rather than snapping to (or restarting the ramp at) each
   intermediate sub-transition -- both tried first and found to
   reintroduce steps of their own. Result: 5-58% jaggedness reduction
   across PushUp's affected joints (largest on RightLeg/LeftLeg/
   LeftFoot/LeftToeBase/Neck; smaller, ~5-15%, on Hips/UpLeg/Spine,
   which sit closest to the root and inherit the least benefit from
   smoothing a *child* topology's own transition) -- real but not
   uniformly large. Bond-length error and every other tested motion
   (Praying/Stand/Thinking x Ortiz/Kaya) came back numerically
   *identical* (matching to sub-micrometer resolved positions) to the
   unblended baseline, since those motions rarely have more than one
   joint's hard-status changing at a time, so the window opens and
   fully closes again before a second transition can even occur -- a
   strict improvement with no observed downside anywhere tested.
   (b) **FABRIK warm-starting** (shipped as an opt-in `fabrik_warm_start`
   parameter / `--fabrik-warm-start` CLI flag, NOT a default -- see
   `apply_fabrik`'s own docstring): seed each frame's *free*-joint
   shape prior from the previous frame's own resolved output instead of
   that frame's raw desired_positions, biasing an underdetermined
   joint's "elbow" toward temporal continuity. A first attempt
   seeded *every* joint (including hard/root anchors) from the previous
   frame, which is a real bug, not just ineffective: fabrik_chain always
   takes a segment's chain[0] verbatim as a fixed anchor and never
   reassigns it, so warm-starting a hard/root joint permanently sticks
   that whole segment to a stale prior-frame position for the rest of
   the call. Fixed to only override joints *not* in `hard_joints`.
   Alone, gives a similar, unremarkable improvement to (a). Combined
   with (a) (both applied together): 30-58% reduction on PushUp's
   previously-worst joints (RightLeg/LeftLeg/LeftFoot/LeftToeBase/Neck),
   a real, large win there -- but measured to make jitter *worse* on
   ordinary, previously-clean motions with fast single-limb movement
   (Praying-Ybot -> Ortiz: LeftHandMiddle3 jaggedness +40%, LeftHand
   maxstep 7.5cm -> 20.4cm, a ~3x regression), since biasing a free
   joint toward the *previous* frame's elbow actively fights against
   genuinely fast, large frame-to-frame motion instead of just damping
   noise. Confirmed NOT safe as an unconditional default; kept as an
   opt-in flag, intended only for motions like PushUp with many
   simultaneous hard/free joint transitions.
   (c) **Per-bone rotation Gaussian smoothing** (not shipped, no code
   added): run the existing pipeline unmodified, then Gaussian-smooth
   each bone's own *local* rotation quaternion sequence independently
   (component-wise weighted average + renormalize, sigma=2 frames,
   mirroring `_apply_lowpass_dz`'s already-proven technique for the dz
   signal) and re-pose from the smoothed quaternions. Bond-length exact
   by construction (same reasoning as (a)), but rejected: because FK
   composes a chain of independently-smoothed rotations, smoothing a
   *parent* bone (e.g. Hips) shifts every descendant's own effective
   position regardless of whether that descendant's own rotation was
   independently smoothed too, and the two effects don't cancel --
   measured to *spread* jitter onto joints that were previously clean
   (hands, forearms, previously ~0.3-1.0cm jaggedness, rose to a
   uniform ~1.6-1.9cm nearly everywhere) rather than concentrating the
   reduction where it was needed, a net regression overall.

   Shipped: (a) unconditionally (`FabrikHardTransitionSmoother`, applied
   inside `apply_fabrik`/`apply_fabrik_to_armature`'s callers --
   `build_fabrik_scene` and, at its first/FABRIK-seeding
   `apply_fabrik_to_armature` call only, `build_semantic_optimized_
   scene`; NOT applied to that function's *second*, post-optimize_frame/
   regularize_chain call, since replicating the blend there would
   require re-running the whole optimizer a second time per blend-window
   frame under the old topology too, judged unnecessary given the first
   call already seeds a less-discontinuous starting point). (b) as the
   opt-in `fabrik_warm_start` parameter / `--fabrik-warm-start` CLI flag
   on `fabrik.py`/`optimize.py`/`compare_all.py`, off by default. (c)
   was not implemented (rejected at the prototyping stage).

   Per the user's explicit choice ("두 방법 다 해봐" -- use both: the safe
   one everywhere, the stronger one where it actually helps): regenerated
   all 8 `out/<Motion>_Ybot-to-{Ortiz,Kaya}/` combos (`1_motion_copy`
   through `compare_all`) with (a) as the new unconditional default, then
   regenerated `out/PushUp_Ybot-to-{Ortiz,Kaya}/` a second time with
   `--fabrik-warm-start` additionally enabled (combining (a)+(b)) since
   PushUp is exactly the motion this combination was measured to help
   substantially with no other motion sharing its many-simultaneous-
   transition profile. Verified 0 NaN/Inf and bond-length residuals
   unchanged from their already-documented Spine2->Arm-edge range across
   all 8 regenerated combos (both the (a)-only default and PushUp's
   (a)+(b) combination) -- expected, since neither the rotation-slerp
   blend nor warm-starting touch the underlying rigid-length FK math.
   PushUp's own already-documented "many simultaneous landed joints
   destabilize contact selection" caveat (TODO 4 follow-up) is now
   understood more precisely as the *free-joint elbow non-uniqueness*
   mechanism described above, not literally contact re-picking (contact
   identity was directly confirmed stable throughout) -- both (a) and
   (a)+(b) reduce but do not eliminate it; a residual limitation, same
   as documented at TODO 4.
   Follow-up (user, after being shown the (a) jaggedness numbers above:
   "잠깐, ortiz 기준으로 spine2들, spine1, spine, hips가 가장 많이 튀는데
   잘못되고있는 거 아냐?" -- pointed out that Hips/Spine/Spine1/Spine2
   were still among the *worst*-jittering joints even after (a), and
   asked whether that meant something else was actually broken).
   Confirmed yes, via a frame-by-frame diagnostic on the exact case: on
   PushUp-Ybot -> Ortiz, Hips's own `solve_penetrations` offset jumped
   +12.6cm -> -1.3cm in a single frame (frame 6->7) -- a genuine, large
   bug, unrelated to (a) (which only affects apply_fabrik's chain-
   splitting, downstream of this).

   Root-caused: Hips is genuinely `landed_source` (below GROUND_EPSILON)
   for several consecutive frames here, so its own correction blends
   between its exact formula and the ordinary geodesic-propagated "soft"
   value (`_landed_blend_weight`, from TODO 4's own earlier follow-up)
   -- but Hips's soft value is dominated by geodesically distant,
   unrelated anchors (hands/feet, the only other currently-landed
   joints during a push-up), sitting ~18.6cm away from Hips's own exact
   value. As Hips's source height moves through `_landed_blend_weight`'s
   narrow 2cm band (an entirely ordinary ~1cm/frame push-up motion), the
   blend weight swings across nearly its full range in one frame,
   multiplied by that large gap into a large jump -- nothing
   discontinuous physically, just an assumption (`_landed_blend_weight`'s
   2cm band was tuned against a knee/ankle case where the exact and soft
   values happen to sit close together near the boundary) that doesn't
   hold for Hips here. A second, related jump immediately follows: the
   very next frame, Hips's source height crosses *out* of
   `landed_source` entirely, losing the `if j in landed_source: continue`
   protection in the `penetrating_hard` loop and getting suddenly
   exposed to that criterion's own exact formula (`-target_heights[j]`)
   -- which has no reason to be close to the propagated value at *this*
   boundary (unlike at its own target_heights==0 boundary, where TODO 4's
   earlier max()-based fix already guarantees continuity): Hips sits
   deeply "underground" relative to the rigid world-place shift
   (calibrated to `contact`, a different joint entirely) for reasons
   unrelated to whether it just left landed_source.

   Two fixes were tried and reverted before the one that shipped -- both
   *stateless* (widening `_landed_blend_weight`'s own band, and fading
   `penetrating_hard`'s exposure in over a margin past the boundary,
   both scaled by each joint's own exact-vs-soft/propagated gap so a
   large gap like Hips's got a wide transition while a small-gap case
   stayed narrow). Both genuinely fixed Hips (13.9cm -> ~2cm-scale
   jumps) but broke a *different* joint on the same animation: LeftFoot
   sits at a stable, deeply-landed ~3cm height for the whole clip but
   happens to *also* have a large exact-vs-soft gap purely from its own
   geodesic neighbors -- with no memory of how fast height is actually
   changing, a stateless "widen when gap is large" rule can't
   distinguish Hips's rapid transient from LeftFoot's stable-but-
   coincidentally-large-gap case, and widened LeftFoot's treatment just
   as much, diluting its already-solid exact correction almost entirely
   toward an unrelated soft value -- measured: a *new* ~20cm single-
   frame jump appearing where there hadn't been one, 2-4x worse overall
   jaggedness than the unfixed baseline. Both reverted once found.

   Fixed instead with a stateful fix that sidesteps the stateless/
   stateful distinction entirely: `solve_penetrations` gained an opt-in
   `previous_offsets` parameter (typically the previous frame's own
   returned offsets dict, threaded through each `build_*_scene`
   function's per-frame loop, mirroring how `prev_resolved` is already
   threaded for `fabrik_warm_start`) that rate-limits every joint's
   offset against its own value a moment ago, capping the per-frame
   change to `MAX_OFFSET_STEP` (3cm) regardless of *which* internal
   mechanism produced a jump -- since it doesn't matter why a value
   jumped, only whether the *net* per-frame change is larger than any
   genuine motion in this pipeline has been measured to need. A stable
   joint's own frame-to-frame delta is already small (LeftFoot: well
   under 1cm on every motion tested) regardless of how it got that
   value, so the cap never engages for it at all; a genuine large jump
   (Hips's case) gets capped and its correction spread over the few
   frames it takes to catch up -- the same "spread, not eliminate"
   approach as every other jitter fix in this project.

   Verified on the exact reported case (PushUp-Ybot -> Ortiz, measured
   together with (a), both active by default): jaggedness dropped on
   *every* one of the 22 tracked joints simultaneously vs. the fully-
   unfixed baseline -- Hips 1.70cm -> 0.57cm (-67%), RightLeg 2.62cm ->
   0.69cm (-74%), LeftLeg 2.41cm -> 0.61cm (-75%), LeftFoot 0.79cm ->
   0.21cm (-73%), LeftToeBase 0.49cm -> 0.10cm (-79%), RightUpLeg 2.26cm
   -> 0.70cm (-69%), LeftUpLeg 2.04cm -> 0.62cm (-70%), Spine 2.31cm ->
   0.78cm (-66%), down to LeftHand/LeftHandMiddle3 (both exactly
   unchanged, 0.48cm and 0.29cm respectively -- far enough from this
   frame's actual spikes that the rate limiter never engages for them
   either way). Unlike the two reverted stateless attempts (which fixed
   one joint at another's expense), this fix helped every affected
   joint at once with none measured worse. Also verified numerically
   *identical* to the pre-this-fix baseline on every other tested motion
   (Praying/Stand/Thinking x Ortiz/Kaya) -- confirming the rate
   limiter's cap genuinely never engages there, not just that its effect
   happens to be small. Scanned all 8 current combos: 0 NaN/Inf, bond-
   length residuals unchanged from their already-documented Spine2->
   Arm-edge range (this only changes solve_penetrations' own pre-FABRIK
   offsets, not any bone-length math). Regenerated all 8 `out/
   <Motion>_Ybot-to-{Ortiz,Kaya}/` combos (`1_motion_copy` through
   `compare_all`) in place, then regenerated `out/PushUp_Ybot-to-
   {Ortiz,Kaya}/` a second time with `--fabrik-warm-start` again added
   on top (matching the prior follow-up's combined-mode choice for
   PushUp specifically), so PushUp's shipped output benefits from all
   three fixes ((a), (b), and this one) at once.
6. [done] Implement Semantic-Aware Objective and heuristic optimization,
   Regularization, Reconstructing Rotations. Citation fix: this is
   paper.pdf Sections 3.2/3.4/3.4.3/3.5, with the actual pseudocode in
   paper-sup.pdf Sections 7-9 ("Heuristic Optimization" is paper-sup.pdf's
   own Section 8, not paper.pdf's -- paper.pdf tops out at Section 4
   "Experiments and Results" and has no Section 8 of its own; the
   original TODO wording conflated the two PDFs' section numbering).
   Added `src/spheres/semantic.py` (pure numpy, no bpy, so it's
   independently testable) + `build_semantic_optimized_scene` in
   `src/spheres/motion.py` + `optimize.py`, layered on top of TODO 5's
   FABRIK-solved "Good Initialization" (paper.pdf Fig. 4's preprocessing
   pipeline, which is exactly TODO 2-5). Per frame: TODO 5's identical
   motion-copy + world-placement + penetration-solving + FABRIK pipeline
   runs first; that result seeds Section 3.4's iterative loop, which
   minimizes the semantic-aware objective (Eq. 6: keep every pair of
   spheres' relative spatial offset consistent with the source's own,
   preserving contacts/mitigating self-penetration) by repeating four
   steps -- (i) estimate each sphere's expected offset directly from the
   current semantic loss (Eq. 11: v_i = L_i), (ii) map sphere offsets to
   a consensus offset per joint (Eq. 9-10), (iii) move joints via the
   heuristic, bone-length-exact K-link update (paper-sup.pdf Section 8.1,
   Algorithm 1/2), restricted to limb joints only per Section 3.4.2 ("we
   restrict this algorithm to limb joints, leaving the torso adjustments
   to preprocessing"), (iv) map the *actual* resulting joint deltas back
   to sphere offsets (Eq. 7) for the next iteration -- then a final
   regularization pass (Section 8.2, Algorithm 3) nudges each limb
   chain's interior joints' "twist" back towards the pre-optimization
   (FABRIK) pose, before reconstructing rotations by reusing TODO 5's
   `apply_fabrik_to_armature` (a minimal-twist swing-to-target
   reconstruction -- already the same idea as paper.pdf Eq. 16, so no
   separate implementation was needed here).

   Several spots in paper-sup.pdf's OCR'd equations/pseudocode were
   garbled or, on close reading, actually self-inconsistent; each is
   documented at its point of use in `semantic.py` rather than silently
   guessed at (same practice as TODO 4/5's own ambiguity notes):
   (a) Algorithm 1's 3-link end-effector step reads `p3 = ||s2||*d+p2`,
   using the wrong bone length (should be `s3`, the p2-p3 bond, matching
   the unambiguous analogous line in Algorithm 2) -- almost certainly an
   OCR digit swap; implemented using the correct bond length everywhere
   via each joint's own rest edge length (`rest_edge_lengths`), sidestepping
   the paper's `s_j` subscript notation entirely.
   (b) Algorithm 1/2's Heron's-formula step literally sets `r` (labelled
   "the radius") to the *area* term alone (`sqrt(S(S-a)(S-b)(S-c))`) and
   then uses it as a length in `sqrt(len^2 - r^2)` -- dimensionally
   impossible (area != length). Implemented using the standard
   `height = 2*Area/a` correction, the only reading consistent with both
   the header comment and the next line's dimensions (`_heron_project`).
   (c) Algorithm 2's "third joint" step is only given for a single
   intermediate joint (K=4 has exactly one); generalized to chains of
   any length per the paper's own suggestion ("This algorithm can be
   generalized to update linkages with more joints... treating the
   segment as a 3-link with preceding bones straightened"), applied to
   our actual 5-joint limb chains (root + 4, matching TODO 5's own
   `apply_fabrik` chains) via a loop over intermediate joints from the
   end-effector's neighbor down to the second joint (`update_chain`).
   (d) Eq. 21 (distance weight w^dist)'s second ("non-linear near
   contact") term algebraically collapses to <= 0 everywhere once the
   paper's own w_min=0 is substituted in, making it a permanent no-op
   against the first term's max() -- contradicts the surrounding prose
   ("increases non-linearly as spheres are close to contact"), so almost
   certainly another garbled fraction. Implemented using just the first
   (linear, clamped) term, which alone satisfies all three of the
   paper's own stated design principles (`distance_weight`).
   (e) Eq. 10's own G_p(j)/G_c(j) naming is genuinely confusing (G_p(j),
   "parent spheres", is defined as spheres whose *child* joint is j) but
   turned out to be internally consistent with Eq. 9's boundary
   conditions once worked through carefully -- not a bug, just
   confusing; spelled out in role terms instead in
   `sphere_offsets_to_joint_offsets`'s docstring to avoid re-confusing a
   future reader.
   (f) Regularization (Algorithm 3) is only specified for one isolated
   3-link; applied here to every interior joint of each 4-bone limb
   chain independently (not chained sequentially off each other's
   freshly-regularized neighbors), which can leave a tiny sub-Heron-
   correction-scale bond-length residual exactly at the joint between
   two independently-regularized interior joints -- not otherwise
   corrected (`regularize_chain`'s docstring).
   (g) Iteration count: the paper doesn't give one single fixed default
   (Fig. 8 sweeps 10-50 for its convergence experiment); `optimize.py`
   defaults to 10, exposed via `--iterations`.

   Verified (`check_update_chain.py`, isolated, not committed -- same
   throwaway-test pattern used to catch TODO 5's FABRIK bug): bond
   lengths preserved exactly for both a directly-reachable target and a
   target that forces the Heron's-formula "invalid" fallback; the root
   stays fixed; a trivially-reachable end-effector target is hit exactly.
   Also verified the semantic loss (Eq. 5) genuinely decreases and
   converges when spheres are moved freely with no joint/bone-length
   constraints (0.30 -> 0.006 over 15 iterations on Lewis's bind pose vs.
   YBot's) -- confirming the objective itself is sound -- and separately
   that the *actual* constrained per-frame loop (through update_chain)
   still decreases loss (0.285 -> ~0.259, plateauing after ~4 iterations)
   while keeping bond lengths exactly preserved throughout, on a sampled
   mid-animation (kneeling) frame of Lewis.

   Ran on Lewis/Ortiz -> `out/6_optimize_Praying_{Lewis,Ortiz}.blend` (10
   iterations/frame, also including the same YBot +1.5m-X reference as
   TODO 3-5). Verified no NaN/Inf across sampled frames; bone-length
   drift from each character's own frame-1 rest length stays <= 1.7cm
   (Lewis) / 2.7cm (Ortiz), both at the already-documented Spine2->Arm
   edge (TODO 5's known clavicle-less limitation), not a new one.

   One real, expected regression found and *not* fixed (out of TODO 6's
   stated scope): mean ground clearance got worse than TODO 5's FABRIK
   output (TODO 5: -0.94cm/-1.01cm mean for Lewis/Ortiz; here: -3.7cm
   mean for Lewis, worst-case -6cm/-9cm for Lewis/Ortiz) -- because
   Section 3.4's semantic-aware optimization has no awareness of the
   ground plane at all, only of relative sphere-to-sphere geometry, so
   it can partially undo some of TODO 4/5's ground-contact corrections
   while pulling limb joints towards semantic consistency instead. The
   paper's own fix for this is Section 3.6 ("Interaction Control" --
   ground-avoidance/footstep/weapon-hit-point constraints folded into
   the *same* iterative solve as additional per-sphere/joint offset
   terms, Eq. 18-21) -- not implemented, since CLAUDE.md's TODO 6 wording
   only ever named Semantic-Aware Objective/heuristic optimization/
   Regularization/Reconstructing Rotations, not Interaction Control.

   Follow-up (user report: during the initial standing frames of every
   motion, the toe joint sinks well below the ground and tilts sharply
   downward compared to both the source and TODO 5's own FABRIK output,
   with the ankle also dropping slightly). Root-caused as a more severe,
   more visible instance of the ground-clearance regression noted just
   above, not a separate bug: `optimize_frame` and `regularize_chain`
   are *both* completely blind to `solve_penetrations`'s `hard_joints`
   (the joints TODO 4/5 already pinned to an *exact* ground/contact
   height) -- every iteration, `update_chain`'s end-effector step
   happily rotates a grounded toe away from that exact height purely to
   satisfy sphere-to-sphere consistency with neighboring spheres (mainly
   its own immediate limb neighbors -- for a standing pose, the opposite
   foot/hand is usually just outside Eq. 21's D_MAX=0.30m cutoff, so it's
   not cross-body contact but the *same*-limb Foot<->ToeBase pair driving
   this), and `regularize_chain`'s twist correction then perturbs it
   *again* afterward (it treats the ankle as chain[len-2], an "interior"
   joint of the 5-joint leg chain, even though `update_chain`'s own
   default sweep already treats that same joint as chain-external and
   leaves it alone) -- confirmed via an isolated instrumented rerun of
   `optimize_frame` (frame 1, StandUp -> Ortiz): with no fix, LeftToeBase
   sinks monotonically from FABRIK's z=6.45cm to z=3.70cm over 10
   iterations (not oscillation/noise -- the per-iteration desired offset
   converges smoothly to a nonzero steady vector, not to zero, so it's a
   real, non-transient bias, not a rounding artifact).

   Fixed in `semantic.py`: `optimize_frame` and `regularize_chain` both
   gained a `hard_joints` parameter (threaded through from
   `motion.build_semantic_optimized_scene`, which already had this set
   on hand from its own `solve_penetrations` call). `optimize_frame`
   zeroes a hard joint's own desired offset exactly like it already does
   for torso joints -- proven to be an exact pin, not just an
   approximate one: with a zero offset, `update_chain`'s end-effector
   step re-derives its "target" from the joint's own *current* (already
   bond-length-correct) position, which collapses the normalize-and-
   reproject math to a numerical no-op. `regularize_chain` simply skips
   any interior joint that's in `hard_joints` instead of twist-correcting
   it. (Only fixes the default tip-to-root sweep -- `alternate_sweep`'s
   reverse pass can still drag a hard joint via whichever un-pinned
   neighbor was resolved immediately before it earlier in the same pass;
   left unaddressed, since the user separately flagged alternate_sweep
   itself as not behaving correctly and asked for it to be set aside.)

   Verified on the exact reported scenario and more broadly: the
   isolated `optimize_frame`+`regularize_chain` rerun (frame 1, StandUp
   -> Ortiz) now leaves every one of LeftToeBase/LeftFoot/RightToeBase/
   RightFoot at *exactly* its FABRIK z (matching to the last printed
   digit, both right after the optimization loop and after
   regularization) instead of drifting. Full-pipeline regeneration
   (`optimize.py`, standing frames 1-10, Praying -> Ortiz): per-sphere
   ground clearance went from LeftToeBase -8.0cm/RightToeBase -8.1cm/
   LeftFoot -4.1cm/RightFoot -3.9cm (old, semantic-optimization-induced)
   to -2.3cm/-2.3cm/-2.7cm/-2.7cm (new) -- and cross-checked those new
   numbers directly against `3_fabrik.blend`'s own standing-frame
   clearance for the same pair (-2.3cm/-2.3cm/-2.6cm/-2.7cm): they now
   match to within a millimeter, confirming the fix makes semantic
   optimization fully *defer* to FABRIK's ground placement on grounded
   joints rather than merely reducing its own damage to it -- the
   residual ~2-3cm is TODO 5's own separate, already-documented FABRIK-
   level residual, not something this fix left behind. Worst-case
   clearance across the *entire* animation (not just the standing
   frames) also improved substantially even though the general
   ground-plane-blindness regression noted above is still only
   partially addressed (only exactly-hard joints are protected, not the
   softer general case): Praying/Ortiz -9.77cm -> -3.08cm, StandUp/Ortiz
   -11.33cm -> -4.28cm. Bond-length preservation and NaN/Inf were
   rechecked on the regenerated files and are unaffected (max bond
   length error ~1-4 micrometers; 0 NaN/Inf across the full animation of
   both regenerated pairs) -- expected, since pinning a joint's offset
   to zero doesn't touch update_chain's underlying bond-length math.
   Regenerated all 6 pairs' `out/<Motion>_<Rig>-to-{Ortiz,Kaya}/
   4_optimize.blend` and `compare_all.blend` in place.

   Follow-up (user report, Clap-Ybot motion: "손이 무릎에 거의 붙어있는
   프레임들에서 완전히 포즈가 무너져내리는데... 코드나 알고리즘 자체의
   문제는 없어?" -- on frames where a hand swings close to a knee, the
   whole pose collapses at the optimize stage even though FABRIK looks
   fine; is there an actual code/algorithm bug). Reproduced identically
   on two independently-sourced Clap-Ybot.fbx clips (the user swapped
   the file mid-investigation), always at each clip's own closest
   hand-to-knee frame. Root-caused as a genuine implementation bug in
   `apply_fabrik_to_armature` (motion.py), not a paper deviation and not
   a numerical/geometric breakdown -- confirmed via instrumentation that
   neither `_heron_project`'s degenerate-triangle fallback nor
   `update_chain`'s "unreachable" branch ever fired on the affected
   frames (0 hits both), so the K-link heuristic math itself stayed
   well-posed throughout. The actual two-stage mechanism: (1) Eq. 21's
   distance weighting legitimately (per the paper's own design, for
   self-penetration avoidance) pulls a knee's UpLeg hard toward a
   nearby hand once their source-motion gap drops under D_MAX -- this
   alone is intended behavior, not a bug, even when the resulting pull
   is large (measured up to a ~50-58 deg reorientation of the Hips->UpLeg
   bone on the closest frame of each clip); (2) `apply_fabrik_to_armature`
   already weights Hips's multiple children (Spine/LeftUpLeg/RightUpLeg)
   by whether each child's subtree contains an exactly-grounded joint
   (`_subtree_needs_exact_placement`, TODO 5's own follow-up fix) --
   this is correct and necessary right after FABRIK (see below), but the
   *same* flat 4x boost was also being applied at the *second*
   `apply_fabrik_to_armature` call in `build_semantic_optimized_scene`,
   which poses the armature from `final_positions` (the output of
   optimize_frame + regularize_chain). There, only the exactly-hard
   joints themselves are still pinned; an intermediate joint like UpLeg
   is a free variable the optimizer moved for reasons unrelated to
   keeping its grounded descendant correct, so trusting its now-large
   drift at 4x weight dragged the entire Spine/Spine1/Spine2/Neck/Head
   chain (Hips's low-weight, essentially-stationary sibling) through
   nearly the same angle -- measured up to ~29cm of pure torso
   distortion with no corresponding benefit to the leg's own accuracy
   (same "a single rotation can't cheaply honor one child's large
   reorientation without dragging a low-weight sibling almost as far"
   conclusion already documented for the symmetric-conflict case in
   `apply_fabrik_to_armature`'s own docstring, just reached from a
   different root cause here).

   Fix: `apply_fabrik_to_armature` gained a `damp_large_corrections`
   parameter. When True, a hard child's weight boost decays smoothly
   from the full 4x (below a ~20 deg rotation) down to no boost at all,
   i.e. equal 1.0 weight (at or above ~45 deg), instead of applying 4x
   unconditionally. Enabling this *unconditionally* (regardless of
   caller) was tried first and rejected: it also damped the FABRIK-stage
   reconstruction's own large, but entirely legitimate, corrections
   (e.g. StandUp-Ybot's sit-to-stand transition needs ~55-63 deg at
   Hips->UpLeg on the very first frames) -- there, `resolved_positions`
   comes straight from apply_fabrik's own FABRIK-chain solve, which is
   itself already obligated to chase the hard joints as closely as the
   chain topology allows, so a large angle reflects a deliberate, correct
   pose change rather than semantic drift; damping it there was measured
   to *increase* the grounded leg's own positional error by up to ~4.5cm
   with no offsetting benefit. So `damp_large_corrections` defaults to
   False (preserving the original flat-4x behavior exactly) and is only
   passed `True` at `build_semantic_optimized_scene`'s *final*
   reconstruction call (the one posing from `final_positions`) -- not at
   its own earlier, FABRIK-seeding call, nor at `build_fabrik_scene`'s.

   Verified: confirmed byte-for-byte identical behavior (to sub-percent
   floating point) at every `apply_fabrik_to_armature` call site that
   kept the default (`damp_large_corrections=False`) across all 8
   motion x character combos (Clap/Praying/StandUp/Taunt x Ortiz/Kaya),
   including the 3 combos independently found to have >20 deg first-call
   angles (Praying/Kaya, StandUp/Ortiz, StandUp/Kaya) -- i.e. `3_fabrik.
   blend` and earlier stages are provably unaffected by this fix, and
   were not regenerated. At the one call site that now damps: Clap's
   torso-vs-FABRIK-reference displacement (Spine/Spine1/Spine2/Neck/Head)
   dropped from up to 28.97cm (Ortiz) / 25.39cm (Kaya) to under
   1.96cm / 6.31cm across sampled frames, while grounded-joint ground
   clearance stayed within 0.2cm of the FABRIK reference (i.e. the fix
   doesn't just hide the distortion, it removes it without sacrificing
   the ground-contact accuracy the weighting exists to protect).
   Checked for regressions on every other combo at the same (damped)
   call site: no case got meaningfully worse, and StandUp's genuinely
   grounded hand (RightHandMiddle3, a small ~3.6-6.8 deg correction, well
   inside the full-trust range) landed within ~0.01cm of its previous,
   undamped behavior, confirming the angle-based cutoff separates the two
   cases cleanly. Bond-length preservation (sub-micrometer error, same
   as always -- weighting only affects the compromise rotation, not the
   underlying rigid-length reconstruction) and 0 NaN/Inf were rechecked
   across all sampled frames of all 8 combos. Regenerated `4_optimize.
   blend` and `compare_all.blend` for all 8 `out/<Motion>_<Rig>-to-
   {Ortiz,Kaya}/` combos in place; `3_fabrik.blend` and earlier stages
   were left untouched per the above.

   Follow-up (user report: semantic optimization visibly weaker than the
   paper's own demo -- e.g. Clap's two hand spheres, which nearly touch
   in the source, stay far apart through 3_fabrik and only partially
   close by 4_optimize; asked why, and whether the effect can be made
   stronger). Root-caused, quantitatively, to exactly the mechanism
   `update_chain`'s own docstring already flags but which had never been
   measured end-to-end: the default (`alternate_sweep=False`) tip-to-root
   sweep leaves each limb chain's *interior* joints (elbow/wrist,
   knee/ankle) permanently frozen every iteration for realistic poses --
   only the end-effector (fingertip/toe) and the joint nearest the torso
   (shoulder/hip) actually move, pivoting around otherwise-static points
   -- so a sphere whose motion depends on the forearm/palm actually
   translating (exactly the clap case) can only respond via the
   fingertip swinging around a fixed wrist, a much smaller range of
   motion than the paper's own demo implies. Measured directly (Clap-
   Ybot -> Ortiz, the frame where the source hands are closest): source
   gap 5.6cm, 3_fabrik (pre-optimize) 38.3cm, default 4_optimize 29.9cm
   (22% of the fabrik->source gap closed), `--alternate-sweep` 4_optimize
   10.7cm (85% closed) -- confirming `alternate_sweep` (already
   implemented per the paper's own suggested mitigation, "updating links
   backward and forward iteratively", but shipped off by default and
   labelled experimental) is the direct lever for this.

   Prototyped first in a separate `out_experiment_alternate_sweep/`
   folder (Clap-Ybot -> {Ortiz,Kaya} only, `motion.
   build_pipeline_comparison_scene` and `compare_all.py` both gained a
   passthrough `alternate_sweep` parameter/`--alternate-sweep` flag for
   this, mirroring optimize.py's own pre-existing flag) rather than
   touching `out/` directly, per this project's established practice of
   measuring an experimental variant before promoting it.

   A real-looking regression turned up during that verification and was
   initially flagged to the user as a blocker: averaged over the *whole*
   clip (not just the closest-approach frame), Kaya's mean hand-gap got
   *worse* with `--alternate-sweep` (17.9cm -> 27.6cm), with 178 of 196
   frames individually widening, some by >20cm, concentrated at frames
   where the source hands are far apart (not a clap moment) but
   3_fabrik happened to already have them close together. The user
   corrected this diagnosis: Kaya's motion-copied pose genuinely has the
   two hand spheres interpenetrating at those frames (a real artifact,
   not this fix's doing), and `--alternate-sweep` was actually *reducing*
   that penetration, which shows up as the raw center-to-center distance
   *increasing* -- the opposite of what the naive "smaller gap = better"
   metric used for verification assumed. Lesson: a plain unsigned
   sphere-center-distance metric can't distinguish "closing toward
   contact" from "un-penetrating toward correct non-contact geometry";
   it needs the surrounding pose context (or a signed/penetration-aware
   metric) to interpret, which this diagnostic didn't have. Not fixed
   here (no corrected metric was implemented) -- the promotion decision
   below was the user's own direct visual judgment call, not a
   re-verified automated one.

   One real, unaddressed caveat the user did flag and knowingly accepted
   for now ("일단" -- for now, proceed anyway): in Clap's opening frames,
   where a hand releases contact from a knee, the leg visibly gets
   dragged along with the departing hand, worst on Ortiz. Not
   root-caused or fixed -- likely related to `optimize_frame`'s own
   documented gap that `alternate_sweep`'s reverse pass doesn't fully
   respect `hard_joints` pinning (a hard-pinned joint can still be
   dragged via whichever un-pinned neighbor resolved immediately before
   it in the same reverse pass), but not confirmed as the exact
   mechanism -- left as a known limitation of `alternate_sweep`, same
   status as the reverse-sweep hard_joints gap already noted at
   `optimize_frame`'s own docstring.

   Per the user's explicit choice, promoted `alternate_sweep` to the
   setting used for every `out/` build going forward (not a hardcoded
   unconditional default in `optimize_frame`/`build_semantic_optimized_
   scene`/`build_pipeline_comparison_scene` -- it's still an opt-in
   parameter, default False, everywhere in `semantic.py`/`motion.py` --
   but every `out/` regeneration now explicitly passes `--alternate-
   sweep`). Regenerated `4_optimize.blend` and `compare_all.blend` in
   place for all 18 `out/<Motion>_Ybot-to-{Ortiz,Kaya,Peasant}/` combos
   (`1_motion_copy`/`2_world_place`/`3_fabrik` untouched, since
   alternate_sweep only affects the optimize stage); Clap's two combos
   reused the already-verified `out_experiment_alternate_sweep/` files
   directly rather than rebuilding. Verified across all 18: 0 NaN/Inf,
   bond-length drift <=0.0003cm (sub-micrometer, unchanged from every
   prior measurement -- alternate_sweep is still a pure rotation-based
   reconstruction), and Z ranges consistent with the already-documented
   few-cm penetration range from TODO 4/5 (nothing new introduced).

   Follow-up (user report: PushUp-Ortiz's ground-contact hand visibly
   sliding forward/backward every frame, "손이 contact 상태인데도 엄청
   앞뒤로 왔다갔다"). First hypothesis (source-side `landed_source`
   threshold noise, the same mechanism already documented for other
   jitter cases) was checked directly and *ruled out*: the source hand's
   own height was measured stable to within 0.01cm/frame across the
   whole clip, always >3cm below GROUND_EPSILON on both sides -- 0
   threshold crossings, not the cause here. Measured instead that
   RightHand's own jaggedness (mean |2nd difference|, this project's
   usual jitter metric) roughly *doubles* from 3_fabrik (x=0.154cm,
   y=0.173cm) to 4_optimize (x=0.327cm, y=0.316cm) -- confirming the
   optimize stage itself, not fabrik or solve_penetrations (which only
   ever corrects Z, not the reported front/back X/Y symptom), is where
   the extra jitter is introduced.

   Root-caused to exactly the gap `update_chain`'s own docstring had
   already flagged but never fixed: `optimize_frame` zeroes a hard
   joint's desired offset, which is an exact pin *for the default sweep*
   (its end-effector step re-derives the target from the joint's own
   current position when offset is zero, a true no-op) -- but
   `alternate_sweep`'s reverse pass computes `p[m] = p[m-1] +
   s*normalize(target[m]-p[m-1])`, i.e. relative to wherever the *parent*
   (p[m-1]) just moved this pass, not relative to the hard joint's own
   prior absolute position -- so a moving elbow/forearm still drags a
   zero-offset "pinned" hand along with it. Confirmed via an isolated
   synthetic-chain test (`check_hard_joint_reverse.py`-style, not
   committed): the naive reverse cascade moved a marked-hard joint
   5.4cm even with its own offset zeroed, purely from its own parent's
   movement.

   Fixed by giving `update_chain` its own `hard_joints` parameter
   (`optimize_frame` now threads its existing `frozen` set through):
   when the reverse sweep's chain contains a hard joint, split the chain
   at every hard joint (plus chain[0], always fixed by construction)
   into sub-chains, each solved with `motion.fabrik_chain` (already
   implemented, tested, and exactly built for "preserve every bond
   length, reach this target, anchor here") instead of the naive
   one-directional cascade -- a hard joint's own sub-chain target is its
   *current* position (an exact pin), and unlike a plain cascade,
   FABRIK actually satisfies both a fixed root and a fixed far end while
   preserving every bond length in between. Falls back to the original
   plain cascade when a chain has no hard joints at all (the common
   case), so unaffected motions see zero change. Side effect, judged
   correct rather than a regression: interior joints of a hard-bounded
   sub-chain (e.g. the elbow, once the hand downstream of it is pinned)
   no longer independently chase their own desired offset within that
   sub-chain -- only the sub-chain's own free end does -- since once the
   far end is fixed, an interior joint's own reachable positions are
   already constrained by the fixed bond lengths on both sides; letting
   it wander per its own separate desired offset would be geometrically
   inconsistent with keeping the hand actually still, not a lost
   capability.

   Verified via the synthetic-chain test first (hard joint now moves
   exactly 0.0m under the same case that previously moved it 5.4cm; all
   4 bond lengths in the test chain exact to float precision), then on
   the reported case: RightHand's own jaggedness dropped from
   x=0.327cm/y=0.316cm (before) to x=0.193cm/y=0.208cm (after) --
   much closer to 3_fabrik's own x=0.154cm/y=0.173cm baseline than to
   the old, roughly-doubled optimize-stage value -- and max single-frame
   |dx| dropped from 1.293cm to 0.990cm (now matching 3_fabrik's own max
   |dx|=0.990cm almost exactly). 0 NaN/Inf on the regenerated files.
   Regenerated `out/PushUp_Ybot-to-Ortiz/4_optimize.blend`,
   `compare_all.blend`, and `presentation.blend` in place -- scoped to
   this one reported combo only, not a full 21-combo regeneration (this
   is a real fix to shared code, so every other combo's optimize stage
   is technically affected too, but regenerating the rest wasn't
   separately requested).

   Follow-up (user: regenerate specific other combos with the fix --
   Stand-Ortiz, Taunt-Kaya, Clap-Kaya -- plus two GROUND_EPSILON
   experiments on PushUp-Ortiz, 1cm and 0cm). Regenerated `4_optimize.
   blend`/`compare_all.blend`/`presentation.blend` in place for
   `out/Stand_Ybot-to-Ortiz/`, `out/Taunt_Ybot-to-Kaya/`, and
   `out/Clap_Ybot-to-Kaya/` (the fix is already in shared code, so this
   is a plain rerun, no new logic). For PushUp-Ortiz, monkey-patched
   `motion.GROUND_EPSILON` (same pattern as the standalone `eps_h`
   sweep experiment referenced earlier at TODO 4 -- see
   `out_experiment_verify/build_pushup_solve_penetrations_eps_sweep.py`)
   to 0.01 and then 0.0, rebuilding the same 4-column presentation
   layout for each, saved as `out/PushUp_Ybot-to-Ortiz/presentation_
   eps1.blend` and `presentation_eps0.blend` (the earlier eps1 file,
   built before this session's hard_joints fix, was overwritten with a
   fresh, fix-included version rather than left stale). Verified all 8
   regenerated/new files (3 combos' compare_all+presentation, plus the
   2 eps variants): 0 NaN/Inf, sane Z ranges across all.

   Follow-up (user: "남은 애들도 다 돌려줘" -- regenerate the rest too).
   Regenerated `4_optimize.blend`/`compare_all.blend` for the remaining
   17 `out/<Motion>_Ybot-to-{Ortiz,Kaya,Peasant}/` combos (everything not
   already covered by the two follow-ups directly above), then rebuilt
   `presentation.blend` for all 21 combos (the earlier files, including
   the original 18's, predated this fix). Verified across all 21: 0
   NaN/Inf on both `compare_all.blend` and `presentation.blend`,
   bond-length drift <=0.0003cm (sub-micrometer, unaffected -- this fix
   only changes which position `update_chain`'s reverse sweep resolves a
   hard-bounded sub-chain to, not any bond-length math), sane Z ranges
   consistent with each combo's own already-documented range. Every
   `out/` combo's optimize stage now reflects the hard_joints reverse-
   sweep fix.
