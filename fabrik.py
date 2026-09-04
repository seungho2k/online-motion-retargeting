"""TODO 5 (CLAUDE.md): FABRIK (paper-sup.pdf, end of Section 6.2), layered
on top of TODO 4's penetration solving.

solve_penetrations.py's per-joint vertical corrections leave the skeleton
with inconsistent bone lengths (neighboring joints can get different
Z-deltas). This treats that corrected pose as a set of desired joint
positions and runs standard FABRIK (Aristidou & Lasenby 2011) per limb
chain -- spine first (anchored at Hips), then each limb anchored at its
own just-solved proximal joint -- to pull the skeleton back onto a
bone-length-consistent configuration that gets as close as possible to
those desired positions. Some deviation from the desired positions is
expected here (that's the whole point -- rigidity has to win somewhere);
Section 8's semantic-aware objective (TODO 6) is what actually optimizes
for staying close to them.

Output defaults to out/<Motion>_<Rig>-to-<Character>/3_fabrik.blend
(sharing its numeric prefix with solve_penetrations.py's
3_solve_penetrations.blend -- both are part of the same Section 6.2
"solving penetrations" step), derived from the input filenames -- pass
-o to override.

Usage:
    uv run python fabrik.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/3_fabrik.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    build_fabrik_scene,
    build_source_reference_spheres,
    character_name,
    import_additive,
    motion_and_source_name,
    sphere_local_offsets,
)

SOURCE_X_OFFSET = 1.5  # meters, so the source reference doesn't overlap the retargeted target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_fbx", help="Skinned+animated FBX to copy motion from (also fit for its own ground-height spheres, and shown as a reference)")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/3_fabrik.blend")
    parser.add_argument(
        "--fresh-contact", action="store_true",
        help="Experimental: use the paper's original per-frame fresh contact-joint pick "
             "(Eq. 11-15) instead of the sticky+lowpass default, for comparison.",
    )
    parser.add_argument(
        "--smooth-dz", action="store_true",
        help="Combine with --fresh-contact: keep fresh per-frame contact-joint identity but "
             "still Gaussian-smooth the resulting dz sequence, instead of leaving it fully "
             "unsmoothed like --fresh-contact alone.",
    )
    parser.add_argument(
        "--fabrik-warm-start", action="store_true",
        help="Experimental, opt-in: seed each frame's free-joint FABRIK shape prior from the "
             "previous frame's own result (see apply_fabrik's docstring). Combined with the "
             "always-on FabrikHardTransitionSmoother, substantially reduces stage-3 jitter on "
             "motions with many simultaneous hard/free joint transitions (PushUp) -- but "
             "measured to make jitter WORSE on ordinary motions with fast single-limb movement "
             "(Praying). Only pass this for motions like PushUp, not as a general default.",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/3_fabrik.blend"

    specs = skeleton.build_sphere_specs()

    print(f"Fitting spheres on {args.source_fbx} (source's own, for ground height) ...")
    source_fit_scene = load_fbx(args.source_fbx)
    source_result = fit_spheres(source_fit_scene, specs=specs)
    source_offsets = sphere_local_offsets(source_fit_scene, source_result, specs)

    print(f"Fitting spheres on {args.target_skin_fbx} ...")
    fit_scene = load_fbx(args.target_skin_fbx)
    result = fit_spheres(fit_scene, specs=specs)
    print(f"  fit {len(result.spheres)} spheres")
    offsets = sphere_local_offsets(fit_scene, result, specs)

    print(f"Loading {args.target_skin_fbx} (fresh scene, with mesh) ...")
    target_scene = load_fbx(args.target_skin_fbx)
    target_armature = target_scene.armature

    print(f"Loading {args.source_fbx} (additive, mesh hidden by default) ...")
    source_armature = import_additive(args.source_fbx)

    print("Retargeting + placing in world + solving penetrations + FABRIK, frame-by-frame ...")
    build_fabrik_scene(
        result,
        offsets,
        target_armature,
        source_armature,
        specs,
        source_result,
        source_offsets,
        specs,
        sticky=not args.fresh_contact,
        smooth=True if args.smooth_dz else None,
        fabrik_warm_start=args.fabrik_warm_start,
    )

    print(f"Adding source reference spheres + mesh, offset +{SOURCE_X_OFFSET}m X ...")
    build_source_reference_spheres(
        source_result, source_offsets, source_armature, x_offset=SOURCE_X_OFFSET
    )

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
