"""TODO 6 (CLAUDE.md): semantic-aware optimization (paper.pdf Section
3.4) + regularization (Section 3.4.3), layered on top of TODO 5's
FABRIK-solved "Good Initialization" (fabrik.py).

Per frame: the exact same motion-copy + world-placement + penetration-
solving + FABRIK pipeline as fabrik.py runs first, then that result is
treated as the *initialization* for Section 3.4's iterative optimization
loop -- which minimizes the semantic-aware objective (Eq. 6: keep each
sphere's spatial relationship to every other sphere consistent with the
source's own, preserving contacts and mitigating self-penetration) via
the heuristic, rotation-free, bone-length-preserving K-link joint update
(paper-sup.pdf Section 8) -- before a final regularization pass
(Section 8.2) and posing the armature from the result.

Output defaults to out/<Motion>_<Rig>-to-<Character>/4_optimize.blend,
derived from the input filenames -- pass -o to override.

Usage:
    uv run python optimize.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/4_optimize.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    build_semantic_optimized_scene,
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
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/4_optimize.blend")
    parser.add_argument(
        "--iterations", type=int, default=10,
        help="Section 3.4 optimization iterations per frame (paper's Fig. 8 sweeps 10-50; not a single fixed default is given)",
    )
    parser.add_argument(
        "--alternate-sweep", action="store_true",
        help="Experimental, not from the paper: alternate update_chain's sweep direction every "
        "other iteration (reverse=True on odd iterations) so knee/ankle/elbow/wrist -- which the "
        "default tip-to-root sweep leaves permanently frozen for realistic poses -- actually "
        "respond to the semantic objective too. See semantic.update_chain's `reverse` docstring.",
    )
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
        help="Experimental, opt-in: see fabrik.py's own --fabrik-warm-start docs. Only pass "
             "this for motions like PushUp, not as a general default.",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/4_optimize.blend"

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

    print(f"Retargeting + placing in world + solving penetrations + FABRIK + semantic optimization ({args.iterations} iterations/frame), frame-by-frame ...")
    build_semantic_optimized_scene(
        result,
        offsets,
        target_armature,
        source_armature,
        specs,
        source_result,
        source_offsets,
        specs,
        num_iterations=args.iterations,
        alternate_sweep=args.alternate_sweep,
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
