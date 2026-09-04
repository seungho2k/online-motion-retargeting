"""Every retargeting stage side by side in one file, for direct before/
after comparison -- in particular TODO 6's semantic optimization
(4_optimize) against its own FABRIK-solved input (3_fabrik), plus every
earlier stage (motion copy, world place) and the source reference, all
laid out along +X so nothing overlaps. solve_penetrations is left out as
its own column since fabrik.py's build_fabrik_scene already runs it
internally as FABRIK's own starting point -- a separate column would
just repeat 3_fabrik's own input.

Output defaults to out/<Motion>_<Rig>-to-<Character>/compare_all.blend,
derived from the input filenames -- pass -o to override.

Usage:
    uv run python compare_all.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/compare_all.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.motion import build_pipeline_comparison_scene, character_name, motion_and_source_name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_fbx", help="Skinned+animated FBX to copy motion from")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/compare_all.blend")
    parser.add_argument(
        "--iterations", type=int, default=10,
        help="Section 3.4 optimization iterations per frame, passed through to the 4_optimize stage",
    )
    parser.add_argument(
        "--stage-spacing", type=float, default=1.0,
        help="Meters between each stage's column along +X",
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
    parser.add_argument(
        "--alternate-sweep", action="store_true",
        help="Experimental, opt-in: see optimize.py's own --alternate-sweep docs. Only pass "
             "this for motions needing stronger semantic pull (e.g. Clap), not as a general "
             "default -- known gap around hard_joints (ground-pinned joints) during the reverse "
             "sweep, unverified for grounded motions.",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/compare_all.blend"

    specs = skeleton.build_sphere_specs()

    print("Building all stages side by side (source, motion copy, world place, fabrik, optimize) ...")
    build_pipeline_comparison_scene(
        args.source_fbx, args.target_skin_fbx, specs,
        num_iterations=args.iterations, stage_spacing=args.stage_spacing,
        sticky=not args.fresh_contact,
        smooth=True if args.smooth_dz else None,
        fabrik_warm_start=args.fabrik_warm_start,
        alternate_sweep=args.alternate_sweep,
    )

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
