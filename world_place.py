"""TODO 3 (CLAUDE.md): determining world position (paper-sup.pdf Section
6.1), layered on top of TODO 2's motion copy.

After copying the source's per-bone rotations (Section 4), this places
the whole target rig in the world every frame: the horizontal (X, Y)
position is copied directly from the source's root, and the vertical (Z)
position is picked so the target's "contact joint" (the source's own
ground-contact joint, or its lowest joint if airborne) lands at the same
height the source has it at.

Ground height needs to be measured consistently for both characters (the
bottom of their fitted spheres, not bare joint positions -- see
CLAUDE.md TODO 3 for a bug this caused when skipped), so source_fbx is
fit for its own spheres too, in addition to driving the animation. Those
source spheres (and now source_fbx's own mesh, since fbx/motion/*.fbx
carries its own skin) are then also visualized directly (following the
source's own un-retargeted motion verbatim), offset +1.5m on X, alongside
the retargeted target -- a side-by-side reference to compare the
retargeted motion against.

Output defaults to out/<Motion>_<Rig>-to-<Character>/2_world_place.blend,
derived from the input filenames -- pass -o to override.

Usage:
    uv run python world_place.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/2_world_place.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    build_source_reference_spheres,
    build_world_placed_scene,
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
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/2_world_place.blend")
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
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/2_world_place.blend"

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

    print("Retargeting + placing in world, frame-by-frame ...")
    build_world_placed_scene(
        result,
        offsets,
        target_armature,
        source_armature,
        specs,
        source_result=source_result,
        source_offsets=source_offsets,
        source_specs=specs,
        sticky=not args.fresh_contact,
        smooth=True if args.smooth_dz else None,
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
