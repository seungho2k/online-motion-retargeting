"""TODO 3 (CLAUDE.md): determining world position (paper-sup.pdf Section
6.1), layered on top of TODO 2's motion copy.

After copying the source's per-bone rotations (Section 4), this places
the whole target rig in the world every frame: the horizontal (X, Y)
position is copied directly from the source's root, and the vertical (Z)
position is picked so the target's "contact joint" (the source's own
ground-contact joint, or its lowest joint if airborne) lands at the same
height the source has it at. A ground plane at Z=0 is included for visual
reference.

Ground height needs to be measured consistently for both characters (the
bottom of their fitted spheres, not bare joint positions -- see
CLAUDE.md TODO 3 for a bug this caused when skipped), so this also needs
a *skinned* version of the source rig purely to fit its own spheres from
-- source_skin_fbx, e.g. fbx/skin/YBot.fbx for the fbx/motion/*.fbx files
exported from the same character. Those same source spheres are then
also visualized directly (following the source's own un-retargeted
motion verbatim), offset +1.5m on X, alongside the retargeted target --
a side-by-side reference to compare the retargeted motion against.

Usage:
    uv run python world_place.py fbx/motion/Praying-Ybot.fbx fbx/skin/YBot.fbx fbx/skin/Lewis.fbx -o out/world_place_Lewis.blend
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
    import_additive,
    sphere_local_offsets,
)

SOURCE_X_OFFSET = 1.5  # meters, so the source reference doesn't overlap the retargeted target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_motion_fbx", help="Bones+animation-only FBX to copy rotations from")
    parser.add_argument("source_skin_fbx", help="Skinned FBX of the *same* rig as source_motion_fbx, used only to fit the source's own ground-height spheres")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default="out/world_place.blend")
    args = parser.parse_args(argv)

    specs = skeleton.build_sphere_specs()

    print(f"Fitting spheres on {args.source_skin_fbx} (source's own, for ground height) ...")
    source_fit_scene = load_fbx(args.source_skin_fbx)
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

    print(f"Loading {args.source_motion_fbx} (additive) ...")
    source_armature = import_additive(args.source_motion_fbx)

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
    )

    print(f"Adding source (YBot) reference spheres, offset +{SOURCE_X_OFFSET}m X ...")
    build_source_reference_spheres(
        source_result, source_offsets, source_armature, x_offset=SOURCE_X_OFFSET
    )

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
