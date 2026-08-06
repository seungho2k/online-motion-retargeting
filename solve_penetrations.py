"""TODO 4 (CLAUDE.md): solving penetrations (paper-sup.pdf Section 6.2),
layered on top of TODO 3's world placement.

After the single rigid world-placement shift (Section 6.1), this applies
an *additional* per-joint vertical correction: joints the source also has
grounded get re-matched to the source's height for them, and any joint
still penetrating the ground gets pushed back up to Z=0 -- propagated to
the rest of the body by geodesic-distance-weighted interpolation along
the skeleton, rather than only moving the exact joints that needed it.
This intentionally breaks bone-length rigidity (that's what FABRIK, TODO
5, is for -- not yet applied here), so some visible stretching/kinking at
this stage is expected, not a bug.

Usage:
    uv run python solve_penetrations.py fbx/motion/Praying-Ybot.fbx fbx/skin/YBot.fbx fbx/skin/Lewis.fbx -o out/solve_penetrations_Lewis.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    build_penetration_solved_scene,
    build_source_reference_spheres,
    import_additive,
    sphere_local_offsets,
)

SOURCE_X_OFFSET = 1.5  # meters, so the source reference doesn't overlap the retargeted target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_motion_fbx", help="Bones+animation-only FBX to copy rotations from")
    parser.add_argument("source_skin_fbx", help="Skinned FBX of the *same* rig as source_motion_fbx, used only to fit the source's own ground-height spheres")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default="out/solve_penetrations.blend")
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

    print("Retargeting + placing in world + solving penetrations, frame-by-frame ...")
    build_penetration_solved_scene(
        result,
        offsets,
        target_armature,
        source_armature,
        specs,
        source_result,
        source_offsets,
        specs,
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
