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

Not part of the standard "run everything" pipeline: fabrik.py's own
build_fabrik_scene already runs this exact step internally as its own
starting point, so 3_fabrik.blend alone shows this stage's result too
(pre-FABRIK) implicitly -- run this script standalone only if you
specifically want to inspect the penetration-solved-but-not-yet-FABRIK'd
pose in isolation.

Output defaults to out/<Motion>_<Rig>-to-<Character>/3_solve_penetrations.blend
(sharing its numeric prefix with fabrik.py's 3_fabrik.blend -- both are
part of the same Section 6.2 "solving penetrations" step), derived from
the input filenames -- pass -o to override.

Usage:
    uv run python solve_penetrations.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/3_solve_penetrations.blend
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
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/3_solve_penetrations.blend")
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/3_solve_penetrations.blend"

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

    print(f"Adding source reference spheres + mesh, offset +{SOURCE_X_OFFSET}m X ...")
    build_source_reference_spheres(
        source_result, source_offsets, source_armature, x_offset=SOURCE_X_OFFSET
    )

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
