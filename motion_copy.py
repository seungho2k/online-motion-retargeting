"""TODO 2 (CLAUDE.md): naive motion copy (paper-sup.pdf Section 4).

Copies per-bone local rotations from a source motion FBX onto a target
skin FBX's own skeleton (different bone lengths), so target joint
positions come from forward kinematics on the target's own rest offsets
(q^B = q^A, p^B = FK(q^A, S^B)) -- not a straight replay like
check_motion.py, since source and target here are different characters.
The target's fitted spheres and its skinned mesh both come along for the
ride (mesh hidden by default in the saved .blend -- toggle its eye icon
in Blender's outliner to compare against the spheres).

Output defaults to out/<Motion>_<Rig>-to-<Character>/1_motion_copy.blend,
derived from the input filenames -- pass -o to override.

Usage:
    uv run python motion_copy.py fbx/motion/Praying-Ybot.fbx fbx/skin/Ortiz.fbx
    # -> out/Praying_Ybot-to-Ortiz/1_motion_copy.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import (
    build_motion_copy_scene,
    character_name,
    import_additive,
    motion_and_source_name,
    sphere_local_offsets,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_motion_fbx", help="Skinned+animated FBX to copy rotations from (its own mesh is hidden -- not part of this comparison)")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default=None, help="Default: out/<Motion>_<Rig>-to-<Character>/1_motion_copy.blend")
    args = parser.parse_args(argv)

    if args.output is None:
        motion, rig = motion_and_source_name(args.source_motion_fbx)
        target = character_name(args.target_skin_fbx)
        args.output = f"out/{motion}_{rig}-to-{target}/1_motion_copy.blend"

    print(f"Fitting spheres on {args.target_skin_fbx} ...")
    fit_scene = load_fbx(args.target_skin_fbx)
    specs = skeleton.build_sphere_specs()
    result = fit_spheres(fit_scene, specs=specs)
    print(f"  fit {len(result.spheres)} spheres")
    offsets = sphere_local_offsets(fit_scene, result, specs)

    print(f"Loading {args.target_skin_fbx} (fresh scene, with mesh) ...")
    target_scene = load_fbx(args.target_skin_fbx)
    target_armature = target_scene.armature

    print(f"Loading {args.source_motion_fbx} (additive) ...")
    source_armature = import_additive(args.source_motion_fbx)

    print("Retargeting: copying rotations frame-by-frame, baking spheres ...")
    build_motion_copy_scene(result, offsets, target_armature, source_armature)

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
