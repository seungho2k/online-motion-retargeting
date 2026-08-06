"""TODO 1 (CLAUDE.md): fit spheres on a skin FBX's bind pose, then rigidly
attach each sphere to its defining bone and play a separate motion-only
FBX's animation, to check the spheres stick to the body correctly.

Usage:
    uv run python check_motion.py fbx/skin/YBot.fbx fbx/motion/Praying-Ybot.fbx -o out/motion_check_YBot.blend
"""

import argparse
import sys

from spheres import skeleton
from spheres.blender_export import save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.motion import build_animated_spheres, load_motion_armature, sphere_local_offsets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skin_fbx", help="Skinned mesh FBX to fit spheres on (bind pose)")
    parser.add_argument("motion_fbx", help="Bones+animation-only FBX to play back")
    parser.add_argument("-o", "--output", default="out/motion_check_YBot.blend")
    args = parser.parse_args(argv)

    print(f"Loading {args.skin_fbx} ...")
    scene = load_fbx(args.skin_fbx)
    specs = skeleton.build_sphere_specs()
    result = fit_spheres(scene, specs=specs)
    print(f"Fit {len(result.spheres)} spheres.")

    offsets = sphere_local_offsets(scene, result, specs)

    print(f"Loading {args.motion_fbx} ...")
    armature = load_motion_armature(args.motion_fbx)
    print(f"  armature: {armature.name}")

    print("Baking per-frame sphere keyframes ...")
    build_animated_spheres(result, offsets, armature)

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
