"""TODO 1 (CLAUDE.md): fit spheres on a motion FBX's bind pose, then
rigidly attach each sphere to its defining bone and play back that same
file's own animation, to check the spheres stick to the body correctly.

Not part of the routine pipeline and gets no dedicated out/ folder of
its own -- every other stage's file already includes a source reference
column (build_source_reference_spheres) covering the same "do spheres
stick to the source body correctly" check. Run this standalone (with an
explicit -o) only if you want to isolate that check on its own, e.g.
while debugging a new source rig.

Usage:
    uv run python check_motion.py fbx/motion/Praying-Ybot.fbx -o out/check_Praying_Ybot.blend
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
    parser.add_argument("source_fbx", help="Skinned+animated FBX to fit spheres on and play back")
    parser.add_argument("-o", "--output", required=True, help="Output .blend file (no default -- see module docstring)")
    args = parser.parse_args(argv)

    print(f"Fitting spheres on {args.source_fbx} ...")
    scene = load_fbx(args.source_fbx)
    specs = skeleton.build_sphere_specs()
    result = fit_spheres(scene, specs=specs)
    print(f"Fit {len(result.spheres)} spheres.")

    offsets = sphere_local_offsets(scene, result, specs)

    print(f"Loading {args.source_fbx} (fresh scene, for its animation) ...")
    armature = load_motion_armature(args.source_fbx)
    print(f"  armature: {armature.name}")

    print("Baking per-frame sphere keyframes ...")
    build_animated_spheres(result, offsets, armature)

    save_blend(args.output)
    print(f"Saved {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
