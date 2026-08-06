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

Usage:
    uv run python fabrik.py fbx/motion/Praying-Ybot.fbx fbx/skin/YBot.fbx fbx/skin/Lewis.fbx -o out/fabrik_Lewis.blend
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
    import_additive,
    sphere_local_offsets,
)

SOURCE_X_OFFSET = 1.5  # meters, so the source reference doesn't overlap the retargeted target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_motion_fbx", help="Bones+animation-only FBX to copy rotations from")
    parser.add_argument("source_skin_fbx", help="Skinned FBX of the *same* rig as source_motion_fbx, used only to fit the source's own ground-height spheres")
    parser.add_argument("target_skin_fbx", help="Skinned mesh FBX to retarget onto (bind pose)")
    parser.add_argument("-o", "--output", default="out/fabrik.blend")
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
