"""FBX -> sphere generation CLI. See SPEC.md for the algorithm."""

import argparse
import sys

from .blender_export import build_point_clouds, build_scene, save_blend
from .fbx_io import load_fbx
from .kmeans import fit_spheres
from .motion import character_name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit spheres to an FBX rig's mesh (SPEC.md).")
    parser.add_argument("fbx", nargs="?", default="fbx/Praying-Ybot.fbx", help="Input FBX file")
    parser.add_argument("-o", "--output", default=None, help="Default: out/spheres/<Character>.blend")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument(
        "--mesh",
        action="append",
        help="Restrict sampling to this mesh object name (repeatable). "
        "Default: use every mesh object in the file.",
    )
    parser.add_argument(
        "--no-points",
        action="store_true",
        help="Skip building the per-sphere related-points visualization",
    )
    parser.add_argument(
        "--recenter",
        choices=["meb", "centroid"],
        default="meb",
        help="k-means step 4 update rule: 'meb' (smallest-enclosing-sphere "
        "center, default) or 'centroid' (textbook k-means)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output is None:
        args.output = f"out/spheres/{character_name(args.fbx)}.blend"

    print(f"Loading {args.fbx} ...")
    scene = load_fbx(args.fbx, mesh_names=args.mesh)
    print(f"  armature: {scene.armature.name}, meshes: {[m.name for m in scene.mesh_objects]}")
    print(f"  skinned points: {len(scene.points)}")

    result = fit_spheres(scene, max_iterations=args.max_iterations, recenter=args.recenter)
    print(f"K-means converged after {result.iterations_run} iteration(s).\n")

    name_width = max(len(s.name) for s in result.spheres)
    print(f"{'name':<{name_width}}  points   radius   center")
    for s in result.spheres:
        cx, cy, cz = s.center
        print(
            f"{s.name:<{name_width}}  {s.point_count:>6}   "
            f"{s.radius:6.2f}   ({cx:8.2f}, {cy:8.2f}, {cz:8.2f})"
        )

    build_scene(scene, result)
    if not args.no_points:
        build_point_clouds(result)
    save_blend(args.output)
    print(f"\nSaved {len(result.spheres)} spheres to {args.output}")
    print(f"Open with: blender {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
