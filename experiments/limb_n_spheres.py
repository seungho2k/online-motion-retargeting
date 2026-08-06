"""Test: N spheres per limb link instead of the default 3.

Initial center rule: divide the link into N equal-length segments and use
each segment's center as that sphere's initial position, i.e.
t_i = (i + 0.5) / N for i = 0..N-1. (N=3 reduces to the default
(1/6, 1/2, 5/6) fractions used in skeleton.py.)

Everything else (end effectors, spine links, the k-means fitting itself)
is untouched -- this takes skeleton.build_sphere_specs()'s real output,
swaps out just the limb-link specs for the N-variant, and passes the
result to kmeans.fit_spheres()'s specs= override. Doesn't touch the
default pipeline (skeleton.py / cli.py / main.py) at all.

Usage: uv run python experiments/limb_n_spheres.py [n ...]
Defaults to running both n=4 and n=5.
"""

import sys

from spheres import skeleton
from spheres.blender_export import build_point_clouds, build_scene, save_blend
from spheres.fbx_io import load_fbx
from spheres.kmeans import fit_spheres
from spheres.skeleton import SphereSpec, _side_name


def build_sphere_specs_n(n: int) -> list[SphereSpec]:
    limb_pairs = {
        (_side_name(side, a), _side_name(side, b))
        for side in skeleton.SIDES
        for a, b in skeleton.LIMB_LINKS
    }

    # Everything except the limb links, straight from the real pipeline.
    specs = [
        spec for spec in skeleton.build_sphere_specs() if (spec.joint_a, spec.joint_b) not in limb_pairs
    ]

    for side in skeleton.SIDES:
        for a, b in skeleton.LIMB_LINKS:
            name_a, name_b = _side_name(side, a), _side_name(side, b)
            group = f"{name_a}-{name_b}"
            for sub in range(n):
                t = (sub + 0.5) / n
                specs.append(
                    SphereSpec(
                        name=f"{name_a}-{name_b}-{sub + 1}",
                        group=group,
                        competes=True,
                        joint_a=name_a,
                        joint_b=name_b,
                        t=t,
                    )
                )

    return specs


def run(n: int, fbx_path: str = "fbx/Praying-Ybot.fbx") -> None:
    specs = build_sphere_specs_n(n)
    scene = load_fbx(fbx_path)
    result = fit_spheres(scene, specs=specs)

    print(f"\n=== n={n} ({len(result.spheres)} spheres) ===")
    name_width = max(len(s.name) for s in result.spheres)
    for s in result.spheres:
        cx, cy, cz = s.center
        print(
            f"{s.name:<{name_width}}  {s.point_count:>6}   "
            f"{s.radius:6.2f}   ({cx:8.2f}, {cy:8.2f}, {cz:8.2f})"
        )

    build_scene(scene, result)
    build_point_clouds(result)
    out_path = f"out/spheres_n{n}.blend"
    save_blend(out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [4, 5]
    for n in ns:
        run(n)
