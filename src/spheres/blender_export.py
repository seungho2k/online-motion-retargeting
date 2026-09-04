"""Build a Blender scene from fitted spheres so the result can be opened
and inspected directly in Blender."""

import colorsys
from pathlib import Path

import bpy
import numpy as np

from .fbx_io import SceneData
from .kmeans import FitResult

def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    hex_str = hex_str.lstrip("#")
    r, g, b = (int(hex_str[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), alpha)


SPHERE_COLOR = _hex_to_linear_rgba("FAFAFA", alpha=1.0)

# Unit octahedron used as a cheap "dot" primitive for point-cloud visuals
# (6 verts / 8 tris, vs. ~40+ for a UV/ico sphere) -- there can be tens of
# thousands of these per file.
_DOT_VERTS = np.array(
    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
    dtype=np.float64,
)
_DOT_FACES = np.array(
    [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)],
    dtype=np.int64,
)


def _get_material(name: str, color: tuple[float, float, float, float]) -> "bpy.types.Material":
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = color
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Alpha"].default_value = color[3]
        mat.blend_method = "OPAQUE" if color[3] >= 1.0 else "BLEND"
    return mat


def build_scene(scene: SceneData, result: FitResult) -> None:
    root = bpy.data.collections.new("Spheres")
    bpy.context.scene.collection.children.link(root)

    sphere_mat = _get_material("Sphere", SPHERE_COLOR)

    for sphere in result.spheres:
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=sphere.radius,
            location=tuple(sphere.center),
            segments=64,  # 4x the original 16, for a visibly smoother sphere
            ring_count=32,  # 4x the original 8
        )
        obj = bpy.context.active_object
        obj.name = f"Sphere_{sphere.name}"
        obj.data.materials.append(sphere_mat)
        obj.display_type = "SOLID"
        obj.show_transparent = False
        bpy.ops.object.shade_smooth()

        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        root.objects.link(obj)

    # Spheres are fit against the bind/rest pose (SPEC.md), so put the
    # reference mesh in rest pose too -- otherwise it'd visually diverge
    # from the spheres by whatever animated pose frame 0 happens to hold,
    # for whenever it does get unhidden.
    scene.armature.data.pose_position = "REST"

    # Hide the original meshes so only the fitted spheres show by default;
    # still present in the outliner if the user wants to toggle them back
    # on for comparison.
    for mesh_obj in scene.mesh_objects:
        mesh_obj.hide_viewport = True
        mesh_obj.hide_render = True


# Red (hue 0) at the Head, sweeping through orange/yellow/green/cyan out
# to blue (hue 2/3) at the farthest extremities (fingertips, toes) -- a
# body-relative gradient rather than a list-order one, so it reads the
# same regardless of how specs happen to be ordered. Uses each sphere's
# rig-space dist_from_head (see kmeans.py), which is identical for
# left/right mirror pairs, so symmetric spheres always match.
_RED_HUE = 0.0
_BLUE_HUE = 2 / 3


def _sphere_color(dist_from_head: float, max_dist: float) -> tuple[float, float, float, float]:
    t = (dist_from_head / max_dist) if max_dist > 0 else 0.0
    hue = _RED_HUE + t * (_BLUE_HUE - _RED_HUE)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return (r, g, b, 1.0)


def _get_emissive_material(name: str, color: tuple[float, float, float, float]) -> "bpy.types.Material":
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = color
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = color
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = color
                bsdf.inputs["Emission Strength"].default_value = 0.5
    return mat


def build_point_clouds(result: FitResult, dot_radius: float | None = None) -> None:
    """Visualize the 'related mesh' each sphere actually converged onto:
    one small-dot mesh per sphere, colored distinctly, grouped so
    individual spheres can be shown/hidden in Blender's outliner."""
    if dot_radius is None:
        radii = [s.radius for s in result.spheres if s.radius > 0]
        dot_radius = 0.06 * (sum(radii) / len(radii)) if radii else 0.01

    root = bpy.data.collections.new("Related Points")
    bpy.context.scene.collection.children.link(root)

    max_dist = max((s.dist_from_head for s in result.spheres), default=0.0)
    for i, sphere in enumerate(result.spheres):
        pts = result.member_points(i)
        if len(pts) == 0:
            continue

        verts = (pts[:, None, :] + _DOT_VERTS[None, :, :] * dot_radius).reshape(-1, 3)
        offsets = (np.arange(len(pts)) * len(_DOT_VERTS))[:, None, None]
        faces = (_DOT_FACES[None, :, :] + offsets).reshape(-1, 3)

        mesh = bpy.data.meshes.new(f"Points_{sphere.name}")
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        mesh.update()

        obj = bpy.data.objects.new(f"Points_{sphere.name}", mesh)
        color = _sphere_color(sphere.dist_from_head, max_dist)
        obj.data.materials.append(_get_emissive_material(f"PointColor_{sphere.name}", color))
        obj.show_in_front = True  # always visible in the viewport, even inside a sphere
        root.objects.link(obj)


def save_blend(filepath: str) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=filepath)
