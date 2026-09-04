"""FBX parsing via Blender's own Python API (bpy).

Import is done with bpy.ops.import_scene.fbx, i.e. Blender's built-in FBX
importer -- the same code path Blender itself uses -- so armature bones and
mesh skin weights come from Blender's parser, not a hand-rolled FBX reader.
"""

from dataclasses import dataclass

import bpy
import numpy as np


@dataclass
class SkinnedPoint:
    position: np.ndarray  # world-space xyz, shape (3,)
    weights: dict[str, float]  # detailed bone name -> weight


@dataclass
class SceneData:
    armature: "bpy.types.Object"
    mesh_objects: list["bpy.types.Object"]
    bone_world_head: dict[str, np.ndarray]  # detailed bone name -> world head pos
    points: list[SkinnedPoint]


def load_fbx(filepath: str, mesh_names: "list[str] | None" = None, hide_mesh: bool = True) -> SceneData:
    """hide_mesh (default True) hides the imported skin mesh in the
    viewport/render -- callers that build a visualization scene generally
    want just the spheres/skeleton visible by default; pass
    hide_mesh=False to keep it shown. Hiding doesn't affect vertex
    sampling below, which reads mesh data directly, not the viewport."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=filepath)

    armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if armature is None:
        raise RuntimeError(f"No armature found in {filepath!r}")

    mesh_objects = [o for o in bpy.data.objects if o.type == "MESH"]
    if mesh_names is not None:
        wanted = set(mesh_names)
        mesh_objects = [o for o in mesh_objects if o.name in wanted]
    if not mesh_objects:
        raise RuntimeError(f"No skinned mesh found in {filepath!r}")

    if hide_mesh:
        for mesh_obj in mesh_objects:
            mesh_obj.hide_viewport = True
            mesh_obj.hide_render = True

    bone_world_head = {
        bone.name: np.array(armature.matrix_world @ bone.head_local, dtype=np.float64)
        for bone in armature.data.bones
    }

    points: list[SkinnedPoint] = []
    for mesh_obj in mesh_objects:
        group_names = [vg.name for vg in mesh_obj.vertex_groups]
        mat = mesh_obj.matrix_world
        for v in mesh_obj.data.vertices:
            if not v.groups:
                continue
            weights = {
                group_names[g.group]: g.weight for g in v.groups if g.weight > 0.0
            }
            if not weights:
                continue
            points.append(
                SkinnedPoint(
                    position=np.array(mat @ v.co, dtype=np.float64),
                    weights=weights,
                )
            )

    return SceneData(
        armature=armature,
        mesh_objects=mesh_objects,
        bone_world_head=bone_world_head,
        points=points,
    )


def resolve_bone_name(canonical_name: str, available_names: "list[str] | set[str]") -> str:
    """Resolve a canonical, unprefixed bone name (e.g. 'LeftUpLeg') to the
    actual armature bone name (e.g. 'mixamorig:LeftUpLeg')."""
    if canonical_name in available_names:
        return canonical_name
    lower = canonical_name.lower()
    for full_name in available_names:
        if full_name.split(":")[-1].lower() == lower:
            return full_name
    raise KeyError(f"Could not resolve bone {canonical_name!r} against armature bones")
