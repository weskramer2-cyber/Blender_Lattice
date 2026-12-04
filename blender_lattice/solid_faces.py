"""Resolve solid-face masks from explicit marks and Blender vertex weights."""

import bpy


PRESERVE_ATTRIBUTE = "lattice_preserve"
_DEFAULT_PAINT_GROUP = "Lattice Solid Faces"


def _passes_paint_threshold(weights, vertex_count, threshold):
    total = sum(weights)
    return total > 0.0 and total >= threshold * vertex_count


def preserved_face_indices(mesh, source, weight_group, threshold):
    """Return polygon indices protected by the face attribute or painted weights."""
    attribute = mesh.attributes.get(PRESERVE_ATTRIBUTE)
    indices = set()
    if attribute and attribute.domain == "FACE" and attribute.data_type == "BOOLEAN":
        indices.update(index for index, flag in enumerate(attribute.data) if flag.value)

    group = source.vertex_groups.get(weight_group)
    if group is None:
        return indices

    weights = [
        next((item.weight for item in vertex.groups if item.group == group.index), 0.0)
        for vertex in mesh.vertices
    ]
    for face in mesh.polygons:
        if _passes_paint_threshold(
            (weights[index] for index in face.vertices), len(face.vertices), threshold
        ):
            indices.add(face.index)
    return indices


def preserved_edit_faces(edit, source, weight_group, threshold):
    """Return current BMesh faces protected by explicit marks or painted weights."""
    marks = edit.faces.layers.bool.get(PRESERVE_ATTRIBUTE)
    group = source.vertex_groups.get(weight_group)
    deform = edit.verts.layers.deform.active
    faces = []
    for face in edit.faces:
        if marks is not None and face[marks]:
            faces.append(face)
        elif group is not None and deform is not None and _passes_paint_threshold(
            (vert[deform].get(group.index, 0.0) for vert in face.verts), len(face.verts), threshold
        ):
            faces.append(face)
    return faces


class LATTICE_OT_paint_solid_faces(bpy.types.Operator):
    bl_idname = "lattice.paint_solid_faces"
    bl_label = "Paint Solid Faces"
    bl_description = "Enter Weight Paint for the vertex group that defines solid regions"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        source = context.active_object
        return (
            context.mode in {"OBJECT", "PAINT_WEIGHT"}
            and source is not None
            and source.type == "MESH"
            and source.is_editable
            and source.data.is_editable
            and not isinstance(source.get("lattice_source_object"), bpy.types.Object)
        )

    def execute(self, context):
        source = context.active_object
        settings = context.scene.lattice_settings
        groups = source.vertex_groups
        group = groups.get(settings.solid_weight_group) or groups.get(_DEFAULT_PAINT_GROUP)
        if group is not None and group.lock_weight:
            self.report({"WARNING"}, f"Unlock the {group.name} vertex group before painting.")
            return {"CANCELLED"}

        if context.mode != "PAINT_WEIGHT" and bpy.ops.object.mode_set(mode="WEIGHT_PAINT") != {"FINISHED"}:
            return {"CANCELLED"}

        if group is None:
            group = groups.new(name=_DEFAULT_PAINT_GROUP)
        groups.active_index = group.index
        settings.solid_weight_group = group.name
        return {"FINISHED"}
