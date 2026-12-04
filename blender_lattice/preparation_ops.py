"""Object Mode tools for cleaning preparation marks and making a working stock copy."""

import bpy

from . import preview
from .feature_edges import excluded_edge_indices, manual_edge_indices, marked_edge_indices, set_edge_marks
from .mesh_preparation import prepare_mesh
from .selection_cleanup import plan_cleanup
from .solid_faces import PRESERVE_ATTRIBUTE
from .solid_picker import set_face_marks


def can_prepare(context):
    source = context.active_object
    return (context.mode == "OBJECT" and source is not None and source.type == "MESH"
            and source.is_editable and source.data.is_editable
            and not isinstance(source.get("lattice_source_object"), bpy.types.Object)
            and source.visible_get())


def activate_object(context, obj):
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def _mm_transform(context, matrix):
    mm_per_unit = 1000.0 * context.scene.unit_settings.scale_length
    return (matrix.to_3x3() * mm_per_unit).to_4x4()


def _face_marks(mesh):
    attribute = mesh.attributes.get(PRESERVE_ATTRIBUTE)
    if attribute is None:
        return set()
    if attribute.domain != "FACE" or attribute.data_type != "BOOLEAN":
        raise ValueError(f"Rename the existing {PRESERVE_ATTRIBUTE} attribute before cleaning marks.")
    return {i for i, flag in enumerate(attribute.data) if flag.value}


class LATTICE_OT_clean_selections(bpy.types.Operator):
    bl_idname = "lattice.clean_selections"
    bl_label = "Clean Selections"
    bl_description = "Close narrow face gaps and regularize nearby beam-edge marks"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return can_prepare(context)

    def execute(self, context):
        source = context.active_object
        mesh = source.data
        settings = context.scene.lattice_settings

        try:
            old_faces = _face_marks(mesh) if settings.cleanup_target != "EDGE" else set()
            rails = marked_edge_indices(mesh)
            old_edges = rails if settings.cleanup_target != "FACE" else set()
            if not (old_faces or old_edges):
                self.report({"INFO"}, "There are no marks for this cleanup target.")
                return {"CANCELLED"}
            faces, edges = plan_cleanup(
                mesh, old_faces, old_edges, settings.cleanup_size_mm,
                transform=_mm_transform(context, source.matrix_world),
                support_edge_ids=rails if settings.cleanup_target == "FACE" else None,
                protected_edge_ids=manual_edge_indices(mesh) & old_edges if old_edges else (),
                excluded_edge_ids=excluded_edge_indices(mesh) if old_edges else (),
            )
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        added_faces, removed_faces = faces - old_faces, old_faces - faces
        added_edges, removed_edges = edges - old_edges, old_edges - edges
        if not (added_faces or removed_faces or added_edges or removed_edges):
            labels = {"BOTH": "face and edge", "FACE": "face", "EDGE": "edge"}
            self.report({"INFO"}, f"No {labels[settings.cleanup_target]} changes found at {settings.cleanup_size_mm:g} mm.")
            return {"FINISHED"}
        set_face_marks(mesh, added_faces)
        set_face_marks(mesh, removed_faces, marked=False)
        set_edge_marks(mesh, added_edges)
        set_edge_marks(mesh, removed_edges, marked=False)
        preview.invalidate(context)
        preview.update_preparation(context, source, settings)
        self.report({"INFO"}, f"Faces +{len(added_faces):,} / −{len(removed_faces):,} · "
                              f"Edges +{len(added_edges):,} / −{len(removed_edges):,}")
        return {"FINISHED"}


class LATTICE_OT_prepare_mesh_copy(bpy.types.Operator):
    bl_idname = "lattice.prepare_mesh_copy"
    bl_label = "Prepare Mesh Copy"
    bl_description = "Clean tiny seams and retessellate a separate working copy for surface picking"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return can_prepare(context)

    def execute(self, context):
        source = context.active_object
        settings = context.scene.lattice_settings
        prepared_mesh = None
        working = None

        try:
            evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
            world = evaluated.matrix_world.copy()
            prepared_mesh, report = prepare_mesh(
                evaluated.data, _mm_transform(context, world),
                weld_mm=settings.prep_weld_mm, planar_mm=settings.prep_planar_mm,
                planar_angle=settings.prep_planar_angle, max_edge_mm=settings.prep_max_edge_mm,
            )
            # Bake scale and shear into the copy while keeping its local axes aligned.
            frame = world.to_quaternion().to_matrix().to_4x4()
            frame.translation = world.translation
            stretch = frame.inverted() @ world
            prepared_mesh.transform(stretch)
            if stretch.determinant() < 0.0:
                prepared_mesh.flip_normals()

            working = source.copy()
            working.data = prepared_mesh
            working.name = f"{source.name} · Prepared"
            working.parent = None
            working.constraints.clear()
            working.modifiers.clear()
            working.animation_data_clear()
            working.matrix_world = frame
            working.hide_select = False
            working.hide_viewport = False
            working.hide_render = True
            working["lattice_prepared_from"] = source
            working["lattice_prepared_input_faces"] = report.input_faces
            working["lattice_prepared_output_faces"] = report.output_faces
            context.collection.objects.link(working)
        except (ValueError, RuntimeError) as exc:
            if working is not None:
                bpy.data.objects.remove(working, do_unlink=True)
            if prepared_mesh is not None and not prepared_mesh.users:
                bpy.data.meshes.remove(prepared_mesh)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        activate_object(context, working)
        source.hide_set(True)
        context.view_layer.update()
        preview.invalidate(context)
        preview.update_preparation(context, working, settings)
        message = (f"Prepared {report.output_faces:,} faces from {report.input_faces:,} "
                   f"and welded {report.welded_vertices:,} vertices.")
        if report.attribute_note:
            message += f" {report.attribute_note}"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class LATTICE_OT_show_original(bpy.types.Operator):
    bl_idname = "lattice.show_original"
    bl_label = "Show Original"
    bl_description = "Switch back to the original mesh behind this prepared copy"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        active = context.active_object
        original = active.get("lattice_prepared_from") if active is not None else None
        return (context.mode == "OBJECT" and isinstance(original, bpy.types.Object)
                and context.view_layer.objects.get(original.name) is not None)

    def execute(self, context):
        working = context.active_object
        original = working["lattice_prepared_from"]
        activate_object(context, original)
        working.hide_set(True)
        context.view_layer.update()
        preview.invalidate(context)
        preview.update_preparation(context, original, context.scene.lattice_settings)
        return {"FINISHED"}
