"""Blender sidebar for generating lattice meshes from solid stock."""

import bmesh
import bpy
from bpy.props import (
    BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
    PointerProperty, StringProperty,
)

from .demo import create_breastplate
from .engine import build_lattice, surface_net_enabled
from . import preview
from .solid_faces import LATTICE_OT_paint_solid_faces, PRESERVE_ATTRIBUTE, preserved_edit_faces


_AXES = (("X", "X", "Local X"), ("Y", "Y", "Local Y"), ("Z", "Z", "Local Z"))


class LatticeSettings(bpy.types.PropertyGroup):
    cell: EnumProperty(
        name="Unit Cell",
        items=(("CUBIC", "Cubic", "Beams along the edges of each cube"),
               ("BCC", "Body-Centered Cubic", "Beams from each center to its eight corners"),
               ("OCTET", "Octet", "Tetrahedral and octahedral beam network"),
               ("VORONOI", "Voronoi", "Edges of a seeded 3D Voronoi cell network")),
        default="BCC",
    )
    cell_size_mm: FloatProperty(
        name="Cell Size", description="Target pitch. Cells are fitted evenly to the available span",
        default=26.0, min=0.1, soft_max=80.0, precision=2,
    )
    mapping: EnumProperty(
        name="Grid",
        items=(("CONTOUR", "Follow Contours", "Bend the grid between two opposing surfaces of a pad"),
               ("CARTESIAN", "Cartesian", "Fit a straight grid to the solid and trim it to the boundary"),
               ("CYLINDRICAL", "Cylindrical", "Wrap a radial and angular grid around a local axis")),
        default="CONTOUR",
    )
    depth_axis: EnumProperty(
        name="Pad Depth Axis", items=_AXES, default="Y",
        description="Object axis pointing through the thickness of the pad",
    )
    cylinder_axis: EnumProperty(name="Cylinder Axis", items=_AXES, default="Z")
    grid_pitch_mm: FloatVectorProperty(
        name="Axis Pitch", size=3, min=0.0, soft_max=100.0, default=(0.0, 0.0, 0.0), precision=2,
        description="Target pitch per grid axis in millimeters. Zero uses Cell Size",
    )
    grid_offset_mm: FloatVectorProperty(
        name="Grid Offset", size=3, soft_min=-50.0, soft_max=50.0, default=(0.0, 0.0, 0.0), precision=2,
        description="Shift the grid in the source's local frame in millimeters",
    )
    grid_spin: FloatProperty(
        name="Rotation", subtype="ANGLE", default=0.0,
        description="Rotate the grid around the chosen local axis",
    )
    voronoi_seed: IntProperty(name="Seed", default=42, min=0, max=2_147_483_647)
    preview_mode: EnumProperty(
        name="Preview",
        items=(("GRID", "Grid", "Show the mapped cell guide before final boundary trimming"),
               ("BEAMS", "Beams", "Show the clipped beam and net centerlines"),
               ("VOXELS", "Voxels", "Show sampled beam occupancy without building a surface mesh")),
        default="BEAMS",
    )
    preview_solid_faces: BoolProperty(
        name="Highlight Solid Faces", default=True,
        description="Highlight the marked and painted regions in the temporary preview",
    )
    thickness_mode: EnumProperty(
        name="Beam Thickness",
        items=(("UNIFORM", "Uniform", "Use one diameter for the inner beams"),
               ("GRADIENT", "Linear Gradient", "Vary diameter along an object axis"),
               ("WEIGHT", "Vertex Weights", "Use the nearest source surface's vertex-group weight")),
        default="GRADIENT",
    )
    diameter_mm: FloatProperty(
        name="Diameter", description="Beam diameter at the start of the range",
        default=5.4, min=0.1, soft_max=20.0, precision=2,
    )
    end_diameter_mm: FloatProperty(
        name="End Diameter", description="Beam diameter at the positive end of the axis or at weight 1",
        default=7.4, min=0.1, soft_max=20.0, precision=2,
    )
    gradient_axis: EnumProperty(name="Gradient Axis", items=_AXES, default="Z")
    weight_group: StringProperty(name="Vertex Group")
    surface_net: BoolProperty(
        name="Surface Net", default=True,
        description="Join matching beam nodes on the front and back mapped faces with a separate net",
    )
    net_diameter_mm: FloatProperty(
        name="Net Diameter", default=4.8, min=0.1, soft_max=20.0, precision=2,
    )
    preserve_depth_mm: FloatProperty(
        name="Solid Face Depth", description="Thickness inward from explicitly marked or weight-painted faces",
        default=5.0, min=0.0, soft_max=20.0, precision=2,
    )
    solid_weight_group: StringProperty(name="Paint Group")
    solid_weight_threshold: FloatProperty(
        name="Paint Threshold", default=0.5, min=0.0, max=1.0,
        description="A painted face is kept solid when its mean vertex weight meets this threshold",
    )
    mesh_method: EnumProperty(
        name="Mesher",
        items=(("AUTO", "Auto", "Use the dense signed-distance mesher and switch to sparse OpenVDB when needed"),
               ("SPARSE", "Sparse OpenVDB", "Extract a sparse volume mesh and apply the selected adaptivity"),
               ("DENSE", "Dense", "Use the exact tapered-beam field and a dense working grid")),
        default="AUTO",
    )
    mesh_adaptivity: FloatProperty(
        name="Adaptivity", default=0.15, min=0.0, max=1.0, soft_max=0.5,
        description="Simplify the sparse mesh. Higher values reduce faces and can soften fine beam details",
    )
    cleanup_slivers: BoolProperty(
        name="Remove Tiny Fragments", default=True,
        description="Remove tiny detached pieces left by the source clipping Boolean",
    )
    smooth_shading: BoolProperty(name="Smooth Shading", default=True)
    voxel_size_mm: FloatProperty(
        name="Voxel Size", description="Zero uses automatic resolution. A setting too coarse for the thinnest beam also uses automatic resolution.",
        default=0.0, min=0.0, soft_max=5.0, precision=2,
    )


def _source_object(active):
    if active is not None and active.type == "MESH":
        if "lattice_source_object" in active:
            source = active.get("lattice_source_object")
            if isinstance(source, bpy.types.Object):
                return source
        return active


def _activate(context, obj):
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


class LATTICE_OT_breastplate(bpy.types.Operator):
    bl_idname = "lattice.add_breastplate"
    bl_label = "Add Demo Breastplate"
    bl_description = "Add a curved humanoid robot pad with a marked lower mounting band"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        units_per_mm = 0.001 / context.scene.unit_settings.scale_length
        source = create_breastplate(context.collection, units_per_mm)
        _activate(context, source)
        return {"FINISHED"}


class LATTICE_OT_generate(bpy.types.Operator):
    bl_idname = "lattice.generate"
    bl_label = "Generate Lattice"
    bl_description = "Bake a watertight lattice mesh and hide the stock in the viewport"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        source = _source_object(context.active_object)
        return (context.mode == "OBJECT" and source is not None
                and context.view_layer.objects.get(source.name) is not None)

    def execute(self, context):
        active = context.active_object
        source = _source_object(active)
        wm = context.window_manager
        was_hidden = source.hide_get()
        wm.progress_begin(0, 1)
        try:
            if was_hidden:
                source.hide_set(False)
                context.view_layer.update()
            result = build_lattice(context, source, context.scene.lattice_settings)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            if was_hidden:
                source.hide_set(True)
            wm.progress_end()

        preview.clear_preview(context)
        _activate(context, result)
        source.hide_set(True)
        if active != source:
            active.hide_set(True)
        requested = context.scene.lattice_settings.voxel_size_mm
        applied = result["lattice_voxel_mm"]
        if requested > applied + 1e-6:
            self.report({"INFO"}, f"Used {applied:.3g} mm voxels to resolve the thinnest beam.")
        return {"FINISHED"}


class LATTICE_OT_show_source(bpy.types.Operator):
    bl_idname = "lattice.show_source"
    bl_label = "Show Source"
    bl_description = "Select and show the original solid and hide this lattice in the viewport"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        active = context.active_object
        source = _source_object(active)
        return (context.mode == "OBJECT" and source is not None and source != active
                and context.view_layer.objects.get(source.name) is not None)

    def execute(self, context):
        result = context.active_object
        _activate(context, _source_object(result))
        result.hide_set(True)
        return {"FINISHED"}


def _edit_faces(context, operator, value):
    mesh = context.edit_object.data
    edit = bmesh.from_edit_mesh(mesh)
    if not any(face.select and not face.hide for face in edit.faces):
        operator.report({"WARNING"}, "Select at least one face in Edit Mode.")
        return {"CANCELLED"}
    marks = edit.faces.layers.bool.get(PRESERVE_ATTRIBUTE)
    if marks is None:
        if not value:
            return {"FINISHED"}
        if mesh.attributes.get(PRESERVE_ATTRIBUTE) is not None:
            operator.report({"ERROR"}, f"Rename the existing {PRESERVE_ATTRIBUTE} attribute first.")
            return {"CANCELLED"}
        marks = edit.faces.layers.bool.new(PRESERVE_ATTRIBUTE)
    for face in edit.faces:
        if face.select and not face.hide:
            face[marks] = value
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
    preview.invalidate()
    return {"FINISHED"}


class LATTICE_OT_mark_faces(bpy.types.Operator):
    bl_idname = "lattice.mark_faces"
    bl_label = "Keep Selected Faces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        return _edit_faces(context, self, True)


class LATTICE_OT_clear_faces(bpy.types.Operator):
    bl_idname = "lattice.clear_faces"
    bl_label = "Clear Selected Marks"
    bl_description = "Remove explicit face marks. Painted weights still keep qualifying faces solid"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        return _edit_faces(context, self, False)


class LATTICE_OT_select_marked(bpy.types.Operator):
    bl_idname = "lattice.select_marked"
    bl_label = "Select Marked Faces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        mesh = context.edit_object.data
        edit = bmesh.from_edit_mesh(mesh)
        settings = context.scene.lattice_settings
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.select_all(action="DESELECT")
        faces = preserved_edit_faces(edit, context.edit_object, settings.solid_weight_group,
                                     settings.solid_weight_threshold)
        for face in faces:
            if not face.hide:
                face.select_set(True)
        edit.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return {"FINISHED"}


class LATTICE_OT_preview(bpy.types.Operator):
    bl_idname = "lattice.preview"
    bl_label = "Update Preview"
    bl_description = "Show the selected grid, beam, or voxel preview and estimate the mesh size"

    @classmethod
    def poll(cls, context):
        return LATTICE_OT_generate.poll(context)

    def execute(self, context):
        try:
            preview.update_preview(context, _source_object(context.active_object), context.scene.lattice_settings)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class LATTICE_OT_clear_preview(bpy.types.Operator):
    bl_idname = "lattice.clear_preview"
    bl_label = "Clear Preview"
    bl_description = "Remove the temporary overlay"

    def execute(self, context):
        preview.clear_preview(context)
        return {"FINISHED"}


def _properties(layout):
    layout.use_property_split = True
    layout.use_property_decorate = False


class LATTICE_PT_main(bpy.types.Panel):
    bl_label = "Lattice"
    bl_idname = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lattice"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.lattice_settings
        _properties(layout)
        if context.mode == "EDIT_MESH":
            layout.operator("lattice.mark_faces", icon="FACESEL")
            layout.operator("lattice.clear_faces")
            layout.operator("lattice.select_marked", text="Select Solid Faces")
            return
        if context.mode == "PAINT_WEIGHT":
            layout.prop(settings, "solid_weight_threshold")
            layout.operator("object.mode_set", text="Finish Painting").mode = "OBJECT"
            return

        source = _source_object(context.active_object)
        if source is None:
            layout.label(text="Select a closed mesh solid.")
        else:
            layout.label(text=source.name, icon="MESH_DATA")
            if source != context.active_object:
                layout.operator("lattice.show_source")
        layout.prop(settings, "mapping")
        if settings.mapping == "CONTOUR":
            layout.prop(settings, "depth_axis")
        if settings.mapping == "CYLINDRICAL":
            layout.prop(settings, "cylinder_axis")
        layout.prop(settings, "cell")
        if settings.cell == "VORONOI":
            layout.prop(settings, "voronoi_seed")
        layout.prop(settings, "cell_size_mm", text="Cell Size (mm)")
        layout.separator()

        row = layout.row(align=True)
        row.prop(settings, "preview_mode", expand=True)
        row = layout.row(align=True)
        row.operator("lattice.preview", text="Update Preview", icon="HIDE_OFF")
        state, stale = preview.preview_state(context, source)
        if state is not None:
            row.operator("lattice.clear_preview", text="", icon="X")
            if stale:
                layout.label(text="Settings or source changed. Update preview.", icon="INFO")
            else:
                summary = "  ".join(f"{axis} {value}" for axis, value in zip(state.labels, state.counts))
                layout.label(text=f"{summary}  ·  {state.segments:,} segments")
                low, high = state.triangle_range
                layout.label(text=f"Estimated {low:,}–{high:,} triangles")
                method = "sparse" if state.method == "SPARSE" else "dense"
                layout.label(text=f"{state.voxel:.3g} mm generation voxel · {method}")
                if not context.space_data.overlay.show_overlays:
                    layout.label(text="Turn on viewport overlays to see the preview.", icon="INFO")
                if state.preview_voxel is not None:
                    layout.label(text=f"{state.preview_voxel:.3g} mm preview samples")
                if state.solid_faces and settings.preview_solid_faces:
                    layout.label(text=f"Orange · {state.solid_faces:,} solid faces")
                if surface_net_enabled(settings) and settings.preview_mode != "GRID":
                    layout.label(text="Teal beams · gold surface net")

        layout.operator("lattice.generate", icon="MOD_BUILD")
        layout.operator("lattice.add_breastplate", icon="ADD")


class LATTICE_PT_grid(bpy.types.Panel):
    bl_label = "Grid Placement"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def draw(self, context):
        settings = context.scene.lattice_settings
        layout = self.layout
        _properties(layout)
        labels = ("Radial", "Around Rim", "Axial") if settings.mapping == "CYLINDRICAL" else ("X", "Y", "Z")
        for i, label in enumerate(labels):
            layout.prop(settings, "grid_pitch_mm", index=i, text=f"{label} Pitch (mm)")
        for i, axis in enumerate("XYZ"):
            if settings.mapping != "CONTOUR" or axis != settings.depth_axis:
                layout.prop(settings, "grid_offset_mm", index=i, text=f"{axis} Offset (mm)")
        if settings.mapping == "CARTESIAN":
            layout.prop(settings, "depth_axis", text="Rotation Axis")
        layout.prop(settings, "grid_spin")


class LATTICE_PT_beams(bpy.types.Panel):
    bl_label = "Beams and Surface Net"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def draw(self, context):
        settings = context.scene.lattice_settings
        source = _source_object(context.active_object)
        layout = self.layout
        _properties(layout)
        layout.prop(settings, "thickness_mode")
        layout.prop(settings, "diameter_mm",
                    text="Diameter (mm)" if settings.thickness_mode == "UNIFORM" else "Start Diameter (mm)")
        if settings.thickness_mode != "UNIFORM":
            layout.prop(settings, "end_diameter_mm", text="End Diameter (mm)")
        if settings.thickness_mode == "GRADIENT":
            layout.prop(settings, "gradient_axis")
        if settings.thickness_mode == "WEIGHT" and source is not None:
            layout.prop_search(settings, "weight_group", source, "vertex_groups")
        if settings.mapping == "CONTOUR" and settings.cell != "VORONOI":
            layout.prop(settings, "surface_net")
            if surface_net_enabled(settings):
                layout.prop(settings, "net_diameter_mm", text="Net Diameter (mm)")


class LATTICE_PT_solid(bpy.types.Panel):
    bl_label = "Solid Faces"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def draw(self, context):
        settings = context.scene.lattice_settings
        source = _source_object(context.active_object)
        layout = self.layout
        _properties(layout)
        layout.prop(settings, "preserve_depth_mm", text="Depth (mm)")
        layout.prop(settings, "preview_solid_faces")
        if source is not None:
            layout.prop_search(settings, "solid_weight_group", source, "vertex_groups")
            layout.prop(settings, "solid_weight_threshold")
            if source == context.active_object:
                layout.operator("lattice.paint_solid_faces", icon="BRUSH_DATA")
                layout.label(text="Use Edit Mode to mark selected faces.")


class LATTICE_PT_mesh(bpy.types.Panel):
    bl_label = "Mesh Output"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def draw(self, context):
        settings = context.scene.lattice_settings
        source = _source_object(context.active_object)
        layout = self.layout
        _properties(layout)
        layout.prop(settings, "mesh_method")
        layout.prop(settings, "voxel_size_mm", text="Voxel Size (mm)")
        if settings.mesh_method != "DENSE":
            layout.prop(settings, "mesh_adaptivity")
        layout.prop(settings, "cleanup_slivers")
        layout.prop(settings, "smooth_shading")
        if source is not None and source != context.active_object:
            used = context.active_object.get("lattice_voxel_mm")
            if used is not None:
                layout.label(text=f"Last generated at {used:.3g} mm")
                mesh = context.active_object.data
                triangles = len(mesh.loops) - 2 * len(mesh.polygons)
                layout.label(text=f"Last mesh · {triangles:,} triangles")


_CLASSES = (
    LatticeSettings, LATTICE_OT_breastplate, LATTICE_OT_generate, LATTICE_OT_show_source,
    LATTICE_OT_mark_faces, LATTICE_OT_clear_faces, LATTICE_OT_select_marked,
    LATTICE_OT_paint_solid_faces, LATTICE_OT_preview, LATTICE_OT_clear_preview,
    LATTICE_PT_main, LATTICE_PT_grid, LATTICE_PT_beams, LATTICE_PT_solid, LATTICE_PT_mesh,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lattice_settings = PointerProperty(type=LatticeSettings)
    preview.register()


def unregister():
    preview.unregister()
    del bpy.types.Scene.lattice_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
