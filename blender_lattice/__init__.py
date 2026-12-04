"""Blender sidebar for generating lattice meshes from solid stock."""

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from .demo import create_breastplate
from .engine import PRESERVE_ATTRIBUTE, build_lattice


_AXES = (("X", "X", "Local X"), ("Y", "Y", "Local Y"), ("Z", "Z", "Local Z"))


class LatticeSettings(bpy.types.PropertyGroup):
    cell: EnumProperty(
        name="Unit Cell",
        items=(("CUBIC", "Cubic", "Beams along the edges of each cube"),
               ("BCC", "Body-Centered Cubic", "Beams from each center to its eight corners"),
               ("OCTET", "Octet", "Tetrahedral and octahedral beam network")),
        default="BCC",
    )
    cell_size_mm: FloatProperty(
        name="Cell Size", description="Target pitch. Cells are fitted evenly to the available span",
        default=26.0, min=0.1, soft_max=80.0, precision=2,
    )
    mapping: EnumProperty(
        name="Grid",
        items=(("CONTOUR", "Follow Contours", "Bend the grid between two opposing surfaces of a pad"),
               ("CARTESIAN", "Cartesian", "Fit a straight grid to the solid and trim it to the boundary")),
        default="CONTOUR",
    )
    depth_axis: EnumProperty(
        name="Pad Depth Axis", items=_AXES, default="Y",
        description="Object axis pointing through the thickness of the pad",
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
        description="Connect the exposed nodes on the two contoured pad faces",
    )
    net_diameter_mm: FloatProperty(
        name="Net Diameter", default=4.8, min=0.1, soft_max=20.0, precision=2,
    )
    preserve_depth_mm: FloatProperty(
        name="Solid Face Depth", description="Thickness of the skin under faces marked in Edit Mode",
        default=5.0, min=0.0, soft_max=20.0, precision=2,
    )
    show_resolution: BoolProperty(name="Mesh Resolution", default=False)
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
        marks = edit.faces.layers.bool.get(PRESERVE_ATTRIBUTE)
        if marks is None:
            self.report({"INFO"}, "This mesh has no marked faces.")
            return {"CANCELLED"}
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.select_all(action="DESELECT")
        for face in edit.faces:
            if face[marks] and not face.hide:
                face.select_set(True)
        edit.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return {"FINISHED"}


class LATTICE_PT_main(bpy.types.Panel):
    bl_label = "Lattice"
    bl_idname = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lattice"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.lattice_settings
        layout.use_property_split = True
        layout.use_property_decorate = False
        if context.mode == "EDIT_MESH":
            layout.operator("lattice.mark_faces", icon="FACESEL")
            layout.operator("lattice.clear_faces")
            layout.operator("lattice.select_marked")
            return

        source = _source_object(context.active_object)
        if source is None:
            layout.label(text="Select a closed mesh solid.")
        else:
            layout.label(text=source.name, icon="MESH_DATA")
            if source != context.active_object:
                layout.operator("lattice.show_source")
        layout.prop(settings, "cell")
        layout.prop(settings, "cell_size_mm", text="Cell Size (mm)")
        layout.prop(settings, "mapping")
        if settings.mapping == "CONTOUR":
            layout.prop(settings, "depth_axis")
        layout.separator()
        layout.prop(settings, "thickness_mode")
        label = "Diameter (mm)" if settings.thickness_mode == "UNIFORM" else "Start Diameter (mm)"
        layout.prop(settings, "diameter_mm", text=label)
        if settings.thickness_mode != "UNIFORM":
            layout.prop(settings, "end_diameter_mm", text="End Diameter (mm)")
        if settings.thickness_mode == "GRADIENT":
            layout.prop(settings, "gradient_axis")
        if settings.thickness_mode == "WEIGHT" and source is not None:
            layout.prop_search(settings, "weight_group", source, "vertex_groups")
        layout.separator()
        if settings.mapping == "CONTOUR":
            layout.prop(settings, "surface_net")
            if settings.surface_net:
                layout.prop(settings, "net_diameter_mm", text="Net Diameter (mm)")
        layout.prop(settings, "preserve_depth_mm", text="Solid Face Depth (mm)")
        layout.prop(settings, "show_resolution", toggle=True, icon="PREFERENCES")
        if settings.show_resolution:
            layout.prop(settings, "voxel_size_mm", text="Voxel Size (mm)")
            if source is not None and source != context.active_object:
                applied = context.active_object.get("lattice_voxel_mm")
                if applied is not None:
                    layout.label(text=f"Last generated at {applied:.3g} mm")
        layout.separator()
        layout.operator("lattice.generate", icon="MOD_BUILD")
        layout.operator("lattice.add_breastplate", icon="ADD")


_CLASSES = (
    LatticeSettings, LATTICE_OT_breastplate, LATTICE_OT_generate, LATTICE_OT_show_source,
    LATTICE_OT_mark_faces, LATTICE_OT_clear_faces, LATTICE_OT_select_marked, LATTICE_PT_main,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lattice_settings = PointerProperty(type=LatticeSettings)


def unregister():
    del bpy.types.Scene.lattice_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
