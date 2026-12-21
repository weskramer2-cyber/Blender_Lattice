"""Blender sidebar for generating lattice meshes from solid stock."""

from math import isclose, pi, prod, radians
from types import SimpleNamespace

import bmesh
import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, IntVectorProperty,
    PointerProperty, StringProperty,
)

from .cell_domain import MODE_PROPERTIES, ORIENTATIONS, orientation
from .cell_library import CELL_ITEMS, CELL_LABELS, GRID_CELLS, SHEET_CELLS
from .demo import create_breastplate
from .engine import build_lattice, build_lattice_steps, surface_net_enabled
from .paint_inputs import color_face_indices, material_face_indices
from .feature_edges import clear_edge_marks, detect_feature_edges, excluded_edge_indices, set_edge_marks
from . import cell_view, feedback, jobs, preview, radial_axis_view
from .radial_gizmo import LATTICE_GGT_radial_center
from .preparation_ops import (
    LATTICE_OT_clean_selections, LATTICE_OT_prepare_mesh_copy, LATTICE_OT_show_original,
    activate_object as _activate, can_prepare as _can_prepare,
)
from .solid_faces import LATTICE_OT_paint_solid_faces, PRESERVE_ATTRIBUTE, preserved_edit_faces
from .solid_picker import LATTICE_OT_pick_solid_region, set_face_marks
from .surface_inputs import MILLIMETER_UNIT_SCALE


_LARGE_STOCK_MM = 1000.0
_AXES = (("X", "X", "Local X"), ("Y", "Y", "Local Y"), ("Z", "Z", "Local Z"))


_REPEAT_MODES = (
    ("FIT", "Fit", "Enter a target pitch in mm. The grid adjusts spacing to fit whole repeats. "
                   "A target of 1 mm makes about 100 repeats across 100 mm. Periodic sheets use their base Period"),
    ("PITCH", "Fixed Pitch", "Enter the exact spacing in mm. Open boundaries can trim partial cells. "
                            "A closed wrap needs a pitch that divides its reference circumference"),
    ("COUNT", "Fixed Count", "Enter the number of repeats. The grid adjusts spacing to fit that count. "
                             "Enter 1 for one repeat across the span"),
)
_REPEAT_MODE_TOOLTIP = (
    "Fit adjusts spacing to fit whole repeats from a target pitch in mm. "
    "Fixed Pitch holds the spacing in mm. Fixed Count holds the number of repeats"
)
_PITCH_TOOLTIP = (
    "Spacing between repeats in mm. Fit adjusts this target to fit whole repeats. "
    "Fixed Pitch keeps this exact spacing. For one repeat across the span, choose Fixed Count and enter 1"
)


def _update_crop_min(settings, context):
    clamped = tuple(min(a, b - 0.001) for a, b in zip(settings.cell_crop_min, settings.cell_crop_max))
    if any(a < b - 1e-6 for a, b in zip(clamped, settings.cell_crop_min)):
        settings.cell_crop_min = clamped
    cell_view.redraw(context)


def _update_crop_max(settings, context):
    clamped = tuple(max(a + 0.001, b) for a, b in zip(settings.cell_crop_min, settings.cell_crop_max))
    if any(a > b + 1e-6 for a, b in zip(clamped, settings.cell_crop_max)):
        settings.cell_crop_max = clamped
    cell_view.redraw(context)


class LatticeSettings(bpy.types.PropertyGroup):
    show_unit_cell: BoolProperty(
        name="Show Unit Cell", default=False, options={"SKIP_SAVE"},
        description="Show and edit one repeat of the selected pattern in the viewport",
        update=lambda _settings, context: cell_view.redraw(context),
    )
    unit_cell_edit_mode: EnumProperty(
        name="Unit Cell Handles", items=(("ROTATE", "Rotate", "Rotate the cell in 90-degree steps"),
                                         ("CROP", "Crop", "Drag the cell's six crop planes")),
        default="ROTATE",
    )
    cell_orientation: IntProperty(
        name="Cell Orientation", default=0, min=0, max=len(ORIENTATIONS) - 1,
    )
    cell_crop_min: FloatVectorProperty(
        name="Crop Minimum", size=3, min=0.0, max=0.999, default=(0.0, 0.0, 0.0),
        precision=3, update=_update_crop_min,
        description="Start of the retained interval along each local cell axis",
    )
    cell_crop_max: FloatVectorProperty(
        name="Crop Maximum", size=3, min=0.001, max=1.0, default=(1.0, 1.0, 1.0),
        precision=3, update=_update_crop_max,
        description="End of the retained interval along each local cell axis",
    )
    cell_crop_fit: BoolVectorProperty(
        name="Fit Crop to Span", size=3, default=(False, False, False),
        description="Stretch the retained interval on this cell-local axis to fill one repeat",
        update=lambda _settings, context: cell_view.redraw(context),
    )
    repeat_mode_x: EnumProperty(
        name="First Axis Placement", items=_REPEAT_MODES, default="FIT", description=_REPEAT_MODE_TOOLTIP,
    )
    repeat_mode_y: EnumProperty(
        name="Second Axis Placement", items=_REPEAT_MODES, default="FIT", description=_REPEAT_MODE_TOOLTIP,
    )
    repeat_mode_z: EnumProperty(
        name="Third Axis Placement", items=_REPEAT_MODES, default="FIT", description=_REPEAT_MODE_TOOLTIP,
    )
    axis_repeat_count: IntVectorProperty(
        name="Repeat Count", size=3, min=1, max=12000, default=(1, 1, 1),
        description="Number of repeats across the unshifted grid span. Enter 1 to fill it with one repeat. "
                    "The grid calculates the spacing from the span and count",
    )
    cell: EnumProperty(
        name="Lattice",
        items=CELL_ITEMS,
        default="BCC",
    )
    cell_size_mm: FloatProperty(
        name="Cell Size", description="Target pitch. Cells are fitted evenly to the available span",
        default=26.0, min=0.1, soft_max=80.0, precision=2,
    )
    xyz_node_ratio: FloatProperty(
        name="Node Ratio", default=0.34, min=0.05, max=0.95, precision=2,
        description="Size of the octahedral junction relative to the cell",
    )
    twisted_square_ratio: FloatProperty(
        name="Outer/Inner Ratio", default=2.0, min=1.42, soft_max=6.0, precision=2,
        description="Ratio of the cell width to the width of its rotated square frames",
    )
    twisted_square_rotation: FloatProperty(
        name="Inner Rotation", default=radians(40), min=0.0, max=pi / 2, subtype="ANGLE",
    )
    twisted_square_stretch: FloatProperty(
        name="Vertical Stretch", default=0.75, min=0.05, max=0.95, precision=2,
        description="Distance between the interior frames relative to the cell height",
    )
    schwartz_weights: FloatVectorProperty(
        name="Schwartz Weights", size=2, default=(1.0, 1.0), min=0.05, soft_max=3.0,
        description="Cosine weights along X and Y relative to Z",
    )
    mapping: EnumProperty(
        name="Grid",
        items=(("CONTOUR", "Straight Depth",
                "Fit the depth layers to the front and back surfaces and keep the depth lines parallel to the pad axis"),
               ("CARTESIAN", "Cartesian", "Fit a straight grid to the bounding box and trim the beams at the solid surface"),
               ("NORMAL_FLOW", "Normal-Aligned Depth",
                "Fit the depth layers to the front and back surfaces and bend the depth lines to meet the selected face normals"),
               ("RADIAL", "Radial Depth",
                "Wrap the grid around a cylinder axis and fit each radial column to the inner and outer shell surfaces"),
               ("SPHERICAL", "Spherical Depth",
                "Project from a fitted sphere center and follow the inner and outer surfaces of a dome shell")),
        default="CONTOUR",
    )
    depth_axis: EnumProperty(
        name="Pad Depth Axis", items=_AXES, default="Y",
        description="Object-local axis through the pad thickness. Sets the front and back for netting and the axis of grid rotation",
    )
    radial_axis: EnumProperty(
        name="Cylinder Axis", items=_AXES, default="Z",
        description="Object-local axis along the length of the wraparound shell",
    )
    radial_edit_axis: BoolProperty(
        name="Edit Cylinder Axis", default=False,
        description="Show the fitted centerline and drag its two transverse offsets in the viewport",
    )
    radial_offset_mm: FloatVectorProperty(
        name="Center Offset", size=2, soft_min=-50.0, soft_max=50.0, precision=2,
        description="Move the automatically fitted centerline in the two transverse object axes",
    )
    radial_pitch_mm: FloatVectorProperty(
        name="Radial Grid Pitch", size=3, min=0.0, soft_max=100.0, precision=2,
        description=_PITCH_TOOLTIP + ". Zero uses Cell Size. Arc spacing is measured at the fitted reference radius",
    )
    spherical_pole: EnumProperty(
        name="Crown Direction",
        items=(("AUTO", "Automatic", "Aim the grid toward the dome opposite its opening"),
               *((f"{sign}{axis}", f"{sign}{axis}", f"Point the grid toward local {sign}{axis}")
                 for axis in "XYZ" for sign in "+-")),
        default="AUTO",
    )
    spherical_offset_mm: FloatVectorProperty(
        name="Center Offset", size=3, soft_min=-50.0, soft_max=50.0, precision=2,
        description="Move the fitted sphere center along the source's local axes",
    )
    spherical_pitch_mm: FloatVectorProperty(
        name="Spherical Grid Pitch", size=3, min=0.0, soft_max=100.0, precision=2,
        description=_PITCH_TOOLTIP + ". Zero uses Cell Size. Crown spacing is measured at the fitted reference radius",
    )
    normal_alignment: EnumProperty(
        name="Align Depth To",
        items=(("BOTH", "Both Faces", "Align each end of the depth line to its surface normal"),
               ("FRONT", "Front Face", "Align at the negative end of the depth axis"),
               ("BACK", "Back Face", "Align at the positive end of the depth axis")),
        default="BOTH",
    )
    grid_pitch_mm: FloatVectorProperty(
        name="Axis Pitch", size=3, min=0.0, soft_max=100.0, default=(0.0, 0.0, 0.0), precision=2,
        description=_PITCH_TOOLTIP + ". Zero uses Cell Size for beams or Period for periodic sheets",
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
    tpms_period_mm: FloatProperty(
        name="Period", default=26.0, min=0.1, soft_max=80.0, precision=2,
        description="Distance in millimeters over which the surface repeats on each axis",
    )
    tpms_wall_mm: FloatProperty(
        name="Wall Thickness", default=4.0, min=0.1, soft_max=20.0, precision=2,
        description="Approximate full thickness of the lattice wall in millimeters",
    )
    workflow_step: EnumProperty(
        name="Workflow",
        items=(("PREPARE", "Prepare Solid", "Pick faces and edges on the source solid"),
               ("LATTICE", "Lattice", "Set the grid and beams, preview, and generate")),
        default="PREPARE",
    )
    prepare_face_angle: FloatProperty(
        name="Face Angle", subtype="ANGLE", min=0.0, max=pi, default=radians(20.0),
        description="Maximum normal deviation for connected polygons in a picked face patch",
    )
    prepare_normal_smoothing: FloatProperty(
        name="Normal Smoothing", subtype="ANGLE", min=0.0, max=radians(40.0), default=radians(12.0),
        description="Reduce triangle-normal noise when picking face regions. Zero uses the facet normals",
    )
    cleanup_target: EnumProperty(
        name="Cleanup Target",
        items=(("BOTH", "Both", "Clean the selected faces and beam edges"),
               ("FACE", "Faces", "Clean only the selected faces"),
               ("EDGE", "Edges", "Clean only the marked beam edges")),
        default="BOTH",
    )
    cleanup_size_mm: FloatProperty(
        name="Cleanup Size", min=0.01, soft_max=25.0, default=8.0, precision=2,
        description="Maximum size of small face holes, stray marks, and aligned edge gaps to clean",
    )
    prep_options: BoolProperty(name="Preparation Settings", default=False)
    prep_weld_mm: FloatProperty(
        name="Weld Distance", min=0.0, soft_max=0.5, default=0.01, precision=3,
        description="Join duplicate and near-coincident vertices along open mesh seams",
    )
    prep_planar_mm: FloatProperty(
        name="Planar Tolerance", min=0.0, soft_max=1.0, default=0.05, precision=3,
        description="Merge connected facets that stay this close to one plane",
    )
    prep_planar_angle: FloatProperty(
        name="Planar Angle", subtype="ANGLE", min=0.0, max=radians(15.0), default=radians(5.0),
        description="Maximum normal deviation from a planar patch before retaining a boundary",
    )
    prep_max_edge_mm: FloatProperty(
        name="Target Edge", min=0.0, soft_max=30.0, default=0.0, precision=2,
        description="Refine coarse triangles on the working copy. Zero keeps consolidated planar patches",
    )
    feature_angle: FloatProperty(
        name="Edge Angle", subtype="ANGLE", min=radians(1.0), max=pi, default=radians(40.0),
        description="Minimum normal turn across a sharp edge or rounded fillet",
    )
    feature_reach_mm: FloatProperty(
        name="Fillet Reach", min=0.0, soft_max=30.0, default=10.0, precision=2,
        description="Maximum cross-section distance in millimeters for detecting turns across rounded edges",
    )
    show_hidden_edge_marks: BoolProperty(
        name="Show Hidden Edge Marks", default=False,
        description="Show beam-edge marks on the back side through the stock in Prepare Solid",
    )
    use_edge_beams: BoolProperty(
        name="Include Marked Edges", default=True,
        description="Convert the source's marked edges to beams before trimming",
    )
    edge_beam_diameter_mm: FloatProperty(name="Edge Diameter", min=0.1, soft_max=20.0, default=2.5, precision=2)
    auto_preview: BoolProperty(
        name="Auto Preview", default=True,
        description="Refresh lightweight previews after changes. Large jobs wait for Update Preview",
    )
    preview_mode: EnumProperty(
        name="Preview",
        items=(("GRID", "Grid", "Show the mapped cell guide before final boundary trimming"),
               ("BEAMS", "Beams", "Show the clipped beam, net, and marked edge centerlines")),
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
        default="UNIFORM",
    )
    diameter_mm: FloatProperty(
        name="Diameter", description="Beam diameter at the start of the range",
        default=2.5, min=0.1, soft_max=20.0, precision=2,
    )
    end_diameter_mm: FloatProperty(
        name="End Diameter", description="Beam diameter at the positive end of the axis or at weight 1",
        default=2.5, min=0.1, soft_max=20.0, precision=2,
    )
    gradient_axis: EnumProperty(name="Gradient Axis", items=_AXES, default="Z")
    weight_group: StringProperty(name="Vertex Group")
    surface_net: BoolProperty(
        name="Surface Net", default=True,
        description="Join shared beam nodes on the front and back fitted layers with a net",
    )
    cartesian_surface_net: BoolProperty(
        name="Surface Net", default=False,
        description="Connect beam ends at the front and back. Cartesian projects the beam pattern; Voronoi connects nearby exposed ends",
    )
    net_diameter_mm: FloatProperty(
        name="Net Diameter", default=2.5, min=0.1, soft_max=20.0, precision=2,
    )
    preserve_depth_mm: FloatProperty(
        name="Solid Face Depth", description="Thickness inward from kept faces and the separate surface mesh",
        default=2.5, min=0.0, soft_max=20.0, precision=2,
    )
    imported_surface_mode: EnumProperty(
        name="Mark From",
        items=(("MATERIAL", "Material", "Use the material assigned to each imported face"),
               ("COLOR", "Paint Color", "Match a color stored on imported mesh points or corners")),
        default="MATERIAL",
    )
    imported_material_name: StringProperty(name="Material")
    imported_color_attribute: StringProperty(name="Color Attribute")
    imported_surface_color: FloatVectorProperty(
        name="Keep Color", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
        default=(1.0, 0.0, 0.0), description="Match this imported RGB color",
    )
    imported_color_tolerance: FloatProperty(
        name="Color Tolerance", min=0.0, max=1.0, default=0.04, precision=3,
        description="Maximum difference in each RGB channel, from zero to one",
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
        name="Voxel Size", description="Zero uses automatic resolution. The thinnest beam or sheet wall determines the usable resolution",
        default=0.0, min=0.0, soft_max=5.0, precision=2,
    )


def _source_object(active):
    if active is not None and active.type == "MESH":
        if "lattice_source_object" in active:
            source = active.get("lattice_source_object")
            if isinstance(source, bpy.types.Object):
                return source
        return active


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


class _LatticeJobOperator:
    def _start_job(self, context, title, steps):
        self._job = jobs.start(context.window, context.area, context.scene, title, steps, schedule=False)
        if self._job is None:
            self.report({"WARNING"}, "A lattice job is already running.")
            return {"CANCELLED"}
        if not context.window_manager.modal_handler_add(self):
            jobs.cancel(self._job)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        job = self._job
        if job.status == "RUNNING":
            if event.type == "ESC" and event.value == "PRESS":
                jobs.cancel(job)
            elif event.type == "TIMER":
                jobs.advance(job)

        if job.status == "RUNNING":
            return {"RUNNING_MODAL"}
        if job.status == "ERROR":
            self.report({"ERROR"}, job.error)
        return {"FINISHED"} if job.status == "FINISHED" else {"CANCELLED"}

    def cancel(self, context):
        job = getattr(self, "_job", None)
        if job is not None:
            jobs.cancel(job)


def _snapshot_settings(settings):
    values = {}
    for prop in settings.bl_rna.properties:
        if prop.identifier != "rna_type":
            value = getattr(settings, prop.identifier)
            values[prop.identifier] = tuple(value) if getattr(prop, "is_array", False) else value
    return SimpleNamespace(**values)


class LATTICE_OT_generate(_LatticeJobOperator, bpy.types.Operator):
    bl_idname = "lattice.generate"
    bl_label = "Generate Lattice"
    bl_description = "Bake a watertight lattice mesh and hide the stock in the viewport"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        source = _source_object(context.active_object)
        return (jobs.active() is None and context.mode == "OBJECT" and source is not None
                and context.view_layer.objects.get(source.name) is not None)

    def invoke(self, context, event):
        if bpy.app.background or context.window is None or context.area is None:
            return self.execute(context)
        active = context.active_object
        source = _source_object(active)
        settings = _snapshot_settings(context.scene.lattice_settings)
        return self._start_job(context, "Generating lattice", self._generate_steps(context, active, source, settings))

    def _generate_steps(self, context, active, source, settings):
        result = yield from build_lattice_steps(context, source, settings)
        self._finish_bake(context, active, source, settings, result)

    def execute(self, context):
        active = context.active_object
        source = _source_object(active)
        settings = context.scene.lattice_settings
        try:
            result = build_lattice(context, source, settings)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._finish_bake(context, active, source, settings, result)
        return {"FINISHED"}

    def _finish_bake(self, context, active, source, settings, result):
        _activate(context, result)
        source.hide_set(True)
        if active != source:
            active.hide_set(True)
        preview.clear_preview(context)
        requested = settings.voxel_size_mm
        applied = result["lattice_voxel_mm"]
        if result["lattice_cell"] in SHEET_CELLS:
            self.report({"INFO"}, f"{CELL_LABELS[result['lattice_cell']]} generated at {applied:.3g} mm sampling.")
        elif requested > applied + 1e-6:
            self.report({"INFO"}, f"Used {applied:.3g} mm voxels to resolve the thinnest beam.")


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


class LATTICE_OT_find_feature_edges(bpy.types.Operator):
    bl_idname = "lattice.find_feature_edges"
    bl_label = "Find Feature Edges"
    bl_description = "Add sharp edges and fillet ridges detected with the current angle and reach"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _can_prepare(context)

    def execute(self, context):
        source = context.active_object
        settings = context.scene.lattice_settings
        scale = 1000.0 * context.scene.unit_settings.scale_length
        transform = (source.matrix_world.to_3x3() * scale).to_4x4()
        try:
            candidates = detect_feature_edges(source.data, settings.feature_angle, settings.feature_reach_mm,
                                              transform=transform)
            candidates -= excluded_edge_indices(source.data)
            added = set_edge_marks(source.data, candidates)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        preview.invalidate(context)
        preview.update_preparation(context, source, settings)
        self.report({"INFO"}, f"Found {len(candidates):,} edges and added {added:,} new marks.")
        return {"FINISHED"}


class LATTICE_OT_clear_preparation(bpy.types.Operator):
    bl_idname = "lattice.clear_preparation"
    bl_label = "Clear Marks"
    bl_description = "Clear all marks of the chosen type on the source mesh"
    bl_options = {"REGISTER", "UNDO"}

    target: EnumProperty(items=(("FACE", "Faces", "Clear explicit face marks"),
                                ("EDGE", "Edges", "Clear beam edge marks")))

    @classmethod
    def poll(cls, context):
        return _can_prepare(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        source = context.active_object
        mesh = source.data
        if self.target == "FACE":
            set_face_marks(mesh, range(len(mesh.polygons)), marked=False)
        else:
            clear_edge_marks(mesh)
        preview.invalidate(context)
        preview.update_preparation(context, source, context.scene.lattice_settings)
        return {"FINISHED"}


class LATTICE_OT_use_millimeter_coordinates(bpy.types.Operator):
    bl_idname = "lattice.use_millimeter_coordinates"
    bl_label = "Use Millimeter Coordinates"
    bl_description = "Set the scene to one millimeter per Blender unit without moving or rescaling meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return jobs.active() is None and context.mode == "OBJECT"

    def execute(self, context):
        units = context.scene.unit_settings
        units.system = "METRIC"
        units.scale_length = MILLIMETER_UNIT_SCALE
        units.length_unit = "MILLIMETERS"
        return {"FINISHED"}


class LATTICE_OT_preview(_LatticeJobOperator, bpy.types.Operator):
    bl_idname = "lattice.preview"
    bl_label = "Update Preview"
    bl_description = "Show the selected grid or beam preview and estimate the mesh size"

    @classmethod
    def poll(cls, context):
        return LATTICE_OT_generate.poll(context)

    def invoke(self, context, event):
        if bpy.app.background or context.window is None or context.area is None:
            return self.execute(context)
        source = _source_object(context.active_object)
        steps = preview.update_preview_steps(context, source, context.scene.lattice_settings)
        return self._start_job(context, "Updating preview", steps)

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


class LATTICE_OT_mark_imported_surfaces(bpy.types.Operator):
    bl_idname = "lattice.mark_imported_surfaces"
    bl_label = "Add Imported Marks"
    bl_description = "Mark the imported faces that match the selected material or paint color"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return jobs.active() is None and _can_prepare(context)

    def execute(self, context):
        source = context.active_object
        mesh = source.data
        settings = context.scene.lattice_settings
        try:
            if settings.imported_surface_mode == "MATERIAL":
                matches = material_face_indices(mesh, source, settings.imported_material_name)
            else:
                attribute = settings.imported_color_attribute
                if not attribute and mesh.color_attributes.active_color is not None:
                    attribute = mesh.color_attributes.active_color.name
                matches = color_face_indices(mesh, attribute, settings.imported_surface_color,
                                             settings.imported_color_tolerance)
            marked = set_face_marks(mesh, matches)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        if not matches:
            self.report({"INFO"}, "No faces match the selected material or color.")
            return {"CANCELLED"}
        if marked:
            preview.invalidate(context)
            preview.update_preparation(context, source, settings)
        self.report({"INFO"}, f"Matched {len(matches):,} faces. Added {marked:,} solid marks.")
        return {"FINISHED"}


def _valid_surface_patch(source, candidate):
    return candidate is not None and candidate != source and candidate.type == "MESH" and candidate.data != source.data


def _surface_patch_changed(source, context):
    preview.invalidate(context)


def _properties(layout):
    layout.use_property_split = True
    layout.use_property_decorate = False


def _draw_preparation(layout, context, source, settings):
    if source is None:
        layout.label(text="Select a closed mesh solid.", icon="INFO")
        layout.operator("lattice.add_breastplate", icon="ADD")
        return
    if context.active_object != source:
        layout.label(text="Show the source solid to pick its faces and edges.", icon="INFO")
        return

    header, imported = layout.panel("mesh_preparation", default_closed=True)
    header.label(text="Mesh Preparation", icon="MESH_DATA")
    if imported is not None:
        if isinstance(source.get("lattice_prepared_from"), bpy.types.Object):
            before = source.get("lattice_prepared_input_faces", 0)
            after = source.get("lattice_prepared_output_faces", 0)
            imported.label(text=f"Prepared copy · {before:,} to {after:,} faces")
            imported.operator("lattice.show_original")
        imported.prop(settings, "prep_options", toggle=True)
        if settings.prep_options:
            imported.prop(settings, "prep_weld_mm", text="Weld (mm)")
            imported.prop(settings, "prep_planar_mm", text="Planar Tol. (mm)")
            imported.prop(settings, "prep_planar_angle")
            imported.prop(settings, "prep_max_edge_mm", text="Target Edge (mm)")
        imported.operator("lattice.prepare_mesh_copy", icon="MOD_REMESH")

    state = preview.preparation_state(context, source)
    faces = layout.box()
    faces.label(text="Faces to Keep Solid", icon="FACESEL")
    faces.prop(settings, "prepare_face_angle")
    faces.prop(settings, "prepare_normal_smoothing")
    row = faces.row(align=True)
    row.operator("lattice.pick_solid_region", text="Pick Face Patches").target = "FACE"
    row.operator("lattice.clear_preparation", text="", icon="TRASH").target = "FACE"
    if state is not None:
        faces.label(text=f"Orange · {state.solid_faces:,} marked faces")
    if settings.solid_weight_group:
        faces.prop_search(settings, "solid_weight_group", source, "vertex_groups", text="Legacy Mask")

    header, painted = layout.panel("imported_surface_color", default_closed=True)
    header.label(text="Imported Surface Color", icon="MATERIAL")
    if painted is not None:
        painted.row(align=True).prop(settings, "imported_surface_mode", expand=True)
        if settings.imported_surface_mode == "MATERIAL":
            painted.prop_search(settings, "imported_material_name", source, "material_slots")
        else:
            painted.prop_search(settings, "imported_color_attribute", source.data, "attributes")
            painted.prop(settings, "imported_surface_color")
            painted.prop(settings, "imported_color_tolerance")
        painted.operator("lattice.mark_imported_surfaces")

    header, separate = layout.panel("separate_surface_mesh", default_closed=source.lattice_surface_patch is None)
    header.label(text="Separate Surface Mesh", icon="MESH_DATA")
    if separate is not None:
        separate.prop(source, "lattice_surface_patch")
        if state is not None and state.patch_faces:
            separate.label(text=f"Amber · {state.patch_faces:,} imported surface faces")

    edges = layout.box()
    edges.label(text="Edges to Turn into Beams", icon="EDGESEL")
    edges.prop(settings, "feature_angle")
    edges.prop(settings, "feature_reach_mm", text="Fillet Reach (mm)")
    edges.operator("lattice.find_feature_edges", text="Find Feature Edges")
    row = edges.row(align=True)
    row.operator("lattice.pick_solid_region", text="Pick Edges").target = "EDGE"
    row.operator("lattice.clear_preparation", text="", icon="TRASH").target = "EDGE"
    edges.prop(settings, "show_hidden_edge_marks")
    if state is not None:
        edges.label(text=f"Purple · {state.edge_count:,} marked edges")

    cleanup = layout.box()
    cleanup.label(text="Selection Cleanup", icon="BRUSH_DATA")
    cleanup.row(align=True).prop(settings, "cleanup_target", expand=True)
    cleanup.prop(settings, "cleanup_size_mm", text="Cleanup Size (mm)")
    cleanup.operator("lattice.clean_selections")

    next_step = layout.operator("wm.context_set_enum", text="Continue to Lattice", icon="FORWARD")
    next_step.data_path = "scene.lattice_settings.workflow_step"
    next_step.value = "LATTICE"


def _stock_dimensions_mm(source, units):
    return tuple(dimension * (1000.0 * units.scale_length) for dimension in source.dimensions)


def _draw_stock_size(layout, source, units):
    dimensions = _stock_dimensions_mm(source, units)
    size = " × ".join(f"{value:,.4g}" for value in dimensions)
    layout.label(text=f"Stock · {size} mm")
    longest = max(dimensions)
    if longest > _LARGE_STOCK_MM:
        box = layout.box()
        alert = box.row()
        alert.alert = True
        alert.label(text=f"Stock is {longest / 1000.0:.3g} m across", icon="ERROR")
        box.label(text="Check scene units before generating.")
        if not isclose(units.scale_length, MILLIMETER_UNIT_SCALE, rel_tol=1e-6):
            box.operator("lattice.use_millimeter_coordinates")


class LATTICE_PT_main(bpy.types.Panel):
    bl_label = "Lattice"
    bl_idname = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lattice"

    def draw(self, context):
        layout = self.layout
        layout.enabled = jobs.active() is None
        settings = context.scene.lattice_settings
        _properties(layout)
        if context.mode != "OBJECT":
            layout.operator("object.mode_set", text="Return to Object Mode").mode = "OBJECT"
            return
        workflow = layout.row(align=True)
        workflow.use_property_split = False
        workflow.prop_enum(settings, "workflow_step", "PREPARE")
        workflow.prop_enum(settings, "workflow_step", "LATTICE")
        source = _source_object(context.active_object)
        if source is not None:
            layout.label(text=source.name, icon="MESH_DATA")
            _draw_stock_size(layout, source, context.scene.unit_settings)
            if source != context.active_object:
                layout.operator("lattice.show_source")
        if settings.workflow_step == "PREPARE":
            _draw_preparation(layout, context, source, settings)
            return
        if source is None:
            layout.label(text="Select a closed mesh solid.", icon="INFO")
            layout.operator("lattice.add_breastplate", icon="ADD")
            return

        uses_grid = settings.cell in GRID_CELLS
        layout.prop(settings, "cell")
        if settings.cell == "VORONOI":
            layout.prop(settings, "voronoi_seed")
            layout.prop(settings, "cell_size_mm", text="Site Spacing (mm)")
        elif settings.cell in SHEET_CELLS:
            layout.prop(settings, "tpms_period_mm", text="Period (mm)")
            layout.prop(settings, "tpms_wall_mm", text="Wall Thickness (mm)")
            if settings.cell == "SCHWARTZ":
                layout.prop(settings, "schwartz_weights", text="X / Y Weights")
        else:
            layout.prop(settings, "cell_size_mm", text="Cell Size (mm)")
            if settings.cell == "XYZ_CROSS":
                layout.prop(settings, "xyz_node_ratio")
            elif settings.cell == "TWISTED_SQUARE":
                layout.prop(settings, "twisted_square_ratio")
                layout.prop(settings, "twisted_square_rotation")
                layout.prop(settings, "twisted_square_stretch")
        row = layout.row()
        row.enabled = uses_grid
        row.prop(settings, "mapping")
        if uses_grid and settings.mapping == "RADIAL":
            layout.prop(settings, "radial_axis")
        elif uses_grid and settings.mapping == "SPHERICAL":
            layout.prop(settings, "spherical_pole")
        elif uses_grid and settings.mapping in {"CONTOUR", "NORMAL_FLOW"}:
            layout.prop(settings, "depth_axis")
            if settings.mapping == "NORMAL_FLOW":
                layout.prop(settings, "normal_alignment")


def _lattice_panel_source(context):
    if context.mode == "OBJECT" and context.scene.lattice_settings.workflow_step == "LATTICE":
        return _source_object(context.active_object)
    return None


def _grid_directions(settings):
    if settings.cell in SHEET_CELLS:
        return ("X", "Y", "Z"), "grid_pitch_mm"
    if settings.mapping == "RADIAL":
        return ("Wall", "Arc", "Axial"), "radial_pitch_mm"
    if settings.mapping == "SPHERICAL":
        return ("Wall", "U", "V"), "spherical_pitch_mm"
    return ("X", "Y", "Z"), "grid_pitch_mm"


class LATTICE_PT_cell_editor(bpy.types.Panel):
    bl_label = "Unit Cell"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return _lattice_panel_source(context) is not None

    def draw(self, context):
        settings = context.scene.lattice_settings
        layout = self.layout
        layout.enabled = jobs.active() is None
        layout.prop(settings, "show_unit_cell", toggle=True, icon="CUBE")
        if not settings.show_unit_cell:
            return
        if settings.cell == "VORONOI":
            layout.label(text="Site pattern sample · irregular spacing", icon="INFO")
            return
        layout.row(align=True).prop(settings, "unit_cell_edit_mode", expand=True)
        if not context.space_data.show_gizmo:
            layout.label(text="Turn on viewport gizmos to drag the handles.", icon="INFO")
        labels, _ = _grid_directions(settings)
        if settings.unit_cell_edit_mode == "ROTATE":
            row = layout.row(align=True)
            for axis, label in enumerate(labels):
                row.operator("lattice.rotate_cell", text=f"{label} +90°").axis = axis
            row.operator("lattice.rotate_cell", text="", icon="LOOP_BACK").reset = True
            axes = orientation(settings)
            label = "   ".join(f"{name} {'+' if axis > 0 else '-'}{'XYZ'[abs(axis)-1]}"
                              for name, axis in zip(labels, axes))
            layout.label(text=label)
        else:
            for axis, label in enumerate("XYZ"):
                row = layout.row(align=True)
                row.label(text=label)
                row.prop(settings, "cell_crop_min", index=axis, text="Min", slider=True)
                row.prop(settings, "cell_crop_max", index=axis, text="Max", slider=True)
                row.prop(settings, "cell_crop_fit", index=axis, text="Fit", toggle=True)
            if any(settings.cell_crop_fit):
                layout.label(text="Rotate shows the fitted cell.", icon="INFO")


class LATTICE_PT_grid(bpy.types.Panel):
    bl_label = "Grid Placement"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return (_lattice_panel_source(context) is not None
                and context.scene.lattice_settings.cell != "VORONOI")

    def draw(self, context):
        settings = context.scene.lattice_settings
        layout = self.layout
        layout.enabled = jobs.active() is None
        labels, pitch_property = _grid_directions(settings)
        for i, (label, mode_property) in enumerate(zip(labels, MODE_PROPERTIES)):
            row = layout.row(align=True)
            row.label(text=label)
            row.prop(settings, mode_property, text="")
            mode = getattr(settings, mode_property)
            if mode == "COUNT":
                row.prop(settings, "axis_repeat_count", index=i, text="Repeats")
            elif settings.cell not in SHEET_CELLS or mode == "PITCH":
                row.prop(settings, pitch_property, index=i, text="mm")
        if settings.cell in SHEET_CELLS:
            return

        _properties(layout)
        if settings.mapping == "RADIAL":
            layout.prop(settings, "radial_edit_axis", toggle=True)
            if settings.radial_edit_axis and not context.space_data.show_gizmo:
                layout.label(text="Turn on viewport gizmos to drag the axis.", icon="INFO")
            cross_axes = (axis for axis in "XYZ" if axis != settings.radial_axis)
            for i, axis in enumerate(cross_axes):
                layout.prop(settings, "radial_offset_mm", index=i, text=f"Center {axis} Offset (mm)")
            layout.prop(settings, "grid_spin", text="Arc Phase")
            return
        if settings.mapping == "SPHERICAL":
            for i, axis in enumerate("XYZ"):
                layout.prop(settings, "spherical_offset_mm", index=i, text=f"Center {axis} Offset (mm)")
            layout.prop(settings, "grid_spin", text="Crown Rotation")
            return
        for i, axis in enumerate("XYZ"):
            if settings.mapping == "CARTESIAN" or axis != settings.depth_axis:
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
        return _lattice_panel_source(context) is not None and context.scene.lattice_settings.cell not in SHEET_CELLS

    def draw(self, context):
        settings = context.scene.lattice_settings
        source = _source_object(context.active_object)
        layout = self.layout
        layout.enabled = jobs.active() is None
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
        if settings.cell == "VORONOI" or settings.mapping == "CARTESIAN":
            layout.prop(settings, "cartesian_surface_net")
            if settings.cartesian_surface_net:
                layout.prop(settings, "depth_axis", text="Net Depth Axis")
        else:
            layout.prop(settings, "surface_net")
        if surface_net_enabled(settings):
            layout.prop(settings, "net_diameter_mm", text="Net Diameter (mm)")


class LATTICE_PT_prepared_features(bpy.types.Panel):
    bl_label = "Solid Faces and Edge Beams"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _lattice_panel_source(context) is not None

    def draw(self, context):
        settings = context.scene.lattice_settings
        layout = self.layout
        layout.enabled = jobs.active() is None
        _properties(layout)
        layout.prop(settings, "preserve_depth_mm", text="Solid Depth (mm)")
        layout.prop(settings, "use_edge_beams")
        if settings.use_edge_beams:
            layout.prop(settings, "edge_beam_diameter_mm", text="Edge Diameter (mm)")


class LATTICE_PT_mesh(bpy.types.Panel):
    bl_label = "Mesh Output"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _lattice_panel_source(context) is not None

    def draw(self, context):
        settings = context.scene.lattice_settings
        source = _source_object(context.active_object)
        layout = self.layout
        layout.enabled = jobs.active() is None
        _properties(layout)
        if settings.cell not in SHEET_CELLS:
            layout.prop(settings, "mesh_method")
        step_label = "Sampling Step (mm)" if settings.cell in SHEET_CELLS else "Voxel Size (mm)"
        layout.prop(settings, "voxel_size_mm", text=step_label)
        if settings.cell not in SHEET_CELLS and settings.mesh_method != "DENSE":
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


class LATTICE_PT_preview_output(bpy.types.Panel):
    bl_label = "Preview and Generate"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return _lattice_panel_source(context) is not None

    def draw(self, context):
        job = jobs.active()
        if job is not None:
            progress = self.layout.box()
            progress.label(text=job.title, icon="TIME")
            progress.progress(factor=job.fraction, type="BAR", text=job.phase)

        layout = self.layout.column()
        layout.enabled = job is None
        _properties(layout)
        settings = context.scene.lattice_settings
        source = _lattice_panel_source(context)
        if source.lattice_surface_patch is not None:
            units = context.scene.unit_settings
            layout.prop(units, "scale_length", text="Scene Unit Scale")
            if not isclose(units.scale_length, MILLIMETER_UNIT_SCALE, rel_tol=1e-6):
                layout.operator("lattice.use_millimeter_coordinates")
        uses_grid = settings.cell in GRID_CELLS
        if uses_grid:
            layout.row(align=True).prop(settings, "preview_mode", expand=True)
        layout.prop(settings, "auto_preview")
        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        row.operator("lattice.preview", text="Update Preview", icon="HIDE_OFF")
        state, stale = preview.preview_state(context, source)
        if state is not None:
            row.operator("lattice.clear_preview", text="", icon="X")
        notice = preview.auto_notice(context, source, settings)
        if notice:
            layout.label(text=notice, icon="INFO")
        elif state is not None and stale and not settings.auto_preview:
            layout.label(text="Preview out of date.", icon="INFO")
        elif state is not None and not stale:
            if settings.cell in SHEET_CELLS:
                layout.label(text="Teal · shaded surface preview")
            elif settings.cell == "VORONOI":
                layout.label(text=f"{prod(state.counts):,} sites  ·  {state.segments:,} segments")
            else:
                summary = "  ".join(f"{axis} {value}" for axis, value in zip(state.labels, state.counts))
                layout.label(text=f"{summary}  ·  {state.segments:,} segments")
            if state.pitches:
                pitch = "  ".join(f"{axis} {value:.3g}" for axis, value in zip(state.labels, state.pitches))
                layout.label(text=f"Pitch (mm) · {pitch}")
            low, high = state.triangle_range
            if settings.cell in SHEET_CELLS:
                layout.label(text=f"Final estimate · {low:,}–{high:,} triangles")
                label = "Automatic starts at" if settings.voxel_size_mm == 0.0 else "Sampling step"
                layout.label(text=f"{label} {state.voxel:.3g} mm")
            else:
                layout.label(text=f"Estimated {low:,}–{high:,} triangles")
                layout.label(text=f"{state.voxel:.3g} mm generation voxel · {state.method.lower()}")
            if not context.space_data.overlay.show_overlays:
                layout.label(text="Turn on overlays to see the preview.", icon="INFO")
            if state.radial_center is not None:
                cross_axes = (axis for axis in "XYZ" if axis != settings.radial_axis)
                center = "  ".join(f"{axis} {value:.3g}" for axis, value in zip(cross_axes, state.radial_center))
                layout.label(text=f"Center · {center} mm")
            if state.spherical_center is not None:
                center = "  ".join(f"{axis} {value:.3g}" for axis, value in zip("XYZ", state.spherical_center))
                layout.label(text=f"Sphere center · {center} mm")
            if "depth" in state.geometries:
                layout.label(text="Cyan · through-thickness grid lines")
            if len(state.geometries.get("net", ())):
                shell = uses_grid and settings.mapping in {"RADIAL", "SPHERICAL"}
                label = "inner and outer surface net" if shell else "front and back surface net"
                layout.label(text=f"Gold · {label}")
            if len(state.geometries.get("patch", ())):
                layout.label(text="Amber · imported surface mesh")
            if state.edge_count and len(state.geometries.get("edges", ())):
                layout.label(text=f"Purple · {state.edge_count:,} edge beams")

        row = layout.row()
        row.operator_context = "INVOKE_DEFAULT"
        row.operator("lattice.generate", icon="MOD_BUILD")


_CLASSES = (
    feedback.LATTICE_OT_open_feedback,
    LatticeSettings, LATTICE_OT_breastplate, LATTICE_OT_generate, LATTICE_OT_show_source,
    LATTICE_OT_mark_faces, LATTICE_OT_clear_faces, LATTICE_OT_select_marked,
    LATTICE_OT_paint_solid_faces, LATTICE_OT_pick_solid_region, LATTICE_OT_find_feature_edges,
    LATTICE_OT_clear_preparation, LATTICE_OT_clean_selections, LATTICE_OT_prepare_mesh_copy,
    LATTICE_OT_show_original, LATTICE_OT_use_millimeter_coordinates, LATTICE_OT_preview,
    LATTICE_OT_clear_preview, LATTICE_OT_mark_imported_surfaces, cell_view.LATTICE_OT_rotate_cell,
    LATTICE_PT_main, LATTICE_PT_cell_editor, LATTICE_PT_grid, LATTICE_PT_beams, LATTICE_PT_prepared_features,
    LATTICE_PT_mesh, LATTICE_PT_preview_output, LATTICE_GGT_radial_center, cell_view.LATTICE_GGT_cell_editor,
    feedback.LATTICE_PT_feedback,
)


@persistent
def _migrate_preview_modes(_=None):
    if not hasattr(bpy.data, "scenes"):
        return 0.15
    for scene in bpy.data.scenes:
        settings = scene.lattice_settings
        if settings.get("preview_mode") in (2, "VOXELS"):
            settings.preview_mode = "BEAMS"


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lattice_settings = PointerProperty(type=LatticeSettings)
    bpy.types.Object.lattice_surface_patch = PointerProperty(
        name="Surface Mesh", type=bpy.types.Object, poll=_valid_surface_patch,
        description="An aligned open mesh containing the surfaces to thicken inward",
        update=_surface_patch_changed,
    )
    bpy.app.timers.register(_migrate_preview_modes, first_interval=0.1)
    bpy.app.handlers.load_post.append(_migrate_preview_modes)
    jobs.register()
    preview.register()
    radial_axis_view.register()
    cell_view.register()


def unregister():
    cell_view.unregister()
    radial_axis_view.unregister()
    jobs.unregister()
    preview.unregister()
    bpy.app.handlers.load_post.remove(_migrate_preview_modes)
    if bpy.app.timers.is_registered(_migrate_preview_modes):
        bpy.app.timers.unregister(_migrate_preview_modes)
    del bpy.types.Object.lattice_surface_patch
    del bpy.types.Scene.lattice_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
