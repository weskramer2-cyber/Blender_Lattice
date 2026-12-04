"""Viewport translation handles for the radial grid centerline."""

import bpy

from . import radial_axis_view


_AXIS_COLORS = ((0.95, 0.28, 0.24), (0.36, 0.86, 0.29), (0.28, 0.58, 1.0))


class _CenterOffset:
    def __init__(self, index):
        self.index = index
        self.world_offset = 0.0

    def anchor(self, scene, mm_per_unit):
        self.scene = scene
        self.mm_per_unit = mm_per_unit
        self.start_mm = scene.lattice_settings.radial_offset_mm[self.index]
        self.start_world = self.world_offset

    def get(self):
        return self.world_offset

    def set(self, world_offset):
        distance_mm = (world_offset - self.start_world) * self.mm_per_unit
        self.scene.lattice_settings.radial_offset_mm[self.index] = self.start_mm + distance_mm
        self.world_offset = world_offset


class LATTICE_GGT_radial_center(bpy.types.GizmoGroup):
    bl_idname = "LATTICE_GGT_radial_center"
    bl_label = "Radial Grid Center"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.show_gizmo and radial_axis_view.frame(context) is not None

    def setup(self, context):
        self.arrows = []
        for index in range(2):
            target = _CenterOffset(index)
            arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
            arrow.target_set_handler("offset", get=target.get, set=target.set)
            arrow.color_highlight = (0.95, 0.98, 1.0)
            arrow.alpha = 1.0
            arrow.alpha_highlight = 1.0
            arrow.line_width = 2.0
            arrow.scale_basis = 0.8
            arrow.use_draw_modal = True
            arrow.use_undo = True
            self.arrows.append((arrow, target))

    def draw_prepare(self, context):
        frame = radial_axis_view.frame(context)
        for arrow, _ in self.arrows:
            arrow.hide = frame is None
        if frame is None:
            return
        for (arrow, target), axis, direction in zip(
            self.arrows, frame.transverse_indices, frame.directions,
        ):
            if not arrow.is_modal:
                target.anchor(context.scene, frame.mm_per_unit)
            arrow.color = _AXIS_COLORS[axis]
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            # Blender also applies the arrow's target along its local Z axis.
            basis.translation = frame.center - direction * target.world_offset
            arrow.matrix_basis = basis
