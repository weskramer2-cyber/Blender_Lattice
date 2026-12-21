"""Draw and edit a single cell in the 3D viewport."""

from functools import lru_cache
from itertools import combinations, product
from math import floor, pi
from types import SimpleNamespace

import blf
import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import region_2d_to_location_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import jobs
from .cell_domain import FULL_CROP, crop_box, fitted_crop_axes, orient, orientation, quarter_turn
from .cell_library import CELL_LABELS, SHEET_CELLS
from .graph import cell_segments
from .gyroid import sample_sheet_cell
from .voronoi import iter_voronoi


_COLORS = ((0.97, 0.37, 0.29), (0.39, 0.86, 0.40), (0.39, 0.65, 1.0))
_CORNERS = tuple(product((0.0, 1.0), repeat=3))
_BOX = tuple((a, b) for a, b in combinations(_CORNERS, 2) if sum(x != y for x, y in zip(a, b)) == 1)
_CELL_PROPERTIES = (
    "cell", "cell_orientation", "xyz_node_ratio", "twisted_square_ratio",
    "twisted_square_rotation", "twisted_square_stretch", "voronoi_seed",
    "tpms_period_mm", "tpms_wall_mm", "schwartz_weights",
)
_HANDLERS = []


def redraw(context):
    if context is not None and context.area is not None:
        context.area.tag_redraw()


def _context(context):
    scene = context.scene
    settings = getattr(scene, "lattice_settings", None)
    if (settings is None or not settings.show_unit_cell or settings.workflow_step != "LATTICE"
            or context.mode != "OBJECT" or context.area is None
            or context.region is None or context.region_data is None):
        return None
    # Anchor the editor in screen space and let the user orbit it with the view.
    region = context.region
    width = region.width
    for neighbor in context.area.regions:
        if neighbor.type == "UI" and neighbor.width > 1:
            width -= neighbor.width
            break
    if width < 170 or region.height < 245:
        return None
    radius = min(62.0, (width - 65.0) / 4.0, (region.height - 105.0) / 4.0)
    x, y = radius * 1.95 + 54, region.height - radius * 2.0 - 92
    view = context.region_data
    anchor = view.view_location
    if view.is_perspective:
        # Use a depth inside the clipping range even if the user zooms through
        # the orbit point. This depth still projects onto the same screen card.
        depth = -(view.view_matrix @ anchor).z
        space = context.space_data
        visible_depth = min(max(depth, space.clip_start * 4.0), space.clip_end * 0.5)
        if visible_depth != depth:
            anchor = view.view_matrix.inverted() @ Vector((0.0, 0.0, -visible_depth))
    center = region_2d_to_location_3d(region, view, (x, y), anchor)
    side = region_2d_to_location_3d(region, view, (x + 2 * radius, y), center)
    return settings, center, (center - side).length, (x, y, radius)


def _signature(settings):
    values = tuple(getattr(settings, key) for key in _CELL_PROPERTIES)
    placed = settings.unit_cell_edit_mode != "CROP"
    fitted = tuple(settings.cell_crop_fit) if placed else (False, False, False)
    return (*values[:-1], tuple(values[-1]), tuple(settings.cell_crop_min), tuple(settings.cell_crop_max), fitted)


@lru_cache(maxsize=4)
def _shape(signature):
    settings = SimpleNamespace(**dict(zip(
        (*_CELL_PROPERTIES, "cell_crop_min", "cell_crop_max", "cell_crop_fit"), signature)))
    if settings.cell == "VORONOI":
        points, edges = iter_voronoi((3, 3, 3), settings.voronoi_seed)
        return (), tuple(tuple(tuple(c / 3.0 for c in points[i]) for i in edge) for edge in edges), None
    if settings.cell in SHEET_CELLS:
        vertices, triangles = sample_sheet_cell(settings)
        ghost = ()
        if crop_box(settings) != FULL_CROP:
            settings.cell_crop_min, settings.cell_crop_max = FULL_CROP
            raw, faces = sample_sheet_cell(settings)
            ghost = raw[faces[:, (0, 1, 1, 2, 2, 0)]].reshape((-1, 2, 3))
        return ghost, (), vertices[triangles].reshape((-1, 3))
    solid = tuple(cell_segments(settings.cell, settings))
    ghost = tuple(cell_segments(settings.cell, settings, edited=False)) if crop_box(settings) != FULL_CROP else ()
    return ghost, solid, None


def _point(center, size, local):
    return center + size * (Vector(local) - Vector((0.5, 0.5, 0.5)))


def _draw_cell():
    context = bpy.context
    frame = _context(context)
    if frame is None:
        return
    settings, center, size, (x, y, radius) = frame
    axes = orientation(settings)
    try:
        low, high = crop_box(settings)
        if settings.unit_cell_edit_mode != "CROP":
            fitted = fitted_crop_axes(settings, (low, high))
            low = tuple(0.0 if fit else value for fit, value in zip(fitted, low))
            high = tuple(1.0 if fit else value for fit, value in zip(fitted, high))
        ghost, solid, triangles = _shape(_signature(settings))
    except (ValueError, RuntimeError):
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def draw(vertices, kind, color):
        if len(vertices):
            positions = np.asarray(center) + size * (np.asarray(vertices).reshape((-1, 3)) - 0.5)
            shader.bind()
            shader.uniform_float("color", color)
            batch_for_shader(shader, kind, {"pos": positions.astype(np.float32)}).draw(shader)

    box_color = (0.72, 0.76, 0.83, 0.64)
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    try:
        card = [region_2d_to_location_3d(context.region, context.region_data, point, center)
                for point in ((x - 1.8 * radius, y - 1.55 * radius),
                              (x + 1.8 * radius, y - 1.55 * radius),
                              (x + 1.8 * radius, y + 1.75 * radius),
                              (x - 1.8 * radius, y + 1.75 * radius))]
        shader.bind()
        shader.uniform_float("color", (0.06, 0.075, 0.10, 0.91))
        batch_for_shader(shader, "TRI_FAN", {"pos": card}).draw(shader)
        gpu.state.line_width_set(1.0)
        draw(_BOX, "LINES", box_color)
        if (low, high) != FULL_CROP and settings.cell != "VORONOI":
            crop = tuple(tuple(orient(tuple(a + t * (b - a) for t, a, b in zip(p, low, high)), axes)
                               for p in edge) for edge in _BOX)
            gpu.state.line_width_set(1.5)
            draw(crop, "LINES", (0.98, 0.70, 0.26, 0.84))
        draw(ghost, "LINES", (0.64, 0.69, 0.77, 0.20))
        if triangles is not None and len(triangles):
            faces = triangles.reshape((-1, 3, 3))
            view = np.asarray(context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0)))
            light = np.asarray(context.region_data.view_rotation @ Vector((-0.42, 0.48, 0.77)).normalized())
            order = np.argsort(faces.mean(axis=1) @ view)
            faces = faces[order]
            normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            brightness = 0.32 + 0.68 * (
                abs(normal @ light) / np.maximum(np.linalg.norm(normal, axis=1), 1e-9))
            colors = brightness[:, None] * np.asarray((0.30, 0.87, 1.0))
            colors = np.repeat(np.column_stack((colors, np.full(len(faces), 0.96))), 3, axis=0)
            positions = np.asarray(center) + size * (faces.reshape((-1, 3)) - 0.5)
            shaded = gpu.shader.from_builtin("SMOOTH_COLOR")
            shaded.bind()
            batch_for_shader(shaded, "TRIS", {"pos": positions.astype(np.float32),
                                             "color": colors.astype(np.float32)}).draw(shaded)
        gpu.state.line_width_set(2.4)
        draw(solid, "LINES", (0.28, 0.88, 0.98, 1.0))
        if settings.cell != "VORONOI":
            for axis, color in enumerate(_COLORS):
                local = tuple(0.34 if i == axis else 0.0 for i in range(3))
                draw((orient((0, 0, 0), axes), orient(local, axes)), "LINES", (*color, 1.0))
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def _draw_label():
    frame = _context(bpy.context)
    if frame is None:
        return
    settings, _, _, (x, y, radius) = frame
    name = CELL_LABELS[settings.cell]
    label = f"{name} sample" if settings.cell == "VORONOI" else f"{name} unit cell"
    if settings.cell != "VORONOI" and settings.unit_cell_edit_mode == "ROTATE":
        if any(fitted_crop_axes(settings, crop_box(settings))):
            label += " (fitted)"
    blf.size(0, 13.0)
    blf.color(0, 0.92, 0.95, 0.98, 1.0)
    blf.position(0, x - 1.8 * radius + 10, y + 1.75 * radius - 20, 0.0)
    blf.draw(0, label)


class LATTICE_OT_rotate_cell(bpy.types.Operator):
    bl_idname = "lattice.rotate_cell"
    bl_label = "Rotate Unit Cell"
    bl_description = "Turn the cell 90 degrees around the selected grid axis"
    bl_options = {"UNDO", "INTERNAL"}

    axis: bpy.props.IntProperty(min=0, max=2)
    reset: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        settings = context.scene.lattice_settings
        settings.cell_orientation = 0 if self.reset else quarter_turn(settings.cell_orientation, self.axis, 1)
        redraw(context)
        return {"FINISHED"}


class _CropHandle:
    def __init__(self, axis, upper):
        self.axis = axis
        self.upper = upper
        self.offset = 0.0

    def anchor(self, settings, size):
        self.settings = settings
        self.size = size
        self.start = self.values()[self.axis]
        self.offset = 0.0

    def values(self):
        return self.settings.cell_crop_max if self.upper else self.settings.cell_crop_min

    def get(self):
        return self.offset

    def set(self, offset):
        settings = self.settings
        sign = 1 if self.upper else -1
        value = self.start + sign * offset / self.size
        low = settings.cell_crop_min[self.axis] + 0.001 if self.upper else 0.0
        high = 1.0 if self.upper else settings.cell_crop_max[self.axis] - 0.001
        value = max(low, min(high, value))
        self.values()[self.axis] = value
        self.offset = sign * (value - self.start) * self.size


class _TurnHandle:
    def __init__(self, axis):
        self.axis = axis
        self.angle = 0.0

    def anchor(self, settings):
        self.settings = settings
        self.start = settings.cell_orientation
        self.angle = 0.0

    def get(self):
        return self.angle

    def set(self, angle):
        self.angle = angle
        turns = floor(angle / (pi * 0.5) + 0.5)
        index = self.start
        for _ in range(turns % 4):
            index = quarter_turn(index, self.axis, 1)
        self.settings.cell_orientation = index


class LATTICE_GGT_cell_editor(bpy.types.GizmoGroup):
    bl_idname = "LATTICE_GGT_cell_editor"
    bl_label = "Unit Cell Editor"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT", "3D", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, context):
        frame = _context(context)
        return (frame is not None and context.space_data.show_gizmo
                and frame[0].cell != "VORONOI" and jobs.active() is None)

    def setup(self, context):
        self.crop = []
        self.turn = []
        for axis in range(3):
            dial = self.gizmos.new("GIZMO_GT_dial_3d")
            self.turn.append(self._prepare(dial, _TurnHandle(axis), axis))
            for upper in (False, True):
                arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
                self.crop.append(self._prepare(arrow, _CropHandle(axis, upper), axis))

    @staticmethod
    def _prepare(gizmo, target, axis):
        gizmo.target_set_handler("offset", get=target.get, set=target.set)
        gizmo.color = _COLORS[axis]
        gizmo.color_highlight = (1.0, 1.0, 1.0)
        gizmo.alpha = 0.80
        gizmo.alpha_highlight = 1.0
        gizmo.line_width = 2.0
        gizmo.use_draw_modal = True
        gizmo.use_undo = True
        # The preview frame already supplies a world size for a fixed pixel
        # footprint. With Blender's auto-scaling off, scale the drawing matrix.
        gizmo.use_draw_scale = False
        return gizmo, target

    def draw_prepare(self, context):
        frame = _context(context)
        if frame is None:
            return
        settings, center, size, _ = frame
        axes = orientation(settings)
        for gizmo, target in self.turn:
            gizmo.hide = settings.unit_cell_edit_mode != "ROTATE"
            if gizmo.hide:
                continue
            if not gizmo.is_modal:
                target.anchor(settings)
            direction = Vector(tuple(float(i == target.axis) for i in range(3)))
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = center
            gizmo.matrix_basis = basis
            gizmo.matrix_offset = Matrix.Scale(size * 0.57, 4)
        for gizmo, target in self.crop:
            gizmo.hide = settings.unit_cell_edit_mode != "CROP"
            if gizmo.hide:
                continue
            if not gizmo.is_modal:
                target.anchor(settings, size)
            local = [0.5 * (a + b) for a, b in zip(settings.cell_crop_min, settings.cell_crop_max)]
            local[target.axis] = target.values()[target.axis]
            direction = Vector(tuple(
                float((axis > 0) == target.upper) * 2.0 - 1.0 if abs(axis) - 1 == target.axis else 0.0
                for axis in axes
            ))
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = _point(center, size, orient(local, axes)) - direction * target.offset
            gizmo.matrix_basis = basis
            gizmo.matrix_offset = Matrix.Scale(size * 0.24, 4)


def register():
    if not bpy.app.background:
        _HANDLERS.append(bpy.types.SpaceView3D.draw_handler_add(_draw_cell, (), "WINDOW", "POST_VIEW"))
        _HANDLERS.append(bpy.types.SpaceView3D.draw_handler_add(_draw_label, (), "WINDOW", "POST_PIXEL"))


def unregister():
    for handler in _HANDLERS:
        bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")
    _HANDLERS.clear()
    _shape.cache_clear()
