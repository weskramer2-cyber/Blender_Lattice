"""Display the fitted radial centerline independently of the mesh preview."""

from dataclasses import dataclass

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .cell_library import GRID_CELLS
from .engine import stock_mm_frame
from .radial_grid import fit_radial_center


_COLOR = (0.77, 1.0, 0.30, 1.0)
_HANDLE = None
_FIT = None
_DRAW_BATCH = None


@dataclass(frozen=True)
class AxisFrame:
    center: Vector
    start: Vector
    end: Vector
    directions: tuple
    transverse_indices: tuple
    mm_per_unit: float
    cross_size: float


def _source(active):
    if active is None or active.type != "MESH":
        return None
    linked = active.get("lattice_source_object")
    return linked if isinstance(linked, bpy.types.Object) else active


def _fit_stock(context, source, axial, transverse, mm_per_unit, world):
    local_to_mm, to_world = stock_mm_frame(world, mm_per_unit)
    mesh = source.evaluated_get(context.evaluated_depsgraph_get()).data
    if not mesh.vertices or not mesh.polygons:
        return None
    vertices = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    vertices = vertices.reshape(-1, 3) @ np.asarray(local_to_mm, dtype=np.float32).T
    mesh.calc_loop_triangles()
    triangles = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    fitted = fit_radial_center(vertices, triangles.reshape(-1, 3), axial, transverse)
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    length = float(high[axial] - low[axial])
    if length < 1e-5:
        return None
    return fitted, low, high, to_world


def frame(context):
    """Return the edited centerline in world units for the overlay and gizmos."""
    global _FIT

    settings = context.scene.lattice_settings
    if (not settings.radial_edit_axis or settings.mapping != "RADIAL" or settings.workflow_step != "LATTICE"
            or settings.cell not in GRID_CELLS or context.mode != "OBJECT"):
        return None
    source = _source(context.active_object)
    if source is None:
        return None

    axial = "XYZ".index(settings.radial_axis)
    transverse = tuple(index for index in range(3) if index != axial)
    mm_per_unit = 1000.0 * context.scene.unit_settings.scale_length
    world = source.matrix_world
    key = (context.scene.as_pointer(), source.as_pointer(), source.data.as_pointer(),
           axial, mm_per_unit, tuple(tuple(row) for row in world))
    if _FIT is None or _FIT[0] != key:
        _FIT = key, _fit_stock(context, source, axial, transverse, mm_per_unit, world)
    base = _FIT[1]
    if base is None:
        return None

    fitted, low, high, to_world = base
    local_center = Vector((0.0, 0.0, 0.0))
    for index, coordinate, offset in zip(transverse, fitted, settings.radial_offset_mm):
        local_center[index] = float(coordinate) + offset
    local_center[axial] = float(0.5 * (low[axial] + high[axial]))
    pad = 0.035 * float(high[axial] - low[axial])
    local_start, local_end = local_center.copy(), local_center.copy()
    local_start[axial] = float(low[axial]) - pad
    local_end[axial] = float(high[axial]) + pad
    rotation = to_world.to_3x3()
    directions = tuple(rotation.col[index].normalized() for index in transverse)
    cross_size = max(0.5, 0.016 * float(max(high - low))) / mm_per_unit
    return AxisFrame(to_world @ local_center, to_world @ local_start, to_world @ local_end,
                     directions, transverse, mm_per_unit, cross_size)


def _draw():
    global _DRAW_BATCH

    context = bpy.context
    if not context.space_data.overlay.show_overlays:
        return
    current = frame(context)
    if current is None:
        return

    points = [current.start, current.end]
    for axis in current.directions:
        arm = axis * current.cross_size
        points.extend((current.center - arm, current.center + arm))
    key = tuple(tuple(point) for point in points)
    if _DRAW_BATCH is None or _DRAW_BATCH[0] != key:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": points})
        _DRAW_BATCH = key, shader, batch

    _, shader, batch = _DRAW_BATCH
    depth = gpu.state.depth_test_get()
    try:
        gpu.state.depth_test_set("NONE")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 2.5)
        shader.uniform_float("color", _COLOR)
        batch.draw(shader)
    finally:
        gpu.state.depth_test_set(depth)


@persistent
def _invalidate(scene, depsgraph):
    if _FIT is None or scene.as_pointer() != _FIT[0][0]:
        return
    watched = _FIT[0][1:3]
    if any(update.is_updated_geometry and update.id.original.as_pointer() in watched
           for update in depsgraph.updates):
        _reset()


@persistent
def _reset(_unused=None):
    global _FIT, _DRAW_BATCH
    _FIT = _DRAW_BATCH = None


def register():
    global _HANDLE
    bpy.app.handlers.depsgraph_update_post.append(_invalidate)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(_reset)
    if not bpy.app.background:
        _HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _HANDLE
    if _HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HANDLE, "WINDOW")
        _HANDLE = None
    bpy.app.handlers.depsgraph_update_post.remove(_invalidate)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(_reset)
    _reset()
