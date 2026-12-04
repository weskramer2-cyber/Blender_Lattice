"""Temporary Blender viewport overlays and work estimates for a lattice plan."""

from dataclasses import dataclass, field
from math import hypot, pi, prod

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .engine import guide_paths, prepare_lattice
from .native_volume import supports_sparse_volume
from .volume import _MAX_SAMPLES, _MAX_TRIANGLES, preview_voxels


_SETTINGS = (
    "cell", "cell_size_mm", "mapping", "depth_axis", "cylinder_axis", "grid_spin", "voronoi_seed",
    "thickness_mode", "diameter_mm", "end_diameter_mm", "gradient_axis", "weight_group",
    "surface_net", "net_diameter_mm", "solid_weight_group", "solid_weight_threshold",
    "preserve_depth_mm", "voxel_size_mm", "mesh_method", "mesh_adaptivity",
    "preview_mode", "preview_solid_faces",
)
_TINTS = {
    "grid": (0.32, 0.71, 1.0, 0.62),
    "beams": (0.11, 0.94, 0.80, 0.79),
    "net": (0.93, 0.84, 0.37, 0.88),
    "solid": (1.0, 0.47, 0.16, 0.55),
    "voxels": (0.19, 0.94, 0.84, 0.8),
}
_PREVIEW = None
_HANDLE = None
_CLIP_EPS = 1e-4


@dataclass
class Preview:
    scene_id: int
    source_id: int
    mesh_id: int
    signature: tuple
    counts: tuple
    labels: tuple
    voxel: float
    segments: int
    solid_faces: int
    triangle_range: tuple
    method: str
    geometries: dict
    preview_voxel: float | None = None
    sampled: bool = False
    dirty: bool = False
    batches: dict = field(default_factory=dict)


def _signature(settings):
    return (
        *(getattr(settings, key) for key in _SETTINGS),
        tuple(settings.grid_pitch_mm),
        tuple(settings.grid_offset_mm),
    )


def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def invalidate():
    if _PREVIEW is not None:
        _PREVIEW.dirty = True


def preview_state(context, source):
    state = _PREVIEW
    if source is not None and state is not None and (
        state.scene_id == context.scene.as_pointer() and state.source_id == source.as_pointer()
    ):
        return state, state.dirty or state.signature != _signature(context.scene.lattice_settings)
    return None, False


def _stock_inside(stock, point):
    location, normal, _, _ = stock.tree.find_nearest(point)
    return location is not None and (point - location).dot(normal) <= _CLIP_EPS


def _clip_line(stock, start, end):
    """Clip a preview centerline at source-surface intersections."""
    delta = end - start
    length = delta.length
    direction = delta / length
    cuts = [0.0]
    traveled = _CLIP_EPS
    while traveled < length:
        _, _, index, hit = stock.tree.ray_cast(start + direction * traveled, direction, length - traveled)
        if index is None:
            break
        traveled += hit
        cuts.append(traveled)
        traveled += _CLIP_EPS
    cuts.append(length)
    for a, b in zip(cuts, cuts[1:]):
        if b - a > _CLIP_EPS and _stock_inside(stock, start + direction * ((a + b) * 0.5)):
            yield start + direction * a, start + direction * b


def _world_array(positions, transform):
    coords = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    return coords @ np.asarray(transform.to_3x3(), dtype=np.float32).T + np.asarray(
        transform.translation, dtype=np.float32,
    )


def _estimate(plan, settings):
    # Lateral area of the tapered beams. Junction overlap, cap/trim faces and
    # OpenVDB simplification prevent a precise count before extraction.
    area = sum(pi * (a + b) * hypot((end - start).length, b - a)
               for start, end, a, b in plan.beams)
    surface_samples = area / plan.voxel ** 2
    largest_radius = max(max(a, b) for _, _, a, b in plan.beams)
    margin = 2 * largest_radius + 5 * plan.voxel
    grid_samples = prod((span + margin) / plan.voxel for span in plan.stock.size)
    method = settings.mesh_method
    if method == "AUTO":
        large = grid_samples > _MAX_SAMPLES or 5.0 * surface_samples > _MAX_TRIANGLES
        method = "SPARSE" if large and supports_sparse_volume() else "DENSE"
    if method == "SPARSE":
        compactness = 1.0 - 0.7 * settings.mesh_adaptivity
        low, high = 1.0 * compactness, 2.8 * compactness
    else:
        low, high = 3.0, 7.0
    solid = 4 * len(plan.stock.preserved) if settings.preserve_depth_mm else 0
    return (int(surface_samples * low + solid), int(surface_samples * high + solid)), method


def update_preview(context, source, settings):
    """Compute a transient preview without creating scene objects or baking a mesh."""
    global _PREVIEW, _HANDLE

    hidden = source.hide_get()
    try:
        if hidden:
            source.hide_set(False)
            context.view_layer.update()
        plan = prepare_lattice(context, source, settings)
    finally:
        if hidden:
            source.hide_set(True)
            context.view_layer.update()

    stock = plan.stock
    mode = settings.preview_mode
    geometries = {}
    preview_voxel = None
    sampled = False
    if mode == "GRID":
        geometries["grid"] = _world_array(
            [p for a, b, _ in guide_paths(plan.grid, settings, plan.voxel) for p in (a, b)],
            stock.to_world,
        )
    else:
        net_ids = set(plan.net_segments)
        lines = {"beams": [], "net": []}
        for i, (a, b, _, _) in enumerate(plan.beams):
            for line in _clip_line(stock, a, b):
                lines["net" if i in net_ids else "beams"].extend(line)
        for kind, positions in lines.items():
            geometries[kind] = _world_array(positions, stock.to_world)
        if mode == "VOXELS":
            points, preview_voxel, sampled = preview_voxels(plan.beams, plan.voxel)
            visible = [point for point in points if _stock_inside(stock, Vector(point))]
            geometries["voxels"] = _world_array(visible, stock.to_world)

    if settings.preview_solid_faces and settings.preserve_depth_mm > 0:
        faces = []
        for i, j, k in stock.preserved_triangles:
            a, b, c = stock.vertices[i], stock.vertices[j], stock.vertices[k]
            normal = (b - a).cross(c - a).normalized()
            faces.extend(p + normal * 0.07 for p in (a, b, c))
        geometries["solid"] = _world_array(faces, stock.to_world)

    triangles, method = _estimate(plan, settings)
    _PREVIEW = Preview(
        scene_id=context.scene.as_pointer(), source_id=source.as_pointer(), mesh_id=source.data.as_pointer(),
        signature=_signature(settings), counts=plan.grid.counts, labels=plan.grid.labels, voxel=plan.voxel,
        segments=len(plan.beams), solid_faces=len(stock.preserved) if settings.preserve_depth_mm > 0 else 0,
        triangle_range=triangles, method=method, geometries=geometries, preview_voxel=preview_voxel,
        sampled=sampled,
    )
    if _HANDLE is None and not bpy.app.background:
        _HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    _redraw(context)
    return _PREVIEW


def clear_preview(context):
    global _PREVIEW
    _PREVIEW = None
    _redraw(context)


def _draw():
    context = bpy.context
    source = context.active_object
    if source is not None:
        linked = source.get("lattice_source_object")
        if isinstance(linked, bpy.types.Object):
            source = linked
    state, stale = preview_state(context, source)
    if state is None or stale or not context.space_data.overlay.show_overlays:
        return
    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    try:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        for kind in ("solid", "grid", "beams", "net", "voxels"):
            coords = state.geometries.get(kind)
            if coords is None or not len(coords):
                continue
            mode = "TRIS" if kind == "solid" else "POINTS" if kind == "voxels" else "LINES"
            if kind not in state.batches:
                name = {"TRIS": "UNIFORM_COLOR", "POINTS": "POINT_UNIFORM_COLOR",
                        "LINES": "POLYLINE_UNIFORM_COLOR"}[mode]
                shader = gpu.shader.from_builtin(name)
                state.batches[kind] = (shader, batch_for_shader(shader, mode, {"pos": coords}))
            shader, batch = state.batches[kind]
            shader.bind()
            color = _TINTS[kind]
            if mode == "LINES":
                shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                shader.uniform_float("lineWidth", 1.25)
                if state.preview_voxel is not None:
                    color = (*color[:3], 0.25)
            elif mode == "POINTS":
                shader.uniform_float("size", 3.5)
            shader.uniform_float("color", color)
            batch.draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


@persistent
def _source_updated(scene, depsgraph):
    state = _PREVIEW
    if state is not None and scene.as_pointer() == state.scene_id:
        for update in depsgraph.updates:
            if (update.is_updated_transform or update.is_updated_geometry) and (
                update.id.original.as_pointer() in {state.source_id, state.mesh_id}
            ):
                invalidate()
                break


@persistent
def _reset(_):
    global _PREVIEW
    _PREVIEW = None


def register():
    bpy.app.handlers.depsgraph_update_post.append(_source_updated)
    bpy.app.handlers.load_post.append(_reset)
    bpy.app.handlers.undo_post.append(_reset)
    bpy.app.handlers.redo_post.append(_reset)


def unregister():
    global _HANDLE
    if _HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HANDLE, "WINDOW")
        _HANDLE = None
    _reset(None)
    bpy.app.handlers.depsgraph_update_post.remove(_source_updated)
    bpy.app.handlers.load_post.remove(_reset)
    bpy.app.handlers.undo_post.remove(_reset)
    bpy.app.handlers.redo_post.remove(_reset)
