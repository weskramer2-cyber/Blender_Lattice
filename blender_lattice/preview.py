"""Temporary Blender viewport overlays and work estimates for a lattice plan."""

from dataclasses import dataclass, field
from math import hypot, pi, prod
from time import monotonic

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader

from . import jobs
from .cell_domain import MODE_PROPERTIES
from .cell_library import GRID_CELLS, SHEET_CELLS
from .engine import guide_paths, prepare_lattice
from .feature_edges import marked_edge_vertices
from .gyroid_preview import preview_gyroid
from .native_volume import supports_sparse_volume
from .solid_faces import preserved_face_indices
from .tpms_viewport import ShadedPreview
from .volume import _MAX_SAMPLES, _MAX_TRIANGLES


_SETTINGS = (
    "cell", "cell_size_mm", "mapping", "depth_axis", "normal_alignment", "grid_spin", "voronoi_seed",
    "thickness_mode", "diameter_mm", "end_diameter_mm", "gradient_axis", "weight_group",
    "surface_net", "cartesian_surface_net", "net_diameter_mm", "solid_weight_group",
    "solid_weight_threshold",
    "preserve_depth_mm", "voxel_size_mm", "mesh_method", "mesh_adaptivity",
    "preview_mode", "preview_solid_faces", "use_edge_beams", "edge_beam_diameter_mm",
)
_TPMS_SETTINGS = (
    "cell", "tpms_period_mm", "tpms_wall_mm", "solid_weight_group", "solid_weight_threshold",
    "preserve_depth_mm", "voxel_size_mm", "preview_solid_faces", "use_edge_beams",
    "edge_beam_diameter_mm",
)
_VORONOI_IGNORED_SETTINGS = {"mapping", "normal_alignment", "grid_spin", "surface_net", "preview_mode"}
_TINTS = {
    "grid": (0.32, 0.71, 1.0, 0.62),
    "depth": (0.12, 0.97, 1.0, 0.95),
    "beams": (0.11, 0.94, 0.80, 0.79),

    "net": (0.93, 0.84, 0.37, 0.88),
    "solid": (1.0, 0.47, 0.16, 0.55),
    "patch": (1.0, 0.68, 0.20, 0.65),
    "edges": (0.84, 0.48, 1.0, 0.94),
}
_PREVIEW = None
_PREPARATION = None
_LAST_REQUEST = None
_DUE = 0.0
_CHANGE_SERIAL = 0
_NOTICE = None
_HANDLE = None
_PENDING_SOURCE = None
_CLIP_EPS = 1e-4


@dataclass
class Preview:
    scene_id: int
    source_id: int
    mesh_id: int
    signature: tuple
    unit_scale: float
    counts: tuple
    labels: tuple
    voxel: float
    segments: int
    solid_faces: int
    edge_count: int
    triangle_range: tuple
    method: str
    geometries: dict
    pitches: tuple = ()
    patch_key: tuple | None = None
    patch_faces: int = 0
    radial_center: tuple | None = None
    spherical_center: tuple | None = None
    tpms_faces: np.ndarray | None = None
    dirty: bool = False
    batches: dict = field(default_factory=dict)


@dataclass
class Preparation:
    scene_id: int
    source_id: int
    mesh_id: int
    unit_scale: float
    solid_faces: int
    edge_count: int
    geometries: dict
    patch_key: tuple | None = None
    patch_faces: int = 0
    batches: dict = field(default_factory=dict)


def _cell_signature(settings):
    return (settings.cell_orientation, tuple(settings.cell_crop_min), tuple(settings.cell_crop_max),
            tuple(settings.cell_crop_fit), tuple(getattr(settings, key) for key in MODE_PROPERTIES),
            tuple(settings.axis_repeat_count))


def _signature(settings):
    if settings.cell in SHEET_CELLS:
        extra = (tuple(settings.schwartz_weights),) if settings.cell == "SCHWARTZ" else ()
        return (*(getattr(settings, key) for key in _TPMS_SETTINGS), *extra,
                tuple(settings.grid_pitch_mm), *_cell_signature(settings))
    if settings.cell == "VORONOI":
        ignored = _VORONOI_IGNORED_SETTINGS
        if not settings.cartesian_surface_net:
            ignored = ignored | {"depth_axis", "net_diameter_mm"}
        return tuple(getattr(settings, key) for key in _SETTINGS if key not in ignored)
    extra = ()
    if settings.cell == "XYZ_CROSS":
        extra = (settings.xyz_node_ratio,)
    elif settings.cell == "TWISTED_SQUARE":
        extra = (settings.twisted_square_ratio, settings.twisted_square_rotation, settings.twisted_square_stretch)
    if settings.mapping == "RADIAL":
        placement = (settings.radial_axis, tuple(settings.radial_offset_mm), tuple(settings.radial_pitch_mm))
    elif settings.mapping == "SPHERICAL":
        placement = (settings.spherical_pole, tuple(settings.spherical_offset_mm), tuple(settings.spherical_pitch_mm))
    else:
        placement = (tuple(settings.grid_pitch_mm), tuple(settings.grid_offset_mm))
    return (*(getattr(settings, key) for key in _SETTINGS), *extra, *placement, *_cell_signature(settings))


def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def invalidate(context=None):
    global _CHANGE_SERIAL
    _CHANGE_SERIAL += 1
    if _PREVIEW is not None:
        _PREVIEW.dirty = True
    if context is not None:
        _redraw(context)


def _same_source(state, context, source):
    return source is not None and state is not None and (
        state.scene_id == context.scene.as_pointer() and state.source_id == source.as_pointer()
    )


def _surface_object(source):
    patch = getattr(source, "lattice_surface_patch", None)
    return patch if patch is not None and patch.type == "MESH" else None


def _patch_key(source):
    patch = _surface_object(source)
    if patch is not None:
        return patch.as_pointer(), patch.data.as_pointer(), tuple(tuple(row) for row in patch.matrix_world)
    return None


def preview_state(context, source):
    state = _PREVIEW
    if _same_source(state, context, source):
        stale = (
            state.dirty or state.signature != _signature(context.scene.lattice_settings)
            or state.unit_scale != context.scene.unit_settings.scale_length
            or state.patch_key != _patch_key(source)
        )
        return state, stale
    return None, False


def preparation_state(context, source):
    state = _PREPARATION
    if (_same_source(state, context, source)
            and state.unit_scale == context.scene.unit_settings.scale_length
            and state.patch_key == _patch_key(source)):
        return state
    return None


def _source(active):
    if active is None or active.type != "MESH":
        return None
    linked = active.get("lattice_source_object")
    return linked if isinstance(linked, bpy.types.Object) else active


def _request_key(context, source, settings):
    base = (
        context.scene.as_pointer(), source.as_pointer(), settings.workflow_step, _CHANGE_SERIAL,
        _patch_key(source), context.scene.unit_settings.scale_length,
    )
    if settings.workflow_step == "PREPARE":
        return (*base, settings.solid_weight_group, settings.solid_weight_threshold)
    return (*base, settings.auto_preview, *_signature(settings))


def auto_notice(context, source, settings):
    if source is not None and _LAST_REQUEST == _request_key(context, source, settings):
        return _NOTICE
    return None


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
    if plan.gyroid is not None:
        return plan.gyroid.triangle_range, "IMPLICIT"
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
    patch = plan.stock.surface_patch
    solid = 4 * (len(plan.stock.preserved) + (len(patch.faces) if patch is not None else 0)) if settings.preserve_depth_mm else 0
    return (int(surface_samples * low + solid), int(surface_samples * high + solid)), method


def _preview_inputs(context, source, settings):
    active = _source(context.active_object)
    return (
        _request_key(context, source, settings),
        active.as_pointer() if active is not None else None,
        source.data.as_pointer(),
        tuple(tuple(row) for row in source.matrix_world),
        context.mode,
    )


def _same_inputs(context, source, settings, expected):
    try:
        return _preview_inputs(context, source, settings) == expected
    except ReferenceError:
        return False


def update_preview_steps(context, source, settings, automatic=False):
    """Snapshot inputs and return the main-thread iterator for preview work."""
    return _preview_steps(context, source, settings, automatic, _preview_inputs(context, source, settings))


def update_preview(context, source, settings, automatic=False):
    """Build a preview synchronously for scripts and background Blender."""
    steps = update_preview_steps(context, source, settings, automatic=automatic)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def _preview_steps(context, source, settings, automatic, expected):
    global _PENDING_SOURCE

    request, _, mesh_id, *_ = expected
    scene_id, source_id = request[:2]
    previous_source = _PENDING_SOURCE
    patch = _patch_key(source)
    _PENDING_SOURCE = (scene_id, source_id, mesh_id, *(patch[:2] if patch is not None else ()))
    try:
        return (yield from _build_preview_steps(context, source, settings, automatic, expected))
    finally:
        _PENDING_SOURCE = previous_source


def _build_preview_steps(context, source, settings, automatic, expected):
    global _PREVIEW, _LAST_REQUEST, _DUE, _NOTICE

    yield 0.15, "Planning preview"
    if not _same_inputs(context, source, settings, expected):
        return None

    hidden = source.hide_get()
    try:
        if hidden:
            source.hide_set(False)
            context.view_layer.update()
        plan = prepare_lattice(context, source, settings, automatic=automatic)
    finally:
        if hidden:
            source.hide_set(True)
            context.view_layer.update()

    # Revealing a hidden source for evaluation can itself update the depsgraph.
    expected = _preview_inputs(context, source, settings)
    if plan.gyroid is not None:
        stage = "Sampling the lattice surface"
    elif settings.preview_mode == "GRID" and settings.cell != "VORONOI":
        stage = "Building grid guides"
    else:
        stage = "Clipping beam centerlines"
    yield 0.60, stage
    if not _same_inputs(context, source, settings, expected):
        return None

    stock = plan.stock
    geometries = {}
    tpms_faces = None
    if plan.gyroid is not None:
        vertices, tpms_faces = preview_gyroid(plan.gyroid)
        geometries["tpms"] = _world_array(vertices, stock.to_world)

    if settings.preview_mode == "GRID" and settings.cell in GRID_CELLS:
        guides = {"grid": []}
        if plan.grid.flow or plan.grid.ray_projected:
            guides["depth"] = []
        for a, b, kind in guide_paths(plan.grid, settings):
            lines = _clip_line(stock, a, b) if plan.grid.ray_projected else ((a, b),)
            for line in lines:
                guides[kind].extend(line)
        geometries = {kind: _world_array(points, stock.to_world) for kind, points in guides.items()}
    else:
        net_ids = set(plan.net_segments)
        lines = {"beams": [], "net": [], "edges": []}
        for i, (a, b, _, _) in enumerate(plan.beams):
            if i >= plan.feature_start:
                lines["edges"].extend((a, b))
            else:
                kind = "net" if i in net_ids else "beams"
                for line in _clip_line(stock, a, b):
                    lines[kind].extend(line)
        for kind, positions in lines.items():
            geometries[kind] = _world_array(positions, stock.to_world)

    if settings.preview_solid_faces and settings.preserve_depth_mm > 0:
        faces = []
        for i, j, k in stock.preserved_triangles:
            a, b, c = stock.vertices[i], stock.vertices[j], stock.vertices[k]
            normal = (b - a).cross(c - a).normalized()
            faces.extend(p + normal * 0.07 for p in (a, b, c))
        geometries["solid"] = _world_array(faces, stock.to_world)
        if stock.surface_patch is not None:
            patch = stock.surface_patch
            points = []
            for i, j, k in patch.triangles:
                a, b, c = (patch.vertices[index] for index in (i, j, k))
                normal = (b - a).cross(c - a).normalized()
                points.extend(point + normal * 0.07 for point in (a, b, c))
            geometries["patch"] = _world_array(points, stock.to_world)

    yield 0.88, "Estimating mesh size"
    if not _same_inputs(context, source, settings, expected):
        return None
    triangles, method = _estimate(plan, settings)
    _PREVIEW = Preview(
        scene_id=context.scene.as_pointer(), source_id=source.as_pointer(), mesh_id=source.data.as_pointer(),
        signature=_signature(settings), unit_scale=context.scene.unit_settings.scale_length,
        counts=plan.grid.counts if plan.grid else plan.gyroid.counts,
        labels=plan.grid.labels if plan.grid else ("X", "Y", "Z"),
        pitches=() if settings.cell == "VORONOI" else (plan.grid or plan.gyroid).pitch,
        voxel=plan.voxel,
        segments=len(plan.beams), solid_faces=len(stock.preserved) if settings.preserve_depth_mm > 0 else 0,
        edge_count=len(plan.beams) - plan.feature_start,
        triangle_range=triangles, method=method, geometries=geometries, tpms_faces=tpms_faces,
        patch_key=_patch_key(source),
        patch_faces=len(stock.surface_patch.faces) if stock.surface_patch is not None else 0,
        radial_center=(
            tuple(plan.grid.center[index] for index in plan.grid.transverse)
            if settings.cell in GRID_CELLS and settings.mapping == "RADIAL" else None
        ),
        spherical_center=(
            tuple(plan.grid.center) if settings.cell in GRID_CELLS and settings.mapping == "SPHERICAL" else None
        ),
    )
    _LAST_REQUEST = _request_key(context, source, settings)
    _DUE = 0.0
    _NOTICE = None
    _ensure_draw_handler()
    _redraw(context)
    return _PREVIEW


def clear_preview(context):
    global _PREVIEW, _LAST_REQUEST, _DUE, _NOTICE
    _PREVIEW = None
    invalidate()
    source = _source(context.active_object)
    if source is not None:
        _LAST_REQUEST = _request_key(context, source, context.scene.lattice_settings)
    _DUE = 0.0
    _NOTICE = None
    _redraw(context)


def update_preparation(context, source, settings):
    """Draw persisted face and edge marks without planning a lattice."""
    global _PREPARATION
    mesh = source.data
    preserved = preserved_face_indices(mesh, source, settings.solid_weight_group,
                                       settings.solid_weight_threshold)
    edge_ids = marked_edge_vertices(mesh)
    mesh.calc_loop_triangles()
    vertices = mesh.vertices
    mm_scale = 0.001 / context.scene.unit_settings.scale_length
    world = source.matrix_world
    normal_matrix = world.to_3x3().inverted_safe().transposed()
    offset = 0.1 * mm_scale
    lifted = {}

    def overlay_vertex(index):
        # Shared vertices keep the overlay watertight across triangle boundaries.
        if index not in lifted:
            vertex = vertices[index]
            normal = (normal_matrix @ vertex.normal).normalized()
            lifted[index] = world @ vertex.co + normal * offset
        return lifted[index]

    points = [
        overlay_vertex(index)
        for triangle in mesh.loop_triangles if triangle.polygon_index in preserved
        for index in triangle.vertices
    ] if preserved else []
    edges = [overlay_vertex(i) for pair in edge_ids for i in pair]
    geometries = {"solid": np.asarray(points, dtype=np.float32).reshape(-1, 3),
                  "edges": np.asarray(edges, dtype=np.float32).reshape(-1, 3)}
    patch_faces = 0
    patch = _surface_object(source)
    if patch is not None and patch != source:
        evaluated = patch.evaluated_get(context.evaluated_depsgraph_get())
        sheet = evaluated.data
        sheet.calc_loop_triangles()
        geometries["patch"] = _world_array(
            [sheet.vertices[i].co for triangle in sheet.loop_triangles for i in triangle.vertices],
            evaluated.matrix_world,
        )
        patch_faces = len(sheet.polygons)
    _PREPARATION = Preparation(
        context.scene.as_pointer(), source.as_pointer(), mesh.as_pointer(), context.scene.unit_settings.scale_length,
        len(preserved), len(edge_ids), geometries, patch_key=_patch_key(source), patch_faces=patch_faces,
    )
    _ensure_draw_handler()
    _redraw(context)
    return _PREPARATION


def _ensure_draw_handler():
    global _HANDLE
    if _HANDLE is None and not bpy.app.background:
        _HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def _draw():
    context = bpy.context
    source = _source(context.active_object)
    if source is None or not context.space_data.overlay.show_overlays:
        return
    settings = context.scene.lattice_settings
    preparing = settings.workflow_step == "PREPARE"
    if preparing:
        state = preparation_state(context, source)
    else:
        state, stale = preview_state(context, source)
        if stale:
            return
    if state is None:
        return

    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    try:
        if not preparing and state.tpms_faces is not None and state.tpms_faces.size:
            if "tpms" not in state.batches:
                state.batches["tpms"] = ShadedPreview(state.geometries["tpms"], state.tpms_faces)
            state.batches["tpms"].draw(context)
        gpu.state.blend_set("ALPHA")
        for kind in ("solid", "patch", "grid", "depth", "beams", "net", "edges"):
            coords = state.geometries.get(kind)
            if coords is None or not len(coords):
                continue
            show_through = kind == "edges" and settings.show_hidden_edge_marks
            gpu.state.depth_test_set("LESS_EQUAL" if preparing and not show_through else "NONE")
            mode = "TRIS" if kind in {"solid", "patch"} else "LINES"
            if kind not in state.batches:
                name = "UNIFORM_COLOR" if mode == "TRIS" else "POLYLINE_UNIFORM_COLOR"
                shader = gpu.shader.from_builtin(name)
                state.batches[kind] = (shader, batch_for_shader(shader, mode, {"pos": coords}))
            shader, batch = state.batches[kind]
            shader.bind()
            if mode == "LINES":
                shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                shader.uniform_float("lineWidth", 2.0 if kind == "edges" else 1.6 if kind == "depth" else 1.25)
            shader.uniform_float("color", _TINTS[kind])
            batch.draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def _lattice_view(window):
    for area in window.screen.areas:
        if area.type == "VIEW_3D" and area.spaces.active.show_region_ui:
            sidebar = next((r for r in area.regions if r.type == "UI"), None)
            if sidebar is not None and sidebar.active_panel_category == "Lattice":
                return area
    return None


def _schedule_preview(context, window, area, source, settings):
    def report_error(error):
        global _LAST_REQUEST, _NOTICE
        try:
            if _source(context.active_object) != source:
                return
            _LAST_REQUEST = _request_key(context, source, settings)
        except ReferenceError:
            return
        _NOTICE = str(error)
        area.tag_redraw()

    expected = _preview_inputs(context, source, settings)

    def finished(result):
        global _LAST_REQUEST
        if result is None and not _same_inputs(context, source, settings, expected):
            _LAST_REQUEST = None

    steps = _preview_steps(context, source, settings, True, expected)
    jobs.start(window, area, context.scene, "Updating preview", steps, finished, report_error)


def _preview_tick():
    """Coalesce settings changes before rebuilding in the Blender main thread."""
    global _LAST_REQUEST, _DUE, _NOTICE
    if not bpy.app.background and jobs.active():
        return 0.22
    context = bpy.context
    for window in context.window_manager.windows:
        area = _lattice_view(window)
        if area is None:
            continue
        with context.temp_override(window=window, area=area):
            source = _source(context.active_object)
            if source is None or context.mode != "OBJECT":
                continue
            settings = context.scene.lattice_settings
            request = _request_key(context, source, settings)
            now = monotonic()
            if request != _LAST_REQUEST:
                _LAST_REQUEST, _DUE, _NOTICE = request, now + 0.30, None
                area.tag_redraw()
            elif _DUE and now >= _DUE:
                _DUE = 0.0
                try:
                    if settings.workflow_step == "PREPARE":
                        update_preparation(context, source, settings)
                    elif settings.auto_preview:
                        if bpy.app.background:
                            update_preview(context, source, settings, automatic=True)
                        else:
                            _schedule_preview(context, window, area, source, settings)
                except (ValueError, RuntimeError) as exc:
                    _LAST_REQUEST = _request_key(context, source, settings)
                    _NOTICE = str(exc)
                area.tag_redraw()
        break
    return 0.22


@persistent
def _source_updated(scene, depsgraph):
    scene_id = scene.as_pointer()
    identifiers = {
        identifier for state in (_PREVIEW, _PREPARATION)
        if state is not None and state.scene_id == scene_id
        for identifier in (state.source_id, state.mesh_id, *(state.patch_key[:2] if state.patch_key else ()))
    }
    if _PENDING_SOURCE is not None and _PENDING_SOURCE[0] == scene_id:
        identifiers.update(_PENDING_SOURCE[1:])
    if not identifiers:
        return
    for update in depsgraph.updates:
        if (update.is_updated_transform or update.is_updated_geometry) and (
            update.id.original.as_pointer() in identifiers
        ):
            invalidate()
            break


@persistent
def _reset(_):
    global _PREVIEW, _PREPARATION, _LAST_REQUEST, _DUE, _NOTICE
    _PREVIEW = _PREPARATION = _LAST_REQUEST = _NOTICE = None
    _DUE = 0.0


def register():
    bpy.app.handlers.depsgraph_update_post.append(_source_updated)
    bpy.app.handlers.load_post.append(_reset)
    bpy.app.handlers.undo_post.append(_reset)
    bpy.app.handlers.redo_post.append(_reset)
    if not bpy.app.background:
        bpy.app.timers.register(_preview_tick, first_interval=0.3, persistent=True)


def unregister():
    global _HANDLE
    if bpy.app.timers.is_registered(_preview_tick):
        bpy.app.timers.unregister(_preview_tick)
    if _HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HANDLE, "WINDOW")
        _HANDLE = None
    _reset(None)
    bpy.app.handlers.depsgraph_update_post.remove(_source_updated)
    bpy.app.handlers.load_post.remove(_reset)
    bpy.app.handlers.undo_post.remove(_reset)
    bpy.app.handlers.redo_post.remove(_reset)
