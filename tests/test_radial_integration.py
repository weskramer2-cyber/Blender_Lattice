"""Exercise radial-depth lattice mapping on an open annular sector.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_radial_integration.py.
Pass -- <repository> while staging, and an optional thigh-stock .blend for reproduction.
"""

from itertools import combinations
from math import acos, cos, radians, sin
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
repo = Path(args[0]) if args else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice.engine import prepare_lattice
from blender_lattice.preview import preview_state, update_preview


CENTER = (17.0, -23.0)
INNER, OUTER = 32.0, 40.0
LOW_Z, HIGH_Z = -36.0, 36.0
ANGLE_START, ANGLE_SPAN = radians(190.0), radians(160.0)
ANGLES, HEIGHTS = 64, 24
HOLE_I, HOLE_J = range(22, 32), range(9, 14)


def activate(context, source):
    for obj in context.selected_objects:
        obj.select_set(False)
    source.hide_set(False)
    source.select_set(True)
    context.view_layer.objects.active = source
    context.view_layer.update()


def make_shell(context, full_ring=False):
    """Build a closed bent stock with a real through-hole and open angular ends."""
    occupied = {(i, j) for i in range(ANGLES) for j in range(HEIGHTS)
                if full_ring or not (i in HOLE_I and j in HOLE_J)}
    vertices, faces, indices = [], [], {}

    def vertex(point, side):
        i, j = point
        if full_ring:
            i %= ANGLES
        key = i, j, side
        if key not in indices:
            span = radians(360.0) if full_ring else ANGLE_SPAN
            angle = ANGLE_START + span * i / ANGLES
            z = LOW_Z + (HIGH_Z - LOW_Z) * j / HEIGHTS
            radius = (INNER, OUTER)[side]
            indices[key] = len(vertices)
            vertices.append(tuple(value / 1000.0 for value in (
                CENTER[0] + radius * cos(angle), CENTER[1] + radius * sin(angle), z,
            )))
        return indices[key]

    for i, j in sorted(occupied):
        corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
        outer = tuple(vertex(key, 1) for key in corners)
        inner = tuple(vertex(key, 0) for key in corners)
        faces.extend((outer, inner[::-1]))
        neighbors = ((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))
        for a, (neighbor_i, neighbor_j) in enumerate(neighbors):
            neighbor = (neighbor_i % ANGLES if full_ring else neighbor_i, neighbor_j)
            if neighbor not in occupied:
                b = (a + 1) % 4
                faces.append((outer[b], outer[a], inner[a], inner[b]))

    mesh = bpy.data.meshes.new("Perforated annular sector")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    stock = bpy.data.objects.new("Perforated annular sector", mesh)
    context.collection.objects.link(stock)
    stock.location = (0.039, -0.021, 0.011)
    stock.rotation_euler = (0.27, -0.14, 0.36)
    activate(context, stock)
    return stock


def configure(settings, cell, size):
    settings.cell = cell
    settings.cell_size_mm = size
    settings.mapping = "RADIAL"
    settings.radial_axis = "Z"
    settings.radial_offset_mm = (0.0, 0.0)
    settings.radial_pitch_mm = (0.0, 0.0, 0.0)
    settings.grid_spin = 0.0
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 2.0
    settings.use_edge_beams = False


def columns(grid):
    for i in range(grid.counts[1] + 1):
        for j in range(grid.counts[2] + 1):
            start = grid.map((0.0, i, j))
            end = grid.map((float(grid.counts[0]), i, j))
            if start is not None and end is not None:
                yield i, j, start, end


def radial_direction(grid, point):
    vector = point - grid.center
    vector[grid.axial] = 0.0
    return vector.normalized()


def assert_clear_columns(plan, threshold):
    grid = plan.grid
    assert grid.radial and grid.axis == 0 and grid.planar == (1, 2)
    assert grid.axial == 2 and grid.counts[0] >= 1
    chosen = list(columns(grid))
    total = (grid.counts[1] + 1) * (grid.counts[2] + 1)
    assert len(chosen) >= threshold * total, f"Only {len(chosen)}/{total} radial columns found stock"
    directions = {}
    for i, _, start, end in chosen:
        direction = radial_direction(grid, start)
        separation = end - start
        assert separation.normalized().dot(direction) > 0.9999
        assert abs(separation[grid.axial]) < 1e-4
        directions[i] = direction

        # An entire mapped radial segment must remain in one contiguous material span.
        inside = start.lerp(end, 0.08)
        limit = separation.length * 0.84
        hit, _, _, _ = plan.stock.tree.ray_cast(inside, direction, limit)
        assert hit is None, f"The radial guide crossed a stock boundary at {tuple(hit)} mm"

    angular_spread = max(acos(max(-1.0, min(1.0, a.dot(b))))
                         for a, b in combinations(directions.values(), 2))
    assert angular_spread > radians(90.0), f"Radial fan covers only {angular_spread:.2f} radians"
    return chosen, total


def points_for(beams, indices):
    return {tuple(round(float(coordinate), 5) for coordinate in point)
            for i in indices for point in beams[i][:2]}


def check_shell(context, settings):
    source = make_shell(context)
    configure(settings, "BCC", 12.0)
    settings.surface_net = False
    settings.net_diameter_mm = 2.0
    settings.preserve_depth_mm = 0.0
    plan = prepare_lattice(context, source, settings)
    grid = plan.grid
    chosen, _ = assert_clear_columns(plan, threshold=0.45)
    assert grid.counts[0] == 1, f"A thin sector should have one radial layer ({grid.counts})"
    assert (grid.center.xy - Vector(CENTER)).length < 2.0, tuple(grid.center)
    for i, j, start, end in chosen:
        if 0 < i < grid.counts[1] and 0 < j < grid.counts[2]:
            assert abs((start.xy - Vector(CENTER)).length - INNER) < 0.25
            assert abs((end.xy - Vector(CENTER)).length - OUTER) < 0.25

    hole_angle = ANGLE_START + ANGLE_SPAN * (HOLE_I.start + HOLE_I.stop) / (2 * ANGLES)
    hole_z = LOW_Z + (HIGH_Z - LOW_Z) * (HOLE_J.start + HOLE_J.stop) / (2 * HEIGHTS)
    assert grid.column(hole_angle, hole_z) is None, "A column incorrectly fills the through-hole"

    settings.surface_net = True
    fitted = prepare_lattice(context, source, settings)
    assert fitted.grid.counts == grid.counts and fitted.net_segments
    net_ids = set(fitted.net_segments)
    net_nodes = points_for(fitted.beams, net_ids)
    beam_nodes = points_for(fitted.beams, set(range(fitted.feature_start)) - net_ids)
    tested = 0
    for i, j, raw_inner, raw_outer in chosen:
        if not 0 < i < grid.counts[1] or not 0 < j < grid.counts[2]:
            continue
        inner = fitted.grid.map((0.0, i, j))
        outer = fitted.grid.map((fitted.grid.counts[0], i, j))
        radius = settings.net_diameter_mm * 0.18
        assert abs((inner - raw_inner).length - radius) < 0.02
        assert abs((outer - raw_outer).length - radius) < 0.02
        pairs = {tuple(round(float(value), 5) for value in point) for point in (inner, outer)}
        tested += pairs <= (net_nodes & beam_nodes)
    assert tested >= 12, f"Surface net shares only {tested} inner/outer node pairs"

    settings.preview_mode = "GRID"
    count_before = len(bpy.data.objects)
    preview = update_preview(context, source, settings)
    assert preview_state(context, source) == (preview, False)
    assert preview.geometries["depth"].size and preview.geometries["grid"].size
    assert len(bpy.data.objects) == count_before

    settings.preview_mode = "BEAMS"
    preview = update_preview(context, source, settings)
    assert preview.geometries["net"].size and preview.geometries["beams"].size
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = context.active_object
    assert result.get("lattice_source_object") == source
    mesh = bmesh.new()
    try:
        mesh.from_mesh(result.data)
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert all(vertex.is_manifold for vertex in mesh.verts)
        assert len(mesh.faces) > 1000
        assert mesh.calc_volume(signed=True) > 0.0
    finally:
        mesh.free()
    print(f"PASS radial U shell, fan across the sector, through-hole clear, {tested} shared net node pairs, "
          f"and a closed {len(result.data.polygons):,}-face bake", flush=True)


def check_ring(context, settings, cell):
    source = make_shell(context, full_ring=True)
    configure(settings, cell, 14.0)
    settings.surface_net = True
    settings.net_diameter_mm = 2.0
    settings.preserve_depth_mm = 0.0
    plan = prepare_lattice(context, source, settings)
    grid = plan.grid
    assert getattr(grid, "closed_arc", getattr(grid, "periodic", False)), "The full tube needs a joined arc seam"
    axial = grid.counts[2] // 2
    for radial in (0, grid.counts[0]):
        start = grid.map((radial, 0, axial))
        finish = grid.map((radial, grid.counts[1], axial))
        assert start is not None and finish is not None and (start - finish).length < 0.01

    segments = {tuple(sorted(tuple(round(float(value), 4) for value in point)
                             for point in beam[:2])) for beam in plan.beams}
    assert len(segments) == len(plan.beams), "The joined seam added duplicate material chords"
    print(f"PASS {cell} tube has a joined arc seam with unique beam and net chords", flush=True)
    if cell == "KELVIN":
        net = [(plan.beams[i][0], plan.beams[i][1]) for i in plan.net_segments]
        for depth in (0, grid.counts[0]):
            for angle in (1, grid.counts[1]):
                # The gap between neighboring diamond tips crosses the midpoint
                # between angular cells, including across the closed seam.
                point = grid.map((depth, angle, axial + 0.5))
                assert point is not None
                for start, end in net:
                    direction = end - start
                    fraction = (point - start).dot(direction) / direction.length_squared
                    if 0.0 <= fraction <= 1.0 and (point - start.lerp(end, fraction)).length < 0.05:
                        break
                else:
                    raise AssertionError(f"No Kelvin bridge on radial surface {depth} at angular cell {angle}")
        settings.preview_mode = "BEAMS"
        preview = update_preview(context, source, settings, automatic=True)
        assert preview.geometries["beams"].size and preview.geometries["net"].size
        assert bpy.ops.lattice.generate() == {"FINISHED"}
        result = context.active_object
        assert result.get("lattice_source_object") == source and result["lattice_cell"] == cell
        print(f"PASS Kelvin radial preview and closed bake ({len(result.data.polygons):,} faces)", flush=True)


def load_thigh(context, path):
    with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
        data_to.objects = [name for name in data_from.objects if name in {"ThighRear", "Skins_ThighRear"}]
    objects = {obj.name: obj for obj in data_to.objects if obj is not None}
    stock = objects["ThighRear"]
    patch = objects["Skins_ThighRear"]
    context.collection.objects.link(stock)
    context.collection.objects.link(patch)
    stock.lattice_surface_patch = patch
    patch.hide_set(True)
    activate(context, stock)
    return stock


def check_thigh(context, settings, path):
    source = load_thigh(context, path)
    configure(settings, "BCC", 15.0)
    settings.mapping = "CONTOUR"
    settings.depth_axis = "X"
    settings.surface_net = True
    settings.net_diameter_mm = 4.8
    settings.preserve_depth_mm = 2.0
    try:
        prepare_lattice(context, source, settings)
    except ValueError as exc:
        assert "multiple solid spans" in str(exc), str(exc)
    else:
        raise AssertionError("The real reproduction should encounter multiple straight-axis spans")

    settings.mapping = "RADIAL"
    plan = prepare_lattice(context, source, settings)
    chosen, total = assert_clear_columns(plan, threshold=0.35)
    assert plan.stock.surface_patch is not None and plan.stock.surface_patch.max_gap_mm < 0.10
    assert len(plan.beams) > 1000 and len(plan.net_segments) > 250
    settings.preview_mode = "GRID"
    preview = update_preview(context, source, settings)
    assert preview_state(context, source) == (preview, False)
    assert preview.geometries["depth"].size and preview.geometries["patch"].size
    print(f"PASS actual thigh has {len(chosen)}/{total} contiguous radial columns, "
          f"{len(plan.beams):,} mapped beam chords, and visible radial guides and separate skins", flush=True)


def main():
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        settings = context.scene.lattice_settings
        check_shell(context, settings)
        check_ring(context, settings, "CUBIC")
        check_ring(context, settings, "KELVIN")
        if len(args) > 1:
            check_thigh(context, settings, Path(args[1]))
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
