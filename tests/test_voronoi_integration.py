"""Verify independent Voronoi controls, surface netting, and stock trimming.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_voronoi_integration.py.
Pass the package's parent directory after -- when running from staging.
"""

from math import ceil, radians
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
sys.dont_write_bytecode = True

import blender_lattice
from blender_lattice import preview
from blender_lattice.engine import Stock


def beam_preview(context, source):
    objects = set(context.scene.objects)
    mesh = source.data
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview.preview_state(context, source)
    assert not stale and state is not None and state.segments > 0
    assert set(context.scene.objects) == objects and source.data == mesh
    assert len(state.geometries["beams"]) >= 2 and np.isfinite(state.geometries["beams"]).all()
    assert "grid" not in state.geometries and "depth" not in state.geometries
    return state


def check_closed_block(source, output, half_size):
    relative = source.matrix_world.inverted() @ output.matrix_world
    assert all(
        all(abs(a) <= b + 0.00005 for a, b in zip(relative @ vertex.co, half_size))
        for vertex in output.data.vertices
    ), "A Voronoi result vertex exceeded the stock"
    mesh = bmesh.new()
    try:
        mesh.from_mesh(output.data)
        assert mesh.faces
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert all(vertex.is_manifold for vertex in mesh.verts)
        assert 0 < mesh.calc_volume(signed=True) < 8 * np.prod(half_size)
        origin = next(iter(mesh.verts))
        origin.tag = True
        pending = [origin]
        visited = 0
        while pending:
            vertex = pending.pop()
            visited += 1
            for edge in vertex.link_edges:
                neighbor = edge.other_vert(vertex)
                if not neighbor.tag:
                    neighbor.tag = True
                    pending.append(neighbor)
        assert visited == len(mesh.verts), f"Only {visited} of {len(mesh.verts)} vertices connected"
    finally:
        mesh.free()


def check_box(context, settings):
    half_size = (0.036, 0.027, 0.024)
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.1, 0.2, -0.1))
    source = context.active_object
    for vertex in source.data.vertices:
        for axis in range(3):
            vertex.co[axis] *= half_size[axis]
    source.data.update()
    source.rotation_euler = (0.1, 0.2, -0.4)
    context.view_layer.update()

    settings.cell = "VORONOI"
    settings.mapping = "CARTESIAN"
    settings.cell_size_mm = 20.0
    settings.voronoi_seed = 42
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 3.0
    settings.voxel_size_mm = 0.0
    settings.cartesian_surface_net = False
    settings.preserve_depth_mm = 0.0
    settings.preview_mode = "BEAMS"

    original = beam_preview(context, source)
    assert not len(original.geometries["net"])
    settings.mapping = "NORMAL_FLOW"
    settings.grid_pitch_mm = (1.0, 45.0, 8.0)
    settings.grid_offset_mm = (5.5, 11.0, -3.0)
    settings.grid_spin = radians(26.0)
    settings.normal_alignment = "BACK"
    settings.preview_mode = "GRID"
    remapped = beam_preview(context, source)
    settings.preview_mode = "BEAMS"
    assert remapped.counts == original.counts and remapped.segments == original.segments
    assert np.array_equal(remapped.geometries["beams"], original.geometries["beams"])

    settings.voronoi_seed = 43
    assert preview.preview_state(context, source)[1]
    reseeded = beam_preview(context, source)
    assert not np.array_equal(original.geometries["beams"], reseeded.geometries["beams"])
    settings.voronoi_seed = 42
    restored = beam_preview(context, source)
    assert np.array_equal(original.geometries["beams"], restored.geometries["beams"])

    assert bpy.ops.lattice.generate() == {"FINISHED"}
    output = context.active_object
    assert output != source and output["lattice_cell"] == "VORONOI"
    check_closed_block(source, output, half_size)
    assert preview.preview_state(context, source) == (None, False)
    print(f"PASS: grid settings leave seeded Voronoi intact; baked {len(output.data.polygons):,} closed faces", flush=True)


def visible_exits(stock, points):
    to_stock = stock.to_world.inverted()
    exits = ({}, {})
    front_to_back = Vector((0.0, 1.0, 0.0))
    for point in points:
        endpoint = to_stock @ Vector(point)
        hit, normal, _, distance = stock.tree.find_nearest(endpoint)
        if distance > 0.011 or abs(normal.y) < 0.35:
            continue
        side = int(normal.y > 0.0)
        origin = hit.copy()
        origin.y = stock.high.y + 1.0 if side else stock.low.y - 1.0
        inward = -front_to_back if side else front_to_back
        surface, _, _, _ = stock.tree.ray_cast(origin, inward, stock.size.y + 2.0)
        if surface is not None and (hit - surface).length < 0.008:
            exits[side][tuple(round(value, 4) for value in hit)] = hit
    return tuple(tuple(side.values()) for side in exits)


def net_samples(stock, coords, spacing):
    to_stock = stock.to_world.inverted()
    points = []
    for pa, pb in zip(coords[::2], coords[1::2]):
        a, b = to_stock @ Vector(pa), to_stock @ Vector(pb)
        steps = max(1, ceil((b - a).length / spacing))
        points.extend(a.lerp(b, t / steps) for t in range(steps + 1))
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return tree


def check_breastplate(context, settings):
    assert bpy.ops.lattice.add_breastplate() == {"FINISHED"}
    source = context.active_object
    settings.cell_size_mm = 15.0
    settings.depth_axis = "Y"
    settings.diameter_mm = 2.0
    settings.net_diameter_mm = 2.0
    settings.preserve_depth_mm = 2.0
    settings.use_edge_beams = False
    settings.cartesian_surface_net = False
    off_preview = beam_preview(context, source)
    assert not len(off_preview.geometries["net"])
    stock = Stock(context, source, settings)
    exits = visible_exits(stock, off_preview.geometries["beams"])

    settings.cartesian_surface_net = True
    assert preview.preview_state(context, source)[1]
    on_preview = beam_preview(context, source)
    assert np.array_equal(on_preview.geometries["beams"], off_preview.geometries["beams"])
    count = len(on_preview.geometries["net"]) // 2
    assert 0 < count < 45_000, f"Expected sparse net, got {count:,} chords"
    assert on_preview.solid_faces > 0 and len(on_preview.geometries["solid"])
    tree = net_samples(stock, on_preview.geometries["net"], spacing=0.45)
    coverage = []
    for side in exits:
        assert len(side) >= 100, f"Fixture has only {len(side)} measurable exposed exits"
        contacted = sum(tree.find(point)[2] <= 1.25 for point in side)
        coverage.append(contacted / len(side))
    assert min(coverage) >= 0.90, f"Insufficient coverage of exposed beam ends: {coverage}"
    print(
        f"PASS: {count:,} breastplate net chords; "
        f"front/back visibility coverage {coverage[0]:.1%}/{coverage[1]:.1%}",
        flush=True,
    )


if __name__ == "__main__":
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        settings = context.scene.lattice_settings
        check_box(context, settings)
        check_breastplate(context, settings)
    finally:
        blender_lattice.unregister()
