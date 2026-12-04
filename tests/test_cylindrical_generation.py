"""Run Blender's real cylinder mapping, meshing and source clipping."""
from math import pi, radians
from pathlib import Path
import sys
from time import perf_counter

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice.engine import _make_grid, prepare_lattice


def case(rotated):
    if rotated:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.046, depth=0.062)
        solid = bpy.context.active_object
        solid.data.transform(Matrix.Rotation(pi / 2, 4, "X"))
        solid.rotation_euler = (0.21, -0.30, 0.57)
        solid.scale = (1.24, 0.79, 1.13)
        solid.location = (0.13, -0.08, 0.112)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.044, depth=0.072)
        solid = bpy.context.active_object
    bpy.context.view_layer.update()
    source_backup = tuple(tuple(vertex.co) for vertex in solid.data.vertices)

    settings = bpy.context.scene.lattice_settings
    settings.cell = "BCC" if rotated else "CUBIC"
    settings.mapping = "CYLINDRICAL"
    settings.cylinder_axis = "Y" if rotated else "Z"
    settings.grid_pitch_mm = (14, 22, 17) if rotated else (0, 14, 0)
    settings.grid_offset_mm = (4.25, -3.5, 5) if rotated else (0, 0, 0)
    settings.grid_spin = radians(17) if rotated else 0
    settings.cell_size_mm = 21
    settings.thickness_mode = "GRADIENT" if rotated else "UNIFORM"
    settings.gradient_axis = "X"
    settings.diameter_mm = 2.9
    settings.end_diameter_mm = 3.9
    settings.surface_net = True
    settings.voxel_size_mm = 0.9
    settings.mesh_method = "AUTO"
    settings.preserve_depth_mm = 0

    plan = prepare_lattice(bpy.context, solid, settings)
    grid, stock = plan.grid, plan.stock
    radial, around, axial = grid.counts
    requested = tuple(value or settings.cell_size_mm for value in settings.grid_pitch_mm)
    assert all(span / count <= pitch + 1e-4
               for span, count, pitch in zip(grid.spans, grid.counts, requested))
    assert not grid.contour and not plan.net_segments
    assert grid.map((1, 0, 1)) == grid.map((1, around, 1)), "Revolution seam has a gap"
    print(f"{'Transformed' if rotated else 'Closed'} grid {grid.counts}, {len(plan.beams)} beams", flush=True)

    if rotated:
        world_axis_in_stock = Vector((0, 1, 0))
        radial_reference = Vector((0, 0, 1))
        radial_expected = Matrix.Rotation(settings.grid_spin, 3, "Y") @ radial_reference
        radial_actual = (grid.map((1, 0, 1)) - grid.map((0, 0, 1))).normalized()
        assert (radial_actual - radial_expected).length < 1e-5, "Spin did not rotate the angular origin"
        center_offset = grid.map((0, 0, 0)) - (stock.low + stock.high) * 0.5
        assert abs(center_offset.x - 4.25) < 1e-4 and abs(center_offset.z - 5) < 1e-4

        settings.grid_offset_mm = (0, 0, 0)
        unshifted = _make_grid(stock, settings)
        settings.grid_offset_mm = (4.25, -3.5, 5)
        moved = (grid.map((0, 0, 0)) - unshifted.map((0, 0, 0))).dot(world_axis_in_stock)
        offset_layers = (moved - settings.grid_offset_mm[1]) / grid.axial_step
        assert abs(round(offset_layers) - offset_layers) < 1e-5, "Axial phase lost the requested offset"
        assert abs(moved) > 0.1, "The axial grid did not move"
    else:
        def on_axis(point):
            return abs(point.x) < 1e-6 and abs(point.y) < 1e-6
        assert sum(on_axis(a) and on_axis(b) for a, b, _, _ in plan.beams) == axial

    started = perf_counter()
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = bpy.context.active_object
    elapsed = perf_counter() - started
    assert result != solid and solid.hide_get()
    assert source_backup == tuple(tuple(vertex.co) for vertex in solid.data.vertices)

    bm = bmesh.new()
    try:
        bm.from_mesh(result.data)
        assert len(bm.faces) >= 20_000
        assert all(edge.is_manifold and edge.is_contiguous for edge in bm.edges)
        assert all(vertex.is_manifold for vertex in bm.verts)
        assert bm.calc_volume(signed=True) > 0.0
        components = []
        for vertex in bm.verts:
            if vertex.tag:
                continue
            vertex.tag = True
            unseen = [vertex]
            count = 0
            while unseen:
                item = unseen.pop()
                count += 1
                for edge in item.link_edges:
                    other = edge.other_vert(item)
                    if not other.tag:
                        other.tag = True
                        unseen.append(other)
            components.append(count)
        largest_fraction = max(components) / sum(components)
        print(f'Largest component {largest_fraction:.3%}; largest five sizes {sorted(components, reverse=True)[:5]}', flush=True)
        if not rotated:
            assert len(components) == 1, 'Closed CUBIC lattice has disconnected pieces'
        if not rotated:
            tree = BVHTree.FromBMesh(bm)
            to_result = result.matrix_world.inverted() @ stock.to_world
            for angle in (0, 0.2, around - 0.2, around):
                point = to_result @ grid.map((1, angle, axial // 2))
                nearest, normal, _, _ = tree.find_nearest(point)
                assert nearest is not None
                assert (point - nearest).dot(normal) < -0.0001, "Ring material was missing at the seam"
    finally:
        bm.free()

    to_stock = stock.to_world.inverted() @ result.matrix_world
    vertices = result.data.vertices
    stride = max(1, len(vertices) // 5000)
    outside = 0.0
    for index in range(0, len(vertices), stride):
        point = to_stock @ vertices[index].co
        nearest, normal, _, _ = stock.tree.find_nearest(point)
        assert nearest is not None
        outside = max(outside, (point - nearest).dot(normal))
    assert outside <= 0.02, f"Result escaped the input boundary by {outside:.4f} mm"
    print(
        f"PASS {'transformed BCC' if rotated else 'closed CUBIC'} cylinder "
        f"{len(result.data.polygons):,} faces, {len(components)} components, "
        f"{outside:.5f} mm max sampled protrusion, {elapsed:.2f}s",
        flush=True,
    )


blender_lattice.register()
try:
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0
    if '--rotated-only' not in sys.argv:
        case(False)
    case(True)
finally:
    blender_lattice.unregister()
