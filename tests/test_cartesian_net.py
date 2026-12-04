"""Exercise projected Cartesian surface netting in Blender.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_cartesian_net.py.
Pass the add-on's parent directory after -- when running this test from staging.
"""

from math import radians
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))

import blender_lattice
from blender_lattice.engine import prepare_lattice
from blender_lattice.preview import preview_state


def create_sloped_pad():
    bpy.ops.mesh.primitive_cube_add(size=2)
    source = bpy.context.object
    source.data.transform(Matrix((
        (0.034, 0.0, 0.0, 0.0),
        (0.006, 0.014, 0.009, 0.0),
        (0.0, 0.0, 0.029, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )))
    bpy.context.view_layer.update()
    return source


def configure(settings):
    settings.cell = "CUBIC"
    settings.cell_size_mm = 18.0
    settings.mapping = "CARTESIAN"
    settings.depth_axis = "Y"
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 4.0
    settings.net_diameter_mm = 3.0
    settings.preserve_depth_mm = 0.0
    settings.grid_spin = radians(11.0)
    settings.grid_offset_mm = (1.7, -2.1, -0.8)
    settings.preview_mode = "BEAMS"


def line_distance(point, a, b):
    delta = b - a
    projection = (point - a).dot(delta) / delta.length_squared
    return (point - a - max(0.0, min(1.0, projection)) * delta).length


def check_depth_attachments(plan, net):
    grid = plan.grid
    stock = plan.stock
    checked = [0, 0]
    for i in range(1, grid.counts[0]):
        for k in range(1, grid.counts[2]):
            basal = grid.map((i, 0, k))
            # Test on the two sloped faces and away from the optional side/rim treatment.
            if abs(basal.x) > 30.0 or abs(basal.z) > 25.0:
                continue
            for face, sign in enumerate((1, -1)):
                origin = basal.copy()
                origin.y = stock.low.y - 1.0 if sign > 0 else stock.high.y + 1.0
                point, normal, _, _ = stock.tree.ray_cast(
                    origin, sign * Vector((0.0, 1.0, 0.0)), stock.size.y + 2.0,
                )
                assert point is not None and abs(normal.y) > 0.9
                separation = min(line_distance(point, a, b) for a, b, _, _ in net)
                assert separation <= 1.2, (
                    f"No projected net contact at depth exit {tuple(point)}, gap {separation:.2f} mm"
                )
                checked[face] += 1
    assert min(checked) >= 8, f"Too few actual depth exits checked: {checked}"
    print(f"PASS: net covers {checked[0]} front and {checked[1]} back beam exits")


def check_manifold_bake(source):
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = bpy.context.active_object
    assert result != source and result.get("lattice_source_object") == source
    bm = bmesh.new()
    try:
        bm.from_mesh(result.data)
        assert len(bm.faces) > 1000 and bm.calc_volume(signed=True) > 0.0
        assert all(edge.is_manifold and edge.is_contiguous for edge in bm.edges)
        assert all(vertex.is_manifold for vertex in bm.verts)
    finally:
        bm.free()
    print(f"PASS: generated a closed Cartesian-net lattice with {len(result.data.polygons):,} faces")


def check_sloped_pad(context, settings):
    source = create_sloped_pad()
    assert not settings.cartesian_surface_net, "Existing Cartesian grids should remain opt-in"
    configure(settings)
    off = prepare_lattice(context, source, settings)
    assert not off.net_segments and abs(off.voxel - settings.diameter_mm / 3.0) < 1e-6
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert state is not None and not stale and not len(state.geometries["net"])

    settings.cartesian_surface_net = True
    assert preview_state(context, source) == (state, True)
    plan = prepare_lattice(context, source, settings)
    net_ids = set(plan.net_segments)
    assert net_ids and all(i < plan.feature_start for i in net_ids)
    assert abs(plan.voxel - settings.net_diameter_mm / 3.0) < 1e-6
    assert [segment for i, segment in enumerate(plan.beams) if i not in net_ids] == off.beams
    net = [plan.beams[i] for i in net_ids]
    assert all(abs(a - 1.5) < 1e-6 and abs(b - 1.5) < 1e-6 for _, _, a, b in net)
    check_depth_attachments(plan, net)

    before = len(bpy.data.objects), len(bpy.data.meshes)
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert state is not None and not stale
    assert len(state.geometries["beams"]) and len(state.geometries["net"])
    assert before == (len(bpy.data.objects), len(bpy.data.meshes))
    print("PASS: stale detection, net diameter, and dedicated net preview geometry")
    check_manifold_bake(source)


def create_ring(context):
    outer = ((-0.037, -0.031), (0.037, -0.031), (0.037, 0.031), (-0.037, 0.031))
    inner = ((-0.012, -0.010), (0.012, -0.010), (0.012, 0.010), (-0.012, 0.010))
    vertices = [(x, y, z) for y in (-0.012, 0.012) for x, z in outer + inner]
    faces = []
    for i in range(4):
        k = (i + 1) % 4
        face = (i, k, k + 4, i + 4)
        faces.append(face)
        faces.append(tuple(index + 8 for index in reversed(face)))
        faces.append((k, i, i + 8, k + 8))
        faces.append((i + 4, k + 4, k + 12, i + 12))
    mesh = bpy.data.meshes.new("Ring stock")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    source = bpy.data.objects.new("Ring stock", mesh)
    context.collection.objects.link(source)
    context.view_layer.update()
    return source


def check_stock_opening(context, settings):
    source = create_ring(context)
    settings.grid_spin = 0.0
    settings.grid_offset_mm = (0.0, 0.0, 0.0)
    plan = prepare_lattice(context, source, settings)
    assert plan.net_segments
    for index in plan.net_segments:
        a, b, _, _ = plan.beams[index]
        for step in range(11):
            p = a.lerp(b, step / 10.0)
            assert abs(p.x) >= 10.0 or abs(p.z) >= 8.0, f"Projected net crosses the opening at {tuple(p)}"
    print("PASS: projection leaves the stock opening clear")


if __name__ == "__main__":
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        settings = context.scene.lattice_settings
        check_sloped_pad(context, settings)
        check_stock_opening(context, settings)
    finally:
        blender_lattice.unregister()
