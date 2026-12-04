"""Exercise Surface Normals preparation, preview, and mesh generation in Blender."""
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice.engine import _make_grid, prepare_lattice
from blender_lattice.preview import preview_state


def mapped(grid, fraction):
    x, y, z = grid.counts
    return grid.map((x * 0.5, y * fraction, z * 0.5))


def test_tilted_pad():
    bpy.ops.mesh.primitive_cube_add(size=2)
    source = bpy.context.object
    transform = Matrix.Rotation(0.4, 4, "X") @ Matrix.Diagonal((0.065, 0.019, 0.058, 1))
    source.data.transform(transform)
    bpy.context.view_layer.update()

    settings = bpy.context.scene.lattice_settings
    settings.cell = "CUBIC"
    settings.cell_size_mm = 25.0
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 4.0
    settings.net_diameter_mm = 3.0
    settings.surface_net = False
    settings.preserve_depth_mm = 0.0
    settings.depth_axis = "Y"
    settings.mapping = "CONTOUR"
    legacy = prepare_lattice(bpy.context, source, settings)
    stock = legacy.stock

    settings.mapping = "NORMAL_FLOW"
    expected_normal = Matrix.Rotation(0.4, 3, "X") @ Vector((0, 1, 0))
    axis = Vector((0, 1, 0))
    for profile in ("FRONT", "BACK", "BOTH"):
        settings.normal_alignment = profile
        grid = _make_grid(stock, settings)
        start, end = mapped(grid, 0.0), mapped(grid, 1.0)
        front = (mapped(grid, 0.001) - start).normalized()
        back = (end - mapped(grid, 0.999)).normalized()
        assert (start - mapped(legacy.grid, 0.0)).length < 1e-5
        assert (end - mapped(legacy.grid, 1.0)).length < 1e-5
        assert front.dot(expected_normal if profile in {"FRONT", "BOTH"} else axis) > 0.9999
        assert back.dot(expected_normal if profile in {"BACK", "BOTH"} else axis) > 0.9999
        assert max(abs(mapped(grid, i / 4).z - start.z) for i in range(1, 4)) > 0.5

    settings.normal_alignment = "BOTH"
    settings.surface_net = True
    plan = prepare_lattice(bpy.context, source, settings)
    assert plan.net_segments
    assert abs((mapped(plan.grid, 0.0) - start).y - 0.54) < 0.005
    assert abs((end - mapped(plan.grid, 1.0)).y - 0.54) < 0.005

    settings.preview_mode = "BEAMS"
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(bpy.context, source)
    assert state is not None and not stale and state.segments > 0, "No Surface Normals beam preview was built"
    assert bpy.context.active_object == source

    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = bpy.context.active_object
    assert result != source and source.hide_get()
    bm = bmesh.new()
    try:
        bm.from_mesh(result.data)
        assert len(bm.faces) > 1000
        assert all(edge.is_manifold and edge.is_contiguous for edge in bm.edges)
        assert all(vertex.is_manifold for vertex in bm.verts)
        assert bm.calc_volume(signed=True) > 0
    finally:
        bm.free()
    print(f"PASS integrated normal-flow preview ({state.segments:,} segments) and generation "
          f"({len(result.data.polygons):,} closed faces)")


if __name__ == "__main__":
    blender_lattice.register()
    try:
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 1
        test_tilted_pad()
    finally:
        blender_lattice.unregister()
