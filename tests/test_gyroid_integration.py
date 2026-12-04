"""Verify the gyroid TPMS shaded preview, clipped bake, and kept-solid faces.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_gyroid_integration.py.
Pass the package's parent directory after -- when running from staging.
"""

from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
sys.dont_write_bytecode = True

import blender_lattice
from blender_lattice import preview
from blender_lattice.solid_faces import PRESERVE_ATTRIBUTE


HALF_SIZE = (0.028, 0.021, 0.018)


def create_stock(context):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.09, -0.11, 0.05))
    source = context.active_object
    for vertex in source.data.vertices:
        for axis, span in enumerate(HALF_SIZE):
            vertex.co[axis] *= span
    source.data.update()
    source.rotation_euler = (0.10, 0.23, -0.34)
    context.view_layer.update()
    return source


def check_preview(context, source):
    objects = set(context.scene.objects)
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview.preview_state(context, source)
    assert state is not None and not stale and set(context.scene.objects) == objects
    assert "grid" not in state.geometries and not len(state.geometries.get("beams", ()))
    points = state.geometries["tpms"]
    faces = state.tpms_faces
    assert len(points) >= 48 and np.isfinite(points).all()
    assert faces is not None and faces.shape[1] == 3 and len(faces) >= 48
    assert 0 <= faces.min() <= faces.max() < len(points)
    triangles = points[faces]
    longest = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max()
    assert longest < 0.010, f"A clipped preview triangle spans {1000 * longest:.2f} mm"
    local = source.matrix_world.inverted()
    assert all(
        all(abs(value) <= bound + 0.00005 for value, bound in zip(local @ Vector(point), HALF_SIZE))
        for point in points
    ), "TPMS shaded preview exceeded the source solid"
    return len(faces)


def baked_output(context, source):
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    output = context.active_object
    assert output != source and output["lattice_cell"] == "GYROID"
    assert output["lattice_mesh_method"] == "IMPLICIT"
    assert output["lattice_source_object"] == source and source.hide_get()
    assert preview.preview_state(context, source) == (None, False)
    relative = source.matrix_world.inverted() @ output.matrix_world
    assert all(
        all(abs(value) <= bound + 0.00005 for value, bound in zip(relative @ vertex.co, HALF_SIZE))
        for vertex in output.data.vertices
    ), "Gyroid bake exceeded the source solid"
    bm = bmesh.new()
    try:
        bm.from_mesh(output.data)
        assert len(bm.faces) > 1000
        assert all(edge.is_manifold and edge.is_contiguous for edge in bm.edges)
        assert all(vertex.is_manifold for vertex in bm.verts)
        fill = bm.calc_volume(signed=True) / (8.0 * np.prod(HALF_SIZE))
        assert 0.12 < fill < 0.85, f"Expected a porous positive gyroid volume, got fill {fill:.2%}"
    finally:
        bm.free()
    return output, fill


def first_face_hits(source, output):
    frame = output.matrix_world.inverted() @ source.matrix_world
    direction = frame.to_3x3() @ Vector((0.0, 1.0, 0.0))
    hits = 0
    for x in np.linspace(-0.021, 0.021, 9):
        for z in np.linspace(-0.013, 0.013, 7):
            origin = frame @ Vector((x, -HALF_SIZE[1] - 0.002, z))
            success, _, _, _ = output.ray_cast(origin, direction, distance=0.0022)
            hits += success
    return hits


def main():
    context = bpy.context
    context.scene.unit_settings.system = "METRIC"
    context.scene.unit_settings.scale_length = 1.0
    settings = context.scene.lattice_settings
    settings.cell = "GYROID"
    settings.tpms_period_mm = 24.0
    settings.tpms_wall_mm = 2.8
    settings.mapping = "NORMAL_FLOW"
    settings.preview_mode = "BEAMS"
    settings.preserve_depth_mm = 0.0
    settings.use_edge_beams = False
    source = create_stock(context)

    triangles = check_preview(context, source)
    first, fill = baked_output(context, source)
    unmarked_hits = first_face_hits(source, first)
    assert unmarked_hits <= 58, f"Fixture should have open areas on the unmarked face ({unmarked_hits}/63 hits)"
    print(f"PASS: gyroid preview {triangles:,} shaded triangles; {len(first.data.polygons):,} closed faces, fill {fill:.1%}", flush=True)

    assert bpy.ops.lattice.show_source() == {"FINISHED"}
    assert context.active_object == source and not source.hide_get()
    marker = source.data.attributes.new(PRESERVE_ATTRIBUTE, "BOOLEAN", "FACE")
    face = min(source.data.polygons, key=lambda polygon: polygon.normal.y)
    marker.data[face.index].value = True
    source.data.update()
    context.view_layer.update()
    settings.preserve_depth_mm = 2.0
    check_preview(context, source)
    with_skin, skin_fill = baked_output(context, source)
    covered = first_face_hits(source, with_skin)
    assert covered == 63, f"The kept-solid face left open areas ({covered}/63 hits)"
    assert skin_fill > fill
    print(f"PASS: the marked face is covered at all {covered} probes in the gyroid bake", flush=True)


if __name__ == "__main__":
    blender_lattice.register()
    try:
        main()
    finally:
        blender_lattice.unregister()
