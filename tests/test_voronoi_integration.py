"""Run the v0.2 Voronoi integration check in a headless Blender instance."""

from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np

if "--" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1])))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True

import blender_lattice
from blender_lattice import preview


def beam_preview(source, settings):
    objects = set(bpy.context.scene.objects)
    mesh = source.data
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview.preview_state(bpy.context, source)
    assert not stale and state is not None and state.segments > 0
    assert set(bpy.context.scene.objects) == objects and source.data == mesh
    assert len(state.geometries["beams"]) >= 2
    assert np.isfinite(state.geometries["beams"]).all()
    assert not len(state.geometries["net"])
    return state


def check_closed_block(source, output, half_size):
    relative = source.matrix_world.inverted() @ output.matrix_world
    assert all(
        all(abs(a) <= b + 0.00005 for a, b in zip(relative @ vertex.co, half_size))
        for vertex in output.data.vertices
    )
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


def check_box(settings):
    half_size = (0.036, 0.027, 0.024)
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.1, 0.2, -0.1))
    source = bpy.context.active_object
    for vertex in source.data.vertices:
        for axis in range(3):
            vertex.co[axis] *= half_size[axis]
    source.data.update()
    source.rotation_euler = (0.1, 0.2, -0.4)
    bpy.context.view_layer.update()

    settings.cell = "VORONOI"
    settings.mapping = "CARTESIAN"
    settings.cell_size_mm = 20.0
    settings.voronoi_seed = 42
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 3.0
    settings.voxel_size_mm = 0.0
    settings.surface_net = True
    settings.preserve_depth_mm = 0.0
    settings.preview_mode = "BEAMS"

    first = beam_preview(source, settings)
    settings.voronoi_seed = 43
    assert preview.preview_state(bpy.context, source)[1]
    second = beam_preview(source, settings)
    assert not np.array_equal(first.geometries["beams"], second.geometries["beams"])
    settings.voronoi_seed = 42
    assert np.array_equal(first.geometries["beams"], beam_preview(source, settings).geometries["beams"])

    assert bpy.ops.lattice.generate() == {"FINISHED"}
    output = bpy.context.active_object
    assert output != source and output["lattice_cell"] == "VORONOI"
    check_closed_block(source, output, half_size)
    assert preview.preview_state(bpy.context, source) == (None, False)
    print(
        f"PASS: Cartesian Voronoi, {first.counts} sites per axis, {first.segments} beams, "
        f"one closed clipped body with {len(output.data.polygons):,} faces",
        flush=True,
    )


def check_breastplate(settings):
    assert bpy.ops.lattice.add_breastplate() == {"FINISHED"}
    source = bpy.context.active_object
    settings.cell = "VORONOI"
    settings.mapping = "CONTOUR"
    settings.depth_axis = "Y"
    settings.cell_size_mm = 26.0
    settings.voronoi_seed = 42
    settings.preserve_depth_mm = 2.0
    settings.preview_mode = "BEAMS"
    state = beam_preview(source, settings)
    print(
        f"PASS: contoured breastplate Voronoi preview, {state.counts} sites per axis, "
        f"{state.segments:,} mapped chords and {len(state.geometries['beams']) // 2:,} visible lines; "
        f"{state.solid_faces} marked faces",
        flush=True,
    )
    assert state.solid_faces > 0 and len(state.geometries["solid"])
    assert bpy.ops.lattice.clear_preview() == {"FINISHED"}


def main():
    blender_lattice.register()
    try:
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 1.0
        settings = bpy.context.scene.lattice_settings
        check_box(settings)
        check_breastplate(settings)
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
