"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_preview.py.

Pass the package's parent directory after -- when running this script from staging.
"""

from pathlib import Path
import sys

import bpy
import numpy as np


script = Path(__file__).resolve()
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else script.parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice import preview
from blender_lattice.solid_faces import PRESERVE_ATTRIBUTE


def create_stock(context):
    bpy.ops.mesh.primitive_cube_add(size=0.040, location=(0.10, -0.05, 0.20))
    source = context.active_object
    source.scale = (1.0, 0.60, 0.85)
    mesh = source.data

    mask = mesh.attributes.new(PRESERVE_ATTRIBUTE, "BOOLEAN", "FACE")
    bottom = min(mesh.polygons, key=lambda face: face.normal.z)
    mask.data[bottom.index].value = True
    group = source.vertex_groups.new(name="Protect top")
    group.add([vertex.index for vertex in mesh.vertices if vertex.co.z > 0.0], 1.0, "REPLACE")

    settings = context.scene.lattice_settings
    settings.cell = "BCC"
    settings.cell_size_mm = 12.0
    settings.mapping = "CONTOUR"
    settings.depth_axis = "Y"
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 3.0
    settings.surface_net = True
    settings.net_diameter_mm = 2.5
    settings.preserve_depth_mm = 2.0
    settings.solid_weight_group = group.name
    settings.solid_weight_threshold = 0.7
    settings.preview_solid_faces = True
    context.view_layer.update()
    return source


def snapshots(context, source):
    ids = tuple(
        frozenset(item.as_pointer() for item in getattr(bpy.data, name))
        for name in ("objects", "meshes", "node_groups", "volumes", "curves",
                     "pointclouds", "collections", "materials")
    )
    view_state = (
        context.view_layer.objects.active, set(context.selected_objects), context.mode,
        tuple((obj.as_pointer(), obj.hide_get(), obj.hide_viewport) for obj in context.view_layer.objects),
    )
    stock = (
        source.matrix_world.copy(), tuple(tuple(vertex.co) for vertex in source.data.vertices),
        tuple(tuple(face.vertices) for face in source.data.polygons),
        tuple(flag.value for flag in source.data.attributes[PRESERVE_ATTRIBUTE].data),
    )
    return ids, view_state, stock


def refresh(context, source):
    before = snapshots(context, source)
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    assert snapshots(context, source) == before, "Preview modified Blender datablocks, stock or view state"
    state, stale = preview.preview_state(context, source)
    assert state is not None and not stale, "Preview did not refresh"
    assert state.segments > 0 and all(count > 0 for count in state.counts)
    assert 0 < state.triangle_range[0] <= state.triangle_range[1]
    assert state.solid_faces == 2, "Preview should count one explicit face plus one painted face"
    assert state.geometries["solid"].shape == (12, 3), "Two preserved quads need four overlay triangles"
    return state


def check_modes(context, source):
    settings = context.scene.lattice_settings
    settings.preview_mode = "GRID"
    grid = refresh(context, source)
    assert set(grid.geometries) == {"grid", "solid"}
    assert len(grid.geometries["grid"]) > 0

    settings.grid_pitch_mm = (12.0, 0.0, 8.0)
    cached, stale = preview.preview_state(context, source)
    assert cached is grid and stale, "Changing an axis pitch must invalidate the preview"
    refreshed_grid = refresh(context, source)
    assert refreshed_grid.counts != grid.counts
    assert not np.array_equal(refreshed_grid.geometries["grid"], grid.geometries["grid"])
    source.location.x += 0.005
    context.view_layer.update()
    assert preview.preview_state(context, source) == (refreshed_grid, True), (
        "Changing source placement must invalidate the preview"
    )
    moved_grid = refresh(context, source)
    assert np.allclose(
        moved_grid.geometries["grid"] - refreshed_grid.geometries["grid"],
        (0.005, 0.0, 0.0),
        atol=1e-6,
    ), "Refreshing a moved source should move every grid point"

    settings.preview_mode = "BEAMS"
    beams = refresh(context, source)
    assert set(beams.geometries) == {"beams", "net", "solid"}
    assert all(len(beams.geometries[kind]) > 0 for kind in ("beams", "net"))
    settings.preview_mode = "VOXELS"
    voxels = refresh(context, source)
    assert len(voxels.geometries["voxels"]) > 0
    assert voxels.preview_voxel is not None and voxels.preview_voxel >= voxels.voxel
    print(
        f"PASS: Grid, Beams + Net, and Voxels previews ({len(voxels.geometries['voxels']):,} samples), "
        "settings and transform invalidation, painted and marked faces, no Blender datablock changes"
    )


def check_generation(context, source):
    context.scene.lattice_settings.grid_pitch_mm = (0.0, 0.0, 0.0)
    refresh(context, source)
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = context.active_object
    assert result != source and result.get("lattice_source_object") == source
    assert source.hide_get() and not result.hide_get()
    assert preview.preview_state(context, source) == (None, False), "Generation must clear the overlay"

    refresh(context, source)
    assert context.active_object == result and source.hide_get()
    assert bpy.ops.lattice.clear_preview() == {"FINISHED"}
    assert preview.preview_state(context, source) == (None, False)
    print("PASS: Final generation clears the overlay; previewing from a result preserves the hidden source")


def main():
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        source = create_stock(context)
        check_modes(context, source)
        check_generation(context, source)
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
