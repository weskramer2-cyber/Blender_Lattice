"""Exercise all lattice presets through Blender's preview and generation operators."""

from collections import Counter
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blender_lattice
from blender_lattice import preview
from blender_lattice.cell_library import CELL_LABELS, SHEET_CELLS
from blender_lattice.graph import iter_lattice, iter_surface_net


_LEGACY = ("CUBIC", "BCC", "OCTET", "VORONOI", "GYROID", "KELVIN")


def check_graph(cell, settings):
    counts = (2, 2, 2)
    points, edges = iter_lattice(cell, counts, settings=settings)
    assert all(0 <= value <= 2 for point in points for value in point), cell
    assert len(edges) == len(set(edges)) and all(a != b for a, b in edges), cell
    for axis in range(3):
        # Identify equivalent planar repeat boundaries before comparing faces.
        boundary = tuple({tuple(value % 1.0 for dim, value in enumerate(point) if dim != axis)
                          for point in points if point[axis] == end}
                         for end in (0, counts[axis]))
        assert boundary[0] and boundary[0] == boundary[1], (cell, axis)
        net_points, net_edges = iter_surface_net(cell, counts, axis, settings=settings)
        assert net_edges and all(point[axis] in (0, counts[axis]) for point in net_points), cell


def check_presets(context):
    bpy.ops.mesh.primitive_cube_add(size=12.5)
    stock = context.active_object
    settings = context.scene.lattice_settings
    context.scene.unit_settings.system = "METRIC"
    context.scene.unit_settings.scale_length = 0.001
    settings.auto_preview = False
    settings.mapping = "CARTESIAN"
    settings.preview_mode = "BEAMS"
    settings.cell_size_mm = 6.4
    settings.tpms_period_mm = 7.5
    settings.tpms_wall_mm = 0.7
    settings.diameter_mm = 1.05
    settings.mesh_method = "DENSE"
    settings.preserve_depth_mm = 0.0

    items = {item.identifier: item.value for item in settings.bl_rna.properties["cell"].enum_items
             if item.identifier}
    assert set(items) == set(CELL_LABELS) and len(items) == 31
    assert [items[cell] for cell in _LEGACY] == list(range(len(_LEGACY)))

    for cell in CELL_LABELS:
        settings.cell = cell
        if cell not in SHEET_CELLS and cell != "VORONOI":
            check_graph(cell, settings)
        assert bpy.ops.lattice.preview() == {"FINISHED"}, cell
        state, stale = preview.preview_state(context, stock)
        assert not stale
        if cell in SHEET_CELLS:
            assert state.tpms_faces is not None and state.tpms_faces.size, cell
        else:
            assert state.geometries["beams"].size, cell

        assert bpy.ops.lattice.generate() == {"FINISHED"}, cell
        result = context.active_object
        assert result.get("lattice_cell") == cell, cell
        mesh = result.data
        edge_degrees = Counter(edge for face in mesh.polygons for edge in face.edge_keys)
        assert edge_degrees and set(edge_degrees.values()) == {2}, cell
        print(f"PASS {cell}: preview and {len(mesh.polygons):,}-face closed mesh", flush=True)

        bpy.data.objects.remove(result, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        context.view_layer.objects.active = stock
        stock.select_set(True)


if __name__ == "__main__":
    blender_lattice.register()
    try:
        check_presets(bpy.context)
    finally:
        blender_lattice.unregister()
