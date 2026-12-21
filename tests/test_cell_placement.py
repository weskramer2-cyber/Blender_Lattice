"""Exercise the unit-cell edit and repeat controls through Blender's public entry points."""

from math import isclose, pi, tau
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_lattice
from test_radial_integration import make_shell
from test_spherical_integration import make_dome
from blender_lattice import cell_view, preview
from blender_lattice.cell_domain import FIXED_PITCH, quarter_turn, resolve_axis
from blender_lattice.engine import prepare_lattice
from blender_lattice.graph import cell_segments, iter_lattice
from blender_lattice.gyroid import sample_sheet_field


def closed(mesh):
    check = bmesh.new()
    try:
        check.from_mesh(mesh)
        assert check.faces
        assert all(edge.is_manifold and edge.is_contiguous for edge in check.edges)
    finally:
        check.free()


def test_cell_editor(settings):
    settings.cell = "TET_HEX"
    assert bpy.ops.lattice.rotate_cell(axis=1) == {"FINISHED"}
    assert settings.cell_orientation == quarter_turn(0, 1, 1)
    settings.cell_crop_min = (0.0, 0.0, 0.5)
    preview_segments = set(tuple(sorted(edge)) for edge in cell_segments(settings.cell, settings))
    original = set(tuple(sorted(edge)) for edge in cell_segments(settings.cell, settings, edited=False))
    assert preview_segments and preview_segments != original
    assert min(point[0] for edge in preview_segments for point in edge) >= 0.5
    points, edges = iter_lattice(settings.cell, (1, 1, 1), settings=settings)
    assert set(tuple(sorted(points[i] for i in edge)) for edge in edges) == preview_segments
    ghost, visual, triangles = cell_view._shape(cell_view._signature(settings))
    assert ghost and len(visual) == len(preview_segments) and triangles is None

    settings.cell_crop_fit[2] = True
    fitted = set(tuple(sorted(edge)) for edge in cell_segments(settings.cell, settings))
    assert min(p[0] for edge in fitted for p in edge) == 0.0
    assert max(p[0] for edge in fitted for p in edge) == 1.0
    assert not any(a[0] == b[0] == 0.0 for a, b in fitted)
    assert {edge for edge in fitted if all(p[0] == 1.0 for p in edge)} == {
        edge for edge in preview_segments if all(p[0] == 1.0 for p in edge)
    }
    points, edges = iter_lattice(settings.cell, (1, 1, 1), settings=settings)
    assert set(tuple(sorted(points[i] for i in edge)) for edge in edges) == fitted
    settings.unit_cell_edit_mode = "CROP"
    _, visual, _ = cell_view._shape(cell_view._signature(settings))
    assert set(tuple(sorted(edge)) for edge in visual) == preview_segments
    settings.unit_cell_edit_mode = "ROTATE"
    _, visual, _ = cell_view._shape(cell_view._signature(settings))
    assert set(tuple(sorted(edge)) for edge in visual) == fitted
    settings.cell_crop_fit[2] = False
    assert bpy.ops.lattice.rotate_cell(reset=True) == {"FINISHED"}

    dial = cell_view._TurnHandle(1)
    dial.anchor(settings)
    dial.set(-0.5 * pi)
    assert settings.cell_orientation == quarter_turn(0, 1, -1)
    arrow = cell_view._CropHandle(2, False)
    arrow.anchor(settings, 2)
    arrow.set(-0.5)
    assert isclose(settings.cell_crop_min[2], 0.75)
    assert bpy.ops.lattice.rotate_cell(reset=True) == {"FINISHED"}
    settings.cell_crop_min = (0, 0, 0)


def test_placement(settings, stock):
    settings.mapping = "CARTESIAN"
    settings.cell = "TET_HEX"
    settings.repeat_mode_x = "PITCH"
    settings.repeat_mode_y = "COUNT"
    settings.repeat_mode_z = "COUNT"
    settings.axis_repeat_count = (1, 4, 1)
    settings.grid_pitch_mm = (5, 0, 0)
    settings.diameter_mm = 0.9
    settings.preview_mode = "BEAMS"
    bpy.ops.lattice.rotate_cell(axis=1)
    settings.cell_crop_max = (1, 1, 0.67)
    plan = prepare_lattice(bpy.context, stock, settings)
    assert plan.grid.counts == (5, 4, 1)
    assert np.allclose(plan.grid.pitch, (5, 4.25, 8))
    assert isclose(plan.grid.map((1, 0, 0)).x - plan.grid.map((0, 0, 0)).x, 5)
    state = preview.update_preview(bpy.context, stock, settings)
    assert state.segments == len(plan.beams) and state.pitches == plan.grid.pitch
    settings.cell_crop_max[2] = 0.72
    assert preview.preview_state(bpy.context, stock)[1]
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    closed(bpy.context.active_object.data)


def test_sheet(settings, stock):
    stock.hide_set(False)
    bpy.context.view_layer.objects.active = stock
    settings.cell = "GYROID"
    settings.tpms_period_mm = 7.0
    settings.tpms_wall_mm = 0.8
    settings.axis_repeat_count = (1, 4, 2)
    settings.cell_crop_max = (1.0, 1.0, 0.73)
    cropped = prepare_lattice(bpy.context, stock, settings).gyroid
    settings.cell_crop_fit[2] = True
    plan = prepare_lattice(bpy.context, stock, settings).gyroid
    assert plan.fitted_crop == (False, False, True)
    assert plan.counts == (5, 4, 2)
    assert np.allclose(plan.pitch, (5, 4.25, 4))
    _, _, cell = cell_view._shape(cell_view._signature(settings))
    assert cell.shape[1] == 3 and len(cell)
    coords = tuple(np.linspace(a, a + b, 11) for a, b in zip(plan.stock.low, plan.pitch))
    field = sample_sheet_field(plan, coords)
    assert not np.allclose(field, sample_sheet_field(cropped, coords))
    displaced = (coords[0] + plan.pitch[0], *coords[1:])
    assert np.allclose(field, sample_sheet_field(plan, displaced), atol=1e-6)
    state = preview.update_preview(bpy.context, stock, settings)
    assert len(state.tpms_faces) > 0
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    closed(bpy.context.active_object.data)
    settings.cell_crop_fit[2] = False


def test_curved_placement(settings):
    context = bpy.context
    context.scene.unit_settings.scale_length = 1.0
    settings.cell = "BCC"
    settings.cell_crop_max = (1, 1, 1)
    settings.mapping = "RADIAL"
    settings.radial_axis = "Z"
    settings.repeat_mode_x, settings.repeat_mode_y, settings.repeat_mode_z = "COUNT", "COUNT", "PITCH"
    settings.axis_repeat_count = (2, 12, 1)
    settings.radial_pitch_mm = (0, 0, 7)
    wrap = make_shell(context, full_ring=True)
    grid = prepare_lattice(context, wrap, settings).grid
    assert grid.counts == (2, 12, 11)
    assert isclose(grid.pitch[2], 7)
    assert (grid.map((1, 0, 5)) - grid.map((1, 12, 5))).length < 1e-4
    assert isclose(grid.map((1, 1, 11)).z - grid.map((1, 1, 10)).z, 7, abs_tol=1e-4)

    settings.mapping = "SPHERICAL"
    settings.spherical_pole = "AUTO"
    settings.repeat_mode_x, settings.repeat_mode_y, settings.repeat_mode_z = "COUNT", "PITCH", "COUNT"
    settings.axis_repeat_count = (2, 1, 11)
    settings.spherical_pitch_mm = (0, 9, 0)
    dome = make_dome(context)
    grid = prepare_lattice(context, dome, settings).grid
    assert grid.counts[0] == 2 and grid.counts[2] == 11
    assert isclose(grid.pitch[1], 9)


def test_stock_units_and_defaults():
    scene = bpy.context.scene
    settings = scene.lattice_settings
    assert settings.thickness_mode == "UNIFORM"
    for name in ("diameter_mm", "end_diameter_mm", "net_diameter_mm",
                 "preserve_depth_mm", "edge_beam_diameter_mm"):
        assert getattr(settings, name) == 2.5, name
    cube = bpy.context.active_object
    assert blender_lattice._stock_dimensions_mm(cube, scene.unit_settings) == (2000.0,) * 3
    assert bpy.ops.lattice.use_millimeter_coordinates() == {"FINISHED"}
    assert np.allclose(blender_lattice._stock_dimensions_mm(cube, scene.unit_settings), (2.0,) * 3)
    assert tuple(cube.dimensions) == (2.0,) * 3


def main():
    blender_lattice.register()
    test_stock_units_and_defaults()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 0.001
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    stock = bpy.context.active_object
    stock.dimensions = (23, 17, 8)
    bpy.context.view_layer.update()
    settings = bpy.context.scene.lattice_settings
    test_cell_editor(settings)
    test_placement(settings, stock)
    test_sheet(settings, stock)
    test_curved_placement(settings)
    count, pitch = resolve_axis(tau * 15, tau * 15 / 12, FIXED_PITCH, 1, closed=True)
    assert count == 12 and isclose(pitch * count, tau * 15)
    try:
        resolve_axis(tau * 15, 5.0, FIXED_PITCH, 1, closed=True)
    except ValueError as error:
        assert "Fixed Count" in str(error)
    else:
        raise AssertionError("Incompatible fixed arc pitch accepted")
    print("PASS: unit-cell editing, independent pitch/count, seamless arc policy and closed beam/sheet bakes")


if __name__ == "__main__":
    main()
