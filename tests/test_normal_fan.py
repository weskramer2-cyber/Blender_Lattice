"""Verify Surface Normal columns, preview and net joins in Blender.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_normal_fan.py.
Pass the add-on's parent directory after -- when staging. An optional second argument
loads an exported stock object for a separate reproduction run.
"""

from pathlib import Path
import sys
from time import perf_counter

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
repo = Path(args[0]) if args else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice.engine import PreviewDeferred, Stock, _make_grid, prepare_lattice
from blender_lattice.preview import preview_state, update_preview


def mapped(grid, i, k, fraction):
    return grid.map((i, grid.counts[1] * fraction, k))


def projected_direction(vector):
    return Vector((vector.x, vector.y)).normalized()


def endpoint_keys(points):
    return {tuple(round(value, 5) for value in point) for point in points}


def near_stock_column(grid, x, z):
    return round((x - grid.start.x) / grid.pitch[0]), round((z - grid.start.z) / grid.pitch[2])


def check_on_surface(stock, point):
    nearest, normal, _, distance = stock.tree.find_nearest(point)
    assert nearest is not None and distance < 0.02, f"Endpoint is {distance} mm away from stock"
    return normal


def check_paths(raw, axial):
    chosen = []
    for sign in (-1, 1):
        i, k = near_stock_column(raw, sign * 130.0, 0.0)
        column = [mapped(raw, i, k, n / 64) for n in range(65)]
        assert all(point is not None for point in column), f"Missing side guide {i}, {k}"
        start, end = column[0], column[-1]
        front = check_on_surface(raw.stock, start)
        back = check_on_surface(raw.stock, end)
        assert front.y < 0 < back.y
        axial_start, axial_end = (mapped(axial, i, k, fraction) for fraction in (0.0, 1.0))
        assert (axial_start - start).length < 0.02, "The original front stock anchor moved"
        assert abs(axial_end.x - axial_start.x) < 0.0001, "The comparison guide should be axial"
        inward = -sign * (end.x - start.x)
        tangent_match = projected_direction(column[16] - start).dot(projected_direction(-front))
        print(f"Side x={start.x:.2f}, z={start.z:.2f}: {inward:.2f} mm inward, "
              f"front-quarter XY normal dot={tangent_match:.5f}", flush=True)
        assert inward >= 12.0, f"The normal fan did not move the opposite endpoint inward ({inward:.2f} mm)"
        assert tangent_match > 0.970, "The first quarter of the guide does not follow the top-section normal"

        steps = [b - a for a, b in zip(column, column[1:])]
        assert all(step.y > 0.0001 for step in steps), "A depth guide doubled back along Y"
        assert min(-sign * step.x for step in steps) > -0.02, "A near-side guide reversed sideways"
        assert min(a.normalized().dot(b.normalized()) for a, b in zip(steps, steps[1:])) > 0.95
        for point in column[1:-1]:
            nearest, normal, _, _ = raw.stock.tree.find_nearest(point)
            assert (point - nearest).dot(normal) < 0.02, "A guide exited the stock before its final anchor"
        chosen.append((i, k, start, end))
    return chosen


def check_net(plan, chosen):
    grid = plan.grid
    net = set(plan.net_segments)
    assert net, "The 2 mm surface net has no beam segments"
    net_points = endpoint_keys(p for index in net for p in plan.beams[index][:2])
    beam_points = endpoint_keys(
        p for index, beam in enumerate(plan.beams[:plan.feature_start]) if index not in net for p in beam[:2]
    )
    anchors = []
    for i, k, front, rear in chosen:
        start, end = (mapped(grid, i, k, n) for n in (0.0, 1.0))
        assert abs(start.y - front.y - 0.36) < 0.01
        assert abs(rear.y - end.y - 0.36) < 0.01
        keys = endpoint_keys((start, end))
        assert keys <= net_points and keys <= beam_points, "Net and depth guides must share anchor coordinates"
        anchors.extend((start, end))
    return anchors


def check_wire(context, source, settings, stock, anchors):
    settings.preview_mode = "GRID"
    before = len(bpy.data.objects), len(bpy.data.meshes)
    started = perf_counter()
    update_preview(context, source, settings, automatic=True)
    state, stale = preview_state(context, source)
    assert state is not None and not stale
    grid_points = state.geometries["grid"]
    depth_points = state.geometries["depth"]
    assert len(grid_points) and len(depth_points) and np.isfinite(depth_points).all()
    for point in anchors:
        world = stock.to_world @ point
        assert np.any(np.linalg.norm(depth_points - world, axis=1) < 2e-6), "Wire omitted a shared net guide anchor"
    assert before == (len(bpy.data.objects), len(bpy.data.meshes))
    assert context.active_object == source and not source.hide_get()
    print(f"Wire shows {len(depth_points) // 2:,} depth chords and {len(grid_points) // 2:,} planar chords in "
          f"{perf_counter() - started:.2f} s", flush=True)


def check_octet_auto_preview(context, source, settings):
    settings.cell = "OCTET"
    settings.cell_size_mm = 15.0
    settings.preview_mode = "BEAMS"
    state = update_preview(context, source, settings, automatic=True)
    assert len(state.geometries["beams"]) and len(state.geometries["net"])
    settings.cell_size_mm = 10.0
    try:
        update_preview(context, source, settings, automatic=True)
    except PreviewDeferred:
        assert preview_state(context, source) == (state, True)
    else:
        raise AssertionError("A denser 10 mm Octet preview should wait for manual refresh")
    print("PASS: 15 mm Octet auto-refreshes and 10 mm Octet waits for manual refresh")


def load_stock(context):
    if len(args) > 1:
        with bpy.data.libraries.load(args[1]) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        source = next(obj for obj in data_to.objects if obj and obj.type == "MESH")
        context.collection.objects.link(source)
        source.hide_set(False)
        for selected in context.selected_objects:
            selected.select_set(False)
        source.select_set(True)
        context.view_layer.objects.active = source
        return source
    assert bpy.ops.lattice.add_breastplate() == {"FINISHED"}
    return context.active_object


def main():
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        source = load_stock(context)
        context.view_layer.update()
        settings = context.scene.lattice_settings
        settings.cell = "CUBIC"
        settings.cell_size_mm = 10.0
        settings.depth_axis = "Y"
        settings.normal_alignment = "BOTH"
        settings.thickness_mode = "UNIFORM"
        settings.diameter_mm = 2.0
        settings.net_diameter_mm = 2.0
        settings.use_edge_beams = True
        settings.preserve_depth_mm = 2.0
        settings.surface_net = False

        stock = Stock(context, source, settings)
        settings.mapping = "CONTOUR"
        axial = _make_grid(stock, settings)
        settings.mapping = "NORMAL_FLOW"
        raw = _make_grid(stock, settings)
        chosen = check_paths(raw, axial)

        settings.surface_net = True
        started = perf_counter()
        plan = prepare_lattice(context, source, settings)
        anchors = check_net(plan, chosen)
        print(f"Plan has {len(plan.beams):,} chords and shared 2 mm net anchors in "
              f"{perf_counter() - started:.2f} s", flush=True)
        check_wire(context, source, settings, plan.stock, anchors)
        print("PASS: 10 mm Cubic breastplate auto-refreshes, fans inward, and shares both net anchors")
        check_octet_auto_preview(context, source, settings)
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
