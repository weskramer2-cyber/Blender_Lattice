"""Check the thin-wall gyroid bake and shaded preview.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_thin_gyroid.py.
Pass -- <repo> <marked-stock.blend> to repeat the bake on a copied breastplate.
"""

from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter


import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
repo = Path(args[0]) if args else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
sys.dont_write_bytecode = True

import blender_lattice
from blender_lattice import engine
from blender_lattice.engine import Stock
from blender_lattice.feature_edges import FEATURE_ATTRIBUTE, set_edge_marks
from blender_lattice.preview import preview_state
from blender_lattice.solid_faces import PRESERVE_ATTRIBUTE
from blender_lattice.volume import VolumeBudgetError


HALF_SIZE = (0.028, 0.021, 0.018)
REQUESTED_WALL = 1.2


def select_stock(context, source):
    for selected in context.selected_objects:
        selected.select_set(False)
    source.hide_set(False)
    source.select_set(True)
    context.view_layer.objects.active = source
    context.view_layer.update()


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


def triangle_preview(context, source):
    objects = set(context.scene.objects)
    meshes = set(bpy.data.meshes)
    started = perf_counter()
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert state is not None and not stale
    assert set(context.scene.objects) == objects and set(bpy.data.meshes) == meshes
    assert "grid" not in state.geometries and not len(state.geometries.get("beams", ()))
    vertices = np.asarray(state.geometries["tpms"])
    faces = np.asarray(state.tpms_faces)
    assert vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all()
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) >= 100
    assert 0 <= faces.min() <= faces.max() < len(vertices)
    return vertices[faces], perf_counter() - started


def ray_thickness(mesh):
    """Measure distance across the physical sheet along inward face normals."""
    mesh.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(mesh)
    thickness = []
    probes = 0
    stride = max(1, len(mesh.faces) // 1200)
    for index in range(0, len(mesh.faces), stride):
        face = mesh.faces[index]
        point = face.calc_center_median()
        if any(abs(value) > limit - 0.004 for value, limit in zip(point, HALF_SIZE)):
            continue
        direction = -face.normal
        if direction.length_squared < 0.9:
            continue
        probes += 1
        inset = 0.00002
        _, hit_normal, _, distance = tree.ray_cast(point + direction * inset, direction, 0.004)
        if hit_normal is not None and hit_normal.dot(direction) > 0.5:
            thickness.append((distance + inset) * 1000.0)
    assert len(thickness) >= 100 and len(thickness) >= 0.75 * probes, (
        f"Only {len(thickness)} of {probes} inward rays crossed the sheet"
    )
    low, median, high = np.percentile(thickness, [10, 50, 90])
    assert 1.03 <= median <= 1.40 and 0.73 <= low <= high <= 1.75, (
        f"Expected about {REQUESTED_WALL} mm, measured p10/median/p90 {low:.2f}/{median:.2f}/{high:.2f} mm"
    )
    return low, median, high


def bake(context, source, fixture=False, measure_wall=False):
    started = perf_counter()
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    output = context.active_object
    assert output != source and output["lattice_cell"] == "GYROID"
    assert output["lattice_mesh_method"] == "IMPLICIT"
    assert output["lattice_source_object"] == source and source.hide_get()
    assert preview_state(context, source) == (None, False)
    if fixture:
        relative = source.matrix_world.inverted() @ output.matrix_world
        assert all(
            all(abs(value) <= bound + 0.00003 for value, bound in zip(relative @ vertex.co, HALF_SIZE))
            for vertex in output.data.vertices
        ), "Gyroid extended outside the rotated source solid"

    mesh = bmesh.new()
    try:
        mesh.from_mesh(output.data)
        assert len(mesh.faces) > 1000
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert all(vertex.is_manifold for vertex in mesh.verts)
        volume = mesh.calc_volume(signed=True)
        assert volume > 0.0
        wall = ray_thickness(mesh) if measure_wall else None
    finally:
        mesh.free()
    return output, volume, wall, perf_counter() - started


def first_hits(source, output, origins, direction):
    frame = output.matrix_world.inverted() @ source.matrix_world
    local_direction = frame.to_3x3() @ Vector(direction)
    return sum(
        output.ray_cast(frame @ Vector(origin), local_direction, distance=0.0022)[0]
        for origin in origins
    )


def check_budget_retry(context, source, settings):
    plan = engine.prepare_lattice(context, source, settings).gyroid
    attempts = []

    def reject_first(attempt):
        attempts.append(attempt)
        if len(attempts) == 1:
            raise VolumeBudgetError("Simulated intermediate triangle budget")
        return None, None

    mesh = engine.mesh_thin_gyroid
    engine.mesh_thin_gyroid = reject_first
    try:
        _, _, used = engine._gyroid_geometry(plan, ())
        assert used > plan.voxel
        first, retry = attempts
        assert retry.voxel == used and retry.wall == first.wall and retry.period == first.period

        attempts.clear()
        explicit = replace(plan, automatic_sampling=False)
        try:
            engine._gyroid_geometry(explicit, ())
        except VolumeBudgetError as error:
            assert "Sampling Step" in str(error)
        else:
            raise AssertionError("An explicitly requested step must stay fixed")
        assert attempts == [explicit]
    finally:
        engine.mesh_thin_gyroid = mesh
    print("PASS automatic sampling retries the budget without altering period or wall", flush=True)


def check_fixture(context, settings):
    source = create_stock(context)
    check_budget_retry(context, source, settings)
    settings.preserve_depth_mm = 0.0
    settings.use_edge_beams = False

    preview, elapsed = triangle_preview(context, source)
    normals = np.cross(preview[:, 1] - preview[:, 0], preview[:, 2] - preview[:, 0])
    assert np.count_nonzero(np.linalg.norm(normals, axis=1) > 1e-12) >= 0.98 * len(normals), (
        "The gyroid preview should contain actual nondegenerate triangles"
    )
    inverse = source.matrix_world.inverted()
    local = np.asarray([inverse @ Vector(vertex) for vertex in preview.reshape(-1, 3)[::13]])
    assert (np.abs(local) <= np.asarray(HALF_SIZE) + 0.002).all(), "Preview protrudes into empty space"
    print(f"PASS shaded gyroid preview {len(preview):,} triangles in {elapsed:.2f}s", flush=True)

    first, volume, thickness, elapsed = bake(context, source, fixture=True, measure_wall=True)
    fill = volume / (8.0 * np.prod(HALF_SIZE))
    assert 0.10 < fill < 0.38, f"Thin walls filled an unexpected {fill:.1%} of the fixture"
    low, median, high = thickness
    print(f"PASS thin gyroid bake, closed in {elapsed:.2f}s with {fill:.1%} fill and "
          f"{low:.2f}/{median:.2f}/{high:.2f} mm p10/median/p90 wall", flush=True)

    front_probes = [(x, -HALF_SIZE[1] - 0.002, z)
                    for x in np.linspace(-0.021, 0.021, 9)
                    for z in np.linspace(-0.013, 0.013, 7)]
    edge_probes = [(x, HALF_SIZE[1] + 0.002, HALF_SIZE[2] - 0.0004)
                   for x in np.linspace(-0.022, 0.022, 9)]
    open_front = first_hits(source, first, front_probes, (0, 1, 0))
    open_edge = first_hits(source, first, edge_probes, (0, -1, 0))
    assert open_front < len(front_probes) and open_edge < len(edge_probes)

    select_stock(context, source)
    marker = source.data.attributes.new(PRESERVE_ATTRIBUTE, "BOOLEAN", "FACE")
    face = min(source.data.polygons, key=lambda polygon: polygon.normal.y)
    marker.data[face.index].value = True
    edge = max(source.data.edges, key=lambda candidate: sum(
        source.data.vertices[i].co.y + source.data.vertices[i].co.z for i in candidate.vertices
    ))
    assert set_edge_marks(source.data, [edge.index])
    source.data.update()
    context.view_layer.update()
    settings.preserve_depth_mm = 2.0
    settings.use_edge_beams = True
    settings.edge_beam_diameter_mm = 3.0

    output, marked_volume, _, _ = bake(context, source, fixture=True)
    assert first_hits(source, output, front_probes, (0, 1, 0)) == len(front_probes)
    assert first_hits(source, output, edge_probes, (0, -1, 0)) == len(edge_probes)
    assert marked_volume > volume
    print("PASS kept-solid face and support edge cover all marked probes", flush=True)


def check_breastplate(context, settings, path):
    with bpy.data.libraries.load(str(path), link=False) as (source, loaded):
        loaded.objects = [name for name in source.objects if "Padding Blank" in name]
    source = next(obj for obj in loaded.objects if obj and obj.type == "MESH")
    context.collection.objects.link(source)
    select_stock(context, source)
    edge_marks = source.data.attributes[FEATURE_ATTRIBUTE]
    assert edge_marks and any(flag.value for flag in edge_marks.data)
    settings.preserve_depth_mm = 2.0
    settings.use_edge_beams = True
    settings.edge_beam_diameter_mm = 4.0

    preview, _ = triangle_preview(context, source)
    assert len(preview) > 10_000
    stock = Stock(context, source, settings)
    output, _, _, elapsed = bake(context, source)
    local_to_stock = stock.to_world.inverted() @ output.matrix_world
    samples = [local_to_stock @ output.data.vertices[i].co
               for i in range(0, len(output.data.vertices), max(1, len(output.data.vertices) // 1000))]
    for point in samples:
        surface, normal, _, _ = stock.tree.find_nearest(point)
        assert surface is not None and (point - surface).dot(normal) < 0.10, (
            f"Gyroid mesh protruded from the breastplate near {tuple(point)}"
        )
    used = output["lattice_voxel_mm"]
    assert settings.tpms_period_mm / 8 <= used <= settings.tpms_period_mm / 6
    print(f"PASS marked breastplate at {settings.tpms_period_mm:g} mm period and "
          f"{settings.tpms_wall_mm:.3g} mm wall, sampled at {used:.3g} mm with "
          f"{len(output.data.polygons):,} closed faces in {elapsed:.2f}s", flush=True)


def main():
    context = bpy.context
    context.scene.unit_settings.system = "METRIC"
    context.scene.unit_settings.scale_length = 1.0
    settings = context.scene.lattice_settings
    settings.cell = "GYROID"
    settings.tpms_period_mm = 20.0
    settings.tpms_wall_mm = REQUESTED_WALL
    settings.voxel_size_mm = 0.0
    settings.preview_mode = "GRID"
    check_fixture(context, settings)
    if len(args) > 1:
        settings.tpms_period_mm = 15.0
        check_breastplate(context, settings, Path(args[1]))


if __name__ == "__main__":
    blender_lattice.register()
    try:
        main()
    finally:
        blender_lattice.unregister()
