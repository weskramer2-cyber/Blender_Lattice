"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/smoke.py.

When this file is outside the checkout, pass the repository path after --.
"""

import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def repository_path():
    if "--" in sys.argv:
        return Path(sys.argv[sys.argv.index("--") + 1])
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(repository_path()))
import blender_lattice
from blender_lattice.graph import iter_lattice, iter_surface_net
from blender_lattice.preview import preview_state


def assert_closed(mesh, label):
    """Return volume and face count for a nonempty, closed and oriented mesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        assert bm.faces, f"{label} has no faces"
        invalid_edges = sum(not edge.is_manifold or not edge.is_contiguous for edge in bm.edges)
        assert not invalid_edges, f"{label} has {invalid_edges} open or inconsistently wound edges"
        assert all(vertex.link_edges for vertex in bm.verts), f"{label} has loose vertices"
        volume = bm.calc_volume(signed=True)
        assert volume > 0.0, f"{label} volume is {volume}"
        return volume, len(bm.faces)
    finally:
        bm.free()


def marked_faces(mesh):
    attribute = mesh.attributes.get("lattice_preserve")
    if attribute is None:
        return set()
    assert attribute.domain == "FACE"
    return {index for index, value in enumerate(attribute.data) if value.value}


def generate(source):
    before = set(bpy.context.scene.objects)
    assert bpy.context.view_layer.objects.active == source
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    created = {obj for obj in set(bpy.context.scene.objects) - before if obj.type == "MESH"}
    assert len(created) == 1, f"Expected one new mesh, got {[obj.name for obj in created]}"
    output = created.pop()
    assert output != source and output.data != source.data
    assert bpy.context.view_layer.objects.active == output
    return output


def assert_inside_rotated_box(output, box, half_size, tolerance=0.0004):
    relative = box.matrix_world.inverted() @ output.matrix_world
    local_tolerance = tolerance / min(abs(axis) for axis in box.scale)
    outside = 0
    for vertex in output.data.vertices:
        local = relative @ vertex.co
        outside += any(abs(value) > half_size + local_tolerance for value in local)
    assert not outside, f"{outside} lattice vertices escaped the rotated box"


def check_breastplate():
    assert bpy.ops.lattice.add_breastplate() == {"FINISHED"}
    bpy.context.view_layer.update()
    source = bpy.context.view_layer.objects.active
    source_data = source.data
    source_volume, source_faces = assert_closed(source_data, "Breastplate input")
    preserved = marked_faces(source_data)
    assert 0 < len(preserved) < source_faces, "Demo needs a partially marked preserve region"
    assert 0.25 < source.dimensions.x < 0.50, f"Unexpected breastplate width: {source.dimensions.x} m"
    assert 0.20 < source.dimensions.z < 0.45, f"Unexpected breastplate height: {source.dimensions.z} m"

    settings = bpy.context.scene.lattice_settings
    assert settings.mapping == "CONTOUR" and settings.depth_axis == "Y"
    assert settings.surface_net and settings.preserve_depth_mm > 0.0
    output = generate(source)
    output_volume, output_faces = assert_closed(output.data, "Breastplate lattice")
    physical_volume = output_volume * abs(output.matrix_world.to_3x3().determinant())
    physical_source_volume = source_volume * abs(source.matrix_world.to_3x3().determinant())
    material_fraction = physical_volume / physical_source_volume
    assert 0.10 < material_fraction < 0.65 and output_faces > 20_000, (
        f"Unexpected demo fill: {material_fraction:.1%} of stock across {output_faces} faces"
    )
    assert source.data == source_data and len(source_data.polygons) == source_faces
    assert marked_faces(source_data) == preserved

    source_points = [source.matrix_world @ Vector(point) for point in source.bound_box]
    source_min = tuple(min(point[axis] for point in source_points) for axis in range(3))
    source_max = tuple(max(point[axis] for point in source_points) for axis in range(3))
    for corner in output.bound_box:
        point = output.matrix_world @ Vector(corner)
        assert all(lo - 0.0004 <= value <= hi + 0.0004 for lo, value, hi in zip(source_min, point, source_max)), (
            f"Breastplate lattice extends beyond the stock bounding box at {tuple(point)}"
        )
    print(f"PASS: clipped contour lattice ({output_faces} faces, {material_fraction:.1%} of stock volume)")


def select_top_face(source):
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bm = bmesh.from_edit_mesh(source.data)
    face = max(bm.faces, key=lambda candidate: candidate.normal.z)
    face.select_set(True)
    bm.faces.active = face
    bmesh.update_edit_mesh(source.data)


def check_face_marking(source):
    select_top_face(source)
    assert bpy.ops.lattice.mark_faces() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    face_ids = marked_faces(source.data)
    assert len(face_ids) == 1, f"Expected one marked face, got {face_ids}"
    marked = source.data.polygons[next(iter(face_ids))]
    assert marked.normal.z > 0.99, "Selected top was not marked"

    select_top_face(source)
    assert bpy.ops.lattice.clear_faces() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    assert not marked_faces(source.data), "Selected mark was not cleared"
    select_top_face(source)
    assert bpy.ops.lattice.mark_faces() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    print("PASS: selected face marking and clearing")


def assert_preserved_top(output, source, half_size):
    bpy.context.view_layer.update()
    to_output = output.matrix_world.inverted() @ source.matrix_world
    ray_tree = BVHTree.FromObject(output, bpy.context.evaluated_depsgraph_get())
    direction = (to_output.to_3x3() @ Vector((0, 0, -1))).normalized()
    for x in (-0.013, 0.003, 0.015):
        for y in (-0.012, 0.006, 0.014):
            expected = to_output @ Vector((x, y, half_size))
            start = expected - 0.004 * direction
            location, _, _, _ = ray_tree.ray_cast(start, direction, 0.006)
            assert location is not None and (location - expected).length < 0.0004, (
                f"No flush solid face at stock-local ({x}, {y})"
            )


def check_transformed_box():
    half_size = 0.030
    bpy.ops.mesh.primitive_cube_add(size=2.0 * half_size, location=(0.24, -0.17, 0.14))
    source = bpy.context.view_layer.objects.active
    source.scale = (1.1, 0.9, 0.8)
    source.rotation_euler = (0.21, 0.40, -0.32)
    check_face_marking(source)
    bpy.context.view_layer.update()
    source_pose = source.matrix_world.copy()

    settings = bpy.context.scene.lattice_settings
    settings.mapping = "CARTESIAN"
    settings.cell = "CUBIC"
    settings.cell_size_mm = 15.0
    settings.diameter_mm = 3.0
    settings.thickness_mode = "GRADIENT"
    settings.gradient_axis = "Z"
    settings.end_diameter_mm = 4.5
    settings.voxel_size_mm = 0.75
    settings.surface_net = False
    settings.preserve_depth_mm = 3.0
    output = generate(source)
    output_volume, faces = assert_closed(output.data, "Transformed box lattice")
    assert output_volume * abs(output.matrix_world.to_3x3().determinant()) < (
        (2 * half_size) ** 3 * abs(source.matrix_world.to_3x3().determinant())
    ), "Transformed box lattice must leave open space"
    assert source.matrix_world == source_pose
    assert len(source.data.vertices) == 8 and len(source.data.polygons) == 6
    assert_inside_rotated_box(output, source, half_size)
    assert_preserved_top(output, source, half_size)
    print(f"PASS: gradient Cartesian lattice clipped to transformed stock with solid selected face ({faces} result faces)")


def check_weighted_octet():
    bpy.ops.mesh.primitive_cube_add(size=0.036, location=(-0.17, 0.09, 0.05))
    source = bpy.context.view_layer.objects.active
    group = source.vertex_groups.new(name="Firm upper padding")
    group.add([vertex.index for vertex in source.data.vertices if vertex.co.z > 0.0], 1.0, "REPLACE")

    settings = bpy.context.scene.lattice_settings
    settings.mapping = "CARTESIAN"
    settings.cell = "OCTET"
    settings.cell_size_mm = 18.1  # 2 cells along each axis
    settings.diameter_mm = 2.0
    settings.thickness_mode = "WEIGHT"
    settings.end_diameter_mm = 7.0
    settings.weight_group = group.name
    settings.voxel_size_mm = 0.65
    settings.surface_net = False
    settings.preserve_depth_mm = 0.0
    output = generate(source)
    assert_closed(output.data, "Weighted octet lattice")
    assert_inside_rotated_box(output, source, 0.018)

    # Measure across mirrored interior diagonals, away from their junctions.
    bpy.context.view_layer.update()
    to_output = output.matrix_world.inverted() @ source.matrix_world
    tree = BVHTree.FromObject(output, bpy.context.evaluated_depsgraph_get())
    direction = (to_output.to_3x3() @ Vector((1, 0, 0))).normalized()
    widths = []
    for z in (-0.0135, 0.0135):
        center = to_output @ Vector((-0.009, -0.0045, z))
        left, *_ = tree.ray_cast(center, -direction, 0.005)
        right, *_ = tree.ray_cast(center, direction, 0.005)
        assert left is not None and right is not None, f"Missing octet diagonal at z={z}"
        widths.append((right - left).length * 1000.0)
    thin, thick = widths
    assert abs(thin - 2.0) < 0.85 and abs(thick - 7.0) < 0.85, (
        f"Expected weight-controlled 2 and 7 mm beams, measured {thin:.2f} and {thick:.2f} mm"
    )
    print(f"PASS: weighted octet diagonals measured {thin:.2f} and {thick:.2f} mm")


def check_kelvin():
    points, edges = iter_lattice("KELVIN", (1, 1, 1))
    assert (len(points), len(edges)) == (24, 36)
    assert all(sum((a - b) ** 2 for a, b in zip(points[i], points[j])) == 0.125 for i, j in edges)

    counts = (3, 2, 2)
    points, edges = iter_lattice("KELVIN", counts)
    degrees = [0] * len(points)
    chords = set()
    for i, j in edges:
        degrees[i] += 1
        degrees[j] += 1
        chords.add(frozenset((points[i], points[j])))
    assert len(chords) == len(edges)
    interior = [degree for point, degree in zip(points, degrees)
                if all(0 < coordinate < count for coordinate, count in zip(point, counts))]
    assert interior and set(interior) == {4}
    for axis, count in enumerate(counts):
        net_points, net_edges = iter_surface_net("KELVIN", counts, axis)
        assert set(net_points) == {point for point in points if point[axis] in (0, count)}
        paths = {frozenset((net_points[i], net_points[j])) for i, j in net_edges}
        bridges = paths - chords
        u, v = (n for i, n in enumerate(counts) if i != axis)
        assert len(paths & chords) == 2 * 4 * u * v
        assert len(bridges) == 2 * ((u - 1) * v + u * (v - 1))
        assert all(sorted(abs(a - b) for a, b in zip(*bridge)) == [0.0, 0.0, 0.5] for bridge in bridges)

    open_points, open_edges = iter_surface_net("KELVIN", counts, 0)
    wrap_points, wrap_edges = iter_surface_net("KELVIN", counts, 0, wrap_axis=1)
    across_seam = {frozenset((wrap_points[i], wrap_points[j])) for i, j in wrap_edges}
    across_seam -= {frozenset((open_points[i], open_points[j])) for i, j in open_edges}
    assert across_seam == {
        frozenset(((depth, counts[1] - 0.25, j + 0.5), (depth, counts[1] + 0.25, j + 0.5)))
        for depth in (0, counts[0]) for j in range(counts[2])
    }

    bpy.ops.mesh.primitive_cube_add(size=0.036, location=(0.09, 0.08, 0.04))
    context = bpy.context
    source = context.active_object
    settings = context.scene.lattice_settings
    settings.workflow_step = "LATTICE"
    settings.cell = "KELVIN"
    settings.mapping = "CARTESIAN"
    settings.cell_size_mm = 18.1
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 2.5
    settings.preserve_depth_mm = 0.0
    settings.cartesian_surface_net = True
    settings.net_diameter_mm = 2.5
    settings.preview_mode = "BEAMS"
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert not stale and state.geometries["beams"].size and state.geometries["net"].size

    output = generate(source)
    assert output["lattice_cell"] == "KELVIN"
    _, faces = assert_closed(output.data, "Kelvin lattice")
    assert_inside_rotated_box(output, source, 0.018)
    print(f"PASS: Kelvin tiling, matching surface nodes, and closed Cartesian bake ({faces:,} faces)")


def check_open_stock():
    bpy.ops.mesh.primitive_cube_add(size=0.036)
    source = bpy.context.view_layer.objects.active
    bm = bmesh.new()
    try:
        bm.from_mesh(source.data)
        top = max(bm.faces, key=lambda face: face.normal.z)
        bmesh.ops.delete(bm, geom=[top], context="FACES_ONLY")
        bm.to_mesh(source.data)
    finally:
        bm.free()
    source.data.update()
    bpy.context.view_layer.update()
    objects_before = set(bpy.data.objects)
    meshes_before = set(bpy.data.meshes)
    try:
        status = bpy.ops.lattice.generate()
    except RuntimeError as error:
        assert "watertight" in str(error), f"Unexpected open-stock error: {error}"
    else:
        assert status == {"CANCELLED"}, f"Open stock returned {status}"
    assert set(bpy.data.objects) == objects_before and set(bpy.data.meshes) == meshes_before
    assert bpy.context.view_layer.objects.active == source and not source.hide_get()
    assert len(source.data.polygons) == 5, "The rejected source mesh was modified"
    print("PASS: open stock rejected without creating geometry or changing the source")


def main():
    blender_lattice.register()
    try:
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 1.0
        check_breastplate()
        check_transformed_box()
        check_weighted_octet()
        check_kelvin()
        check_open_stock()
    finally:
        blender_lattice.unregister()
    assert not hasattr(bpy.types.Scene, "lattice_settings")
    print(f"Lattice smoke checks passed in Blender {bpy.app.version_string}")


if __name__ == "__main__":
    main()
