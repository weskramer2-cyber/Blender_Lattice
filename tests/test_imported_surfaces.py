"""Check separate surface geometry and imported material or color marking.

Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_imported_surfaces.py.
Pass -- <repo> when running from staging.
"""

from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
repo = Path(args[0]) if args else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
sys.dont_write_bytecode = True

import blender_lattice
from blender_lattice.engine import Stock
from blender_lattice.preview import preview_state
from blender_lattice.solid_faces import PRESERVE_ATTRIBUTE
from blender_lattice.solid_picker import set_face_marks
from blender_lattice.surface_inputs import read_surface_patch


HALF_SIZE = (0.030, 0.024, 0.021)
PAINT = (0.25, 0.50, 0.75)
BACKGROUND = (0.72, 0.36, 0.15)


def select_stock(context, source):
    for obj in context.selected_objects:
        obj.select_set(False)
    source.hide_set(False)
    source.select_set(True)
    context.view_layer.objects.active = source
    context.view_layer.update()


def create_stock(context):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.091, -0.061, 0.043))
    source = context.active_object
    source.name = "Imported solid"
    source.rotation_euler = (0.17, -0.22, 0.39)
    for vertex in source.data.vertices:
        for axis, span in enumerate(HALF_SIZE):
            vertex.co[axis] *= span
    source.data.update()
    context.view_layer.update()
    return source


def create_patch(context, source):
    coordinates, faces = [], []
    for y, low, high in ((-HALF_SIZE[1], -0.023, -0.005), (HALF_SIZE[1], 0.002, 0.023)):
        start = len(coordinates)
        coordinates.extend([
            (low, y, -0.015), (high, y, -0.015),
            (high, y, 0.013), (low, y, 0.013),
            (low + 0.61 * (high - low), y, -0.002),
        ])
        # Both components point toward +Y. One must be flipped relative to the solid.
        faces.extend((start + (corner + 1) % 4, start + corner, start + 4)
                     for corner in range(4))

    offset = Vector((0.007, 0.002, -0.005))
    mesh = bpy.data.meshes.new("Independent imported patch tessellation")
    mesh.from_pydata([Vector(point) - offset for point in coordinates], [], faces)
    mesh.update()
    patch = bpy.data.objects.new("Imported isolated surfaces", mesh)
    context.collection.objects.link(patch)
    patch.matrix_world = source.matrix_world @ Matrix.Translation(offset)
    context.view_layer.update()
    return patch


def check_patch_validation(context, source, patch, settings):
    stock = Stock(context, source, settings)
    aligned = read_surface_patch(context, stock, patch)
    assert len(aligned.faces) == 8
    for face in aligned.faces:
        a, b, c = (Vector(aligned.vertices[index]) for index in face[:3])
        assert (b - a).cross(c - a).y * (a.y + b.y + c.y) > 0.0

    matrix = patch.matrix_world.copy()
    into_solid = source.matrix_world.to_3x3() @ Vector((0.0, 0.005, 0.0))
    offset_matrix = matrix.copy()
    offset_matrix.translation += into_solid
    patch.matrix_world = offset_matrix
    context.view_layer.update()
    try:
        try:
            read_surface_patch(context, stock, patch)
        except ValueError:
            pass
        else:
            raise AssertionError("A misaligned imported patch was accepted")
    finally:
        patch.matrix_world = matrix
        context.view_layer.update()

    print("PASS independent disconnected patches align and orient, offset patch is rejected")


def check_millimeter_import(context, settings):
    source = create_stock(context)
    patch = create_patch(context, source)
    settings.workflow_step = "LATTICE"
    offset = source.matrix_world.to_3x3() @ Vector((0, 0.00005, 0))
    import_scale = Matrix.Scale(1000.0, 4)
    source.matrix_world = import_scale @ source.matrix_world
    patch.matrix_world = import_scale @ Matrix.Translation(offset) @ patch.matrix_world
    source.lattice_surface_patch = patch
    context.view_layer.update()
    source_matrix, patch_matrix = source.matrix_world.copy(), patch.matrix_world.copy()
    units = context.scene.unit_settings
    assert units.scale_length == 1.0

    try:
        Stock(context, source, settings)
    except ValueError as exc:
        assert "Use Millimeter Coordinates" in str(exc), str(exc)
    else:
        raise AssertionError("An incorrectly scaled import was accepted")
    assert units.scale_length == 1.0

    patch.location += source_matrix.to_3x3() @ Vector((0, 0.005, 0))
    context.view_layer.update()
    try:
        Stock(context, source, settings)
    except ValueError as exc:
        assert "Check their placement, orientation, and scale" in str(exc), str(exc)
    else:
        raise AssertionError("A patch that does not fit at either scale was accepted")

    patch.matrix_world = patch_matrix
    context.view_layer.update()
    patch_matrix = patch.matrix_world.copy()
    assert bpy.ops.lattice.use_millimeter_coordinates() == {"FINISHED"}
    assert abs(units.scale_length - 0.001) < 1e-9 and units.length_unit == "MILLIMETERS"
    assert source.matrix_world == source_matrix and patch.matrix_world == patch_matrix
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert state.patch_faces == 8 and not stale
    units.scale_length = 1.0
    assert preview_state(context, source) == (state, True)
    print("PASS millimeter imports get a unit correction, shifted imports are rejected, and a scale change invalidates preview")


def marked_faces(mesh):
    return {index for index, flag in enumerate(mesh.attributes[PRESERVE_ATTRIBUTE].data) if flag.value}


def face_index(mesh, axis, sign):
    return max(mesh.polygons, key=lambda face: sign * face.normal[axis]).index


def check_imported_marks(context, source, settings):
    mesh = source.data
    top = face_index(mesh, 2, 1)
    bottom = face_index(mesh, 2, -1)
    left = face_index(mesh, 0, -1)
    right = face_index(mesh, 0, 1)
    back = face_index(mesh, 1, 1)

    regular = bpy.data.materials.new("Standard imported material")
    protection = bpy.data.materials.new("Keep-solid imported material")
    mesh.materials.append(regular)
    mesh.materials.append(protection)
    mesh.polygons[top].material_index = 1
    set_face_marks(mesh, [bottom])

    settings.workflow_step = "PREPARE"
    settings.imported_surface_mode = "MATERIAL"
    settings.imported_material_name = protection.name
    assert bpy.ops.lattice.mark_imported_surfaces() == {"FINISHED"}
    assert marked_faces(mesh) == {bottom, top}

    corners = mesh.color_attributes.new(name="Imported corner paint", type="BYTE_COLOR", domain="CORNER")
    for entry in corners.data:
        entry.color_srgb = (*BACKGROUND, 1.0)
    for index in mesh.polygons[left].loop_indices:
        corners.data[index].color_srgb = (*PAINT, 0.6)
    corners.data[mesh.polygons[back].loop_start].color_srgb = (*PAINT, 1.0)

    settings.imported_surface_mode = "COLOR"
    settings.imported_color_attribute = corners.name
    settings.imported_surface_color = PAINT
    settings.imported_color_tolerance = 0.02
    assert bpy.ops.lattice.mark_imported_surfaces() == {"FINISHED"}
    assert marked_faces(mesh) == {bottom, top, left}

    points = mesh.color_attributes.new(name="Imported vertex paint", type="FLOAT_COLOR", domain="POINT")
    for entry in points.data:
        entry.color_srgb = (*BACKGROUND, 1.0)
    for index in mesh.polygons[right].vertices:
        points.data[index].color_srgb = (*PAINT, 1.0)
    settings.imported_color_attribute = points.name
    assert bpy.ops.lattice.mark_imported_surfaces() == {"FINISHED"}
    assert marked_faces(mesh) == {bottom, top, left, right}

    context.view_layer.update()
    print("PASS imported material, corner paint, and point paint add only their matched faces")
    return {bottom, top, left, right}


def bake(context, source):
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = context.active_object
    assert result != source and result["lattice_source_object"] == source
    mesh = bmesh.new()
    try:
        mesh.from_mesh(result.data)
        assert mesh.faces
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert all(vertex.is_manifold for vertex in mesh.verts)
        assert mesh.calc_volume(signed=True) > 0
    finally:
        mesh.free()
    frame = source.matrix_world.inverted() @ result.matrix_world
    for vertex in result.data.vertices:
        assert all(abs(a) <= b + 0.00004 for a, b in zip(frame @ vertex.co, HALF_SIZE))
    return result


def surface_hits(source, result, axis, sign, probe_coordinates):
    frame = result.matrix_world.inverted() @ source.matrix_world
    other = [index for index in range(3) if index != axis]
    ray = Vector((0.0, 0.0, 0.0))
    ray[axis] = -sign
    direction = frame.to_3x3() @ ray
    hits = 0
    for u, v in probe_coordinates:
        origin = Vector((0.0, 0.0, 0.0))
        origin[axis] = sign * (HALF_SIZE[axis] + 0.002)
        origin[other[0]], origin[other[1]] = u, v
        hits += result.ray_cast(frame @ origin, direction, distance=0.0023)[0]
    return hits


def grid(xs, zs):
    return [(x, z) for x in xs for z in zs]


def snapshot_geometry(mesh):
    return (tuple(tuple(v.co) for v in mesh.vertices),
            tuple(tuple(face.vertices) for face in mesh.polygons))


def checks(context, settings):
    settings.workflow_step = "LATTICE"
    settings.cell = "CUBIC"
    settings.cell_size_mm = 14.0
    settings.mapping = "CARTESIAN"
    settings.preview_mode = "BEAMS"
    settings.diameter_mm = 2.4
    settings.cartesian_surface_net = False
    settings.use_edge_beams = False
    settings.preserve_depth_mm = 2.0
    source = create_stock(context)
    source_geometry = snapshot_geometry(source.data)

    baseline = bake(context, source)
    baseline.hide_set(True)
    select_stock(context, source)

    patch = create_patch(context, source)
    patch_geometry = snapshot_geometry(patch.data)
    patch_matrix = patch.matrix_world.copy()
    check_patch_validation(context, source, patch, settings)
    marks = check_imported_marks(context, source, settings)

    settings.workflow_step = "LATTICE"
    source.lattice_surface_patch = patch
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview_state(context, source)
    assert state is not None and not stale and state.patch_faces == 8
    assert len(state.geometries["patch"]) > 0 and len(state.geometries["solid"]) > 0

    updated = bake(context, source)
    front = grid((-0.020, -0.016, -0.011, -0.008), (-0.011, -0.005, 0.002, 0.008))
    rear = grid((0.006, 0.010, 0.015, 0.020), (-0.011, -0.005, 0.002, 0.008))
    for sign, covered, open_region in ((-1, front, rear), (1, rear, front)):
        assert surface_hits(source, baseline, 1, sign, covered) < len(covered)
        assert surface_hits(source, updated, 1, sign, covered) == len(covered)
        assert surface_hits(source, updated, 1, sign, open_region) < len(open_region)
    top = grid((-0.017, -0.009, -0.001, 0.006, 0.014), (-0.013, -0.005, 0.004, 0.012))
    left = grid((-0.013, -0.005, 0.004, 0.012), (-0.012, -0.004, 0.003, 0.011))
    for axis, sign, region in ((2, 1, top), (0, -1, left), (0, 1, left)):
        assert surface_hits(source, baseline, axis, sign, region) < len(region)
        assert surface_hits(source, updated, axis, sign, region) == len(region)

    assert snapshot_geometry(source.data) == source_geometry
    assert marked_faces(source.data) == marks and source.lattice_surface_patch == patch
    assert all((a - b).length < 1e-6 for a, b in zip(patch.matrix_world, patch_matrix))
    assert snapshot_geometry(patch.data) == patch_geometry
    print(f"PASS closed bake with {len(updated.data.polygons):,} faces and coverage at all protected probes")


if __name__ == "__main__":
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        checks(context, context.scene.lattice_settings)
        check_millimeter_import(context, context.scene.lattice_settings)
    finally:
        blender_lattice.unregister()
