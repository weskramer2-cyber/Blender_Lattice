"""Verify import preparation and cleanup through their registered Blender operators."""

import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blender_lattice
from blender_lattice.solid_picker import set_face_marks
from blender_lattice.solid_faces import PRESERVE_ATTRIBUTE


def marked_faces(mesh):
    return {i for i, flag in enumerate(mesh.attributes[PRESERVE_ATTRIBUTE].data) if flag.value}


def imported_box(context):
    bpy.ops.mesh.primitive_cube_add(size=0.05)
    cube = context.active_object
    points = []
    triangles = []
    top = []
    for face in cube.data.polygons:
        ring = [cube.data.vertices[i].co.copy() for i in face.vertices]
        center = sum(ring, Vector()) / len(ring)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            offset = len(points)
            points.extend((a, b, center))
            triangles.append((offset, offset + 1, offset + 2))
            if face.normal.z > 0.99:
                top.append(len(triangles) - 1)
    bpy.data.objects.remove(cube, do_unlink=True)
    mesh = bpy.data.meshes.new("Unwelded STL triangles")
    mesh.from_pydata(points, [], triangles)
    mesh.update()
    source = bpy.data.objects.new("Imported stock", mesh)
    context.collection.objects.link(source)
    context.view_layer.objects.active = source
    source.select_set(True)
    source.location = (0.10, -0.03, 0.07)
    source.rotation_euler = (0.15, -0.19, 0.22)
    source.scale = (1.2, 0.85, 0.9)
    set_face_marks(mesh, top)
    context.view_layer.update()
    return source


def bounds(obj):
    points = [obj.matrix_world @ v.co for v in obj.data.vertices]
    return [
        (min(v[axis] for v in points), max(v[axis] for v in points))
        for axis in range(3)
    ]


def verify_prepared_copy(context):
    source = imported_box(context)
    mesh = source.data
    vertices_before = [tuple(v.co) for v in mesh.vertices]
    faces_before = [tuple(f.vertices) for f in mesh.polygons]
    marks_before = marked_faces(mesh)
    original_pose = source.matrix_world.copy()
    assert bpy.ops.lattice.prepare_mesh_copy() == {"FINISHED"}
    prepared = context.active_object
    assert prepared != source and prepared.data != mesh
    assert prepared["lattice_prepared_from"] == source
    assert source.hide_get() and not prepared.hide_get()
    assert source.matrix_world == original_pose
    assert vertices_before == [tuple(v.co) for v in mesh.vertices]
    assert faces_before == [tuple(f.vertices) for f in mesh.polygons]
    assert marks_before == marked_faces(mesh)
    assert len(prepared.data.polygons) == 6 and len(marked_faces(prepared.data)) == 1
    for a, b in zip(bounds(source), bounds(prepared)):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6
    check = bmesh.new()
    try:
        check.from_mesh(prepared.data)
        assert all(edge.is_manifold and edge.is_contiguous for edge in check.edges)
        assert check.calc_volume(signed=True) > 0
    finally:
        check.free()
    settings = context.scene.lattice_settings
    settings.mapping = "CARTESIAN"
    settings.cell = "CUBIC"
    settings.cell_size_mm = 28.0
    settings.thickness_mode = "UNIFORM"
    settings.diameter_mm = 4.0
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    assert context.active_object["lattice_source_object"] == prepared
    assert bpy.ops.lattice.show_source() == {"FINISHED"}
    assert bpy.ops.lattice.show_original() == {"FINISHED"}
    assert context.active_object == source and not source.hide_get() and prepared.hide_get()
    print("PASS: unwelded imported stock prepared as a watertight six-face copy with the top mask preserved")


def verify_clean_marks(context):
    size = 7
    points = [(x * 0.001, y * 0.001, 0.0) for y in range(size + 1) for x in range(size + 1)]
    faces = []
    for y in range(size):
        for x in range(size):
            i = y * (size + 1) + x
            faces.append((i, i + 1, i + size + 2, i + size + 1))
    mesh = bpy.data.meshes.new("Grid patch cleanup")
    mesh.from_pydata(points, [], faces)
    mesh.update()
    source = bpy.data.objects.new("Grid patch cleanup", mesh)
    context.collection.objects.link(source)
    context.view_layer.objects.active = source
    source.select_set(True)
    hole = 3 * size + 3
    region = {y * size + x for y in range(2, 5) for x in range(2, 5)} - {hole}
    set_face_marks(mesh, region)
    settings = context.scene.lattice_settings
    settings.cleanup_size_mm = 2.0
    settings.cleanup_target = "EDGE"
    assert bpy.ops.lattice.clean_selections() == {"CANCELLED"}
    assert marked_faces(mesh) == region
    settings.cleanup_target = "FACE"
    assert bpy.ops.lattice.clean_selections() == {"FINISHED"}
    assert marked_faces(mesh) == region | {hole}
    assert points == [tuple(round(v, 6) for v in point.co) for point in mesh.vertices]
    assert faces == [tuple(face.vertices) for face in mesh.polygons]
    print("PASS: Clean Selections filled a marked patch hole without editing faces or coordinates")


if __name__ == "__main__":
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        verify_prepared_copy(context)
        verify_clean_marks(context)
    finally:
        blender_lattice.unregister()
