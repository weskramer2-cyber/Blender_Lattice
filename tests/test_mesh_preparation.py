"""Verify working-mesh seam repair, consolidation and refinement in Blender."""

from math import cos, sin, tau
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blender_lattice.mesh_preparation import prepare_mesh


def verify_closed(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
        assert all(v.is_manifold for v in bm.verts)
        return bm.calc_volume(signed=True)
    finally:
        bm.free()


def facet_block():
    bpy.ops.mesh.primitive_cube_add(size=2)
    cube = bpy.context.object.data
    coords, faces = [], []
    for face in cube.polygons:
        points = [cube.vertices[i].co.copy() for i in face.vertices]
        middle = sum(points, points[0] * 0) / len(points)
        for i, point in enumerate(points):
            start = len(coords)
            coords.extend((point, points[(i + 1) % len(points)], middle))
            faces.append((start, start+1, start+2))
    mesh = bpy.data.meshes.new("STL facet soup")
    mesh.from_pydata(coords, [], faces)
    fmark = mesh.attributes.new("lattice_preserve", "BOOLEAN", "FACE")
    for polygon in mesh.polygons:
        fmark.data[polygon.index].value = all(mesh.vertices[i].co.z > .9 for i in polygon.vertices)
    emark = mesh.attributes.new("lattice_beam_edge", "BOOLEAN", "EDGE")
    for edge in mesh.edges:
        a, b = (mesh.vertices[i].co for i in edge.vertices)
        if a.z > .9 and b.z > .9 and a.x > .9 and b.x > .9:
            emark.data[edge.index].value = True
            break
    return mesh


def verify_marked_geometry(mesh):
    face_attribute = mesh.attributes["lattice_preserve"]
    edge_attribute = mesh.attributes["lattice_beam_edge"]
    area = 0.0
    length = 0.0
    for face in mesh.polygons:
        top = all(mesh.vertices[i].co.z > .99999 for i in face.vertices)
        assert face_attribute.data[face.index].value == top
        if top:
            area += face.area
    for edge in mesh.edges:
        a, b = (mesh.vertices[i].co for i in edge.vertices)
        ridge = a.z > .99999 and b.z > .99999 and a.x > .99999 and b.x > .99999
        assert edge_attribute.data[edge.index].value == ridge
        if ridge:
            length += (a-b).length
    assert abs(area - 4) < 1e-5
    assert abs(length - 2) < 1e-5


def block_control():
    mesh = facet_block()
    source = tuple(tuple(v.co) for v in mesh.vertices)
    matrix = Matrix.Diagonal((75.0, 40.0, 32.0, 1.0))
    union, report = prepare_mesh(mesh, matrix)
    assert report.input_faces == 24 and report.output_faces == 6, report
    assert report.planar_patches == 6 and report.planar_merged == 18
    assert report.welded_vertices == 58 and report.refined_edges == 0
    assert len(union.vertices) == 8
    assert abs(verify_closed(union) - 8) < 1e-6
    verify_marked_geometry(union)
    print("STL cap seams and patch marks consolidated", report, flush=True)

    refined, report = prepare_mesh(mesh, matrix, max_edge_mm=29.0)
    transform = matrix.to_3x3()
    longest = max((transform @ (refined.vertices[a].co-refined.vertices[b].co)).length
                  for a, b in (e.vertices for e in refined.edges))
    assert longest <= 29.0001 and report.refined_edges > 0
    assert all(len(p.vertices) == 3 for p in refined.polygons)
    assert abs(verify_closed(refined) - 8) < 1e-5
    verify_marked_geometry(refined)
    assert tuple(tuple(v.co) for v in mesh.vertices) == source and len(mesh.polygons) == 24
    print("Physical edge lengths and subdivided marks", longest, report, flush=True)

    group_mesh = union.copy()
    obj = bpy.data.objects.new("Weighted control", group_mesh)
    bpy.context.collection.objects.link(obj)
    group = obj.vertex_groups.new(name="Solid overlay")
    group.add([0, 2], 0.5, "REPLACE")
    result, note = prepare_mesh(group_mesh, matrix, max_edge_mm=12.0)
    assert note.refined_edges == 0 and "Vertex group weights" in note.attribute_note
    assert len(result.polygons) == len(group_mesh.polygons)


def annulus_control():
    n = 24
    positions = [(r*cos(tau*i/n),r*sin(tau*i/n),z)
                 for r,z in ((45,10),(20,10),(45,-10),(20,-10)) for i in range(n)]
    faces = []
    for i in range(n):
        j = (i+1)%n
        for a,b,c,d in ((i,j,j+n,i+n), (j+2*n,i+2*n,i+3*n,j+3*n),
                        (j,i,i+2*n,j+2*n), (i+n,j+n,j+3*n,i+3*n)):
            faces.extend(((a,b,c),(a,c,d)))
    mesh = bpy.data.meshes.new("Annular surface")
    mesh.from_pydata(positions, [], faces)
    final, report = prepare_mesh(mesh, Matrix.Identity(4))
    assert report.planar_patches == 2*n, report
    assert len(final.polygons) == 6*n
    assert abs(verify_closed(final)-verify_closed(mesh)) <= 0.05
    top_faces = [p for p in final.polygons if all(final.vertices[i].co.z > 9 for i in p.vertices)]
    assert len(top_faces) == 2*n, "Prep consolidated across an annular hole"
    print("Annular caps remained open through the central bore", report, flush=True)


def constrained_patch_control():
    source = facet_block()
    mask = source.attributes["lattice_preserve"]
    keep = [p.index for p in source.polygons
            if all(source.vertices[i].co.z > .9 for i in p.vertices)]
    for index in keep[2:]:
        mask.data[index].value = False

    bridge = source.attributes["lattice_beam_edge"]
    for edge in source.edges:
        a, b = (source.vertices[i].co for i in edge.vertices)
        if a.z > .9 and b.z > .9 and min(a.xy.length, b.xy.length) < .01:
            bridge.data[edge.index].value = True
            break
    # Add a 0.0003 mm mismatch at one original imported facet corner.
    source.vertices[0].co.x += 0.000004
    matrix = Matrix.Diagonal((75.0, 40.0, 32.0, 1.0))
    matrix.translation = (20, -10, 100)
    result, report = prepare_mesh(source, matrix, max_edge_mm=21)
    assert report.welded_vertices == 58 and report.refined_edges > 0, report
    assert abs(verify_closed(result) - 8) < 1e-5
    marked = result.attributes["lattice_preserve"]
    assert abs(sum(p.area for p in result.polygons if marked.data[p.index].value) - 2) < 1e-5
    markers = result.attributes["lattice_beam_edge"]
    edges = [edge for edge in result.edges if markers.data[edge.index].value]
    marked_length = sum((result.vertices[a].co-result.vertices[b].co).length
                        for a,b in (edge.vertices for edge in edges))
    assert abs(marked_length - (2+2**0.5)) < 1e-5, marked_length
    print("Mixed solid markings and an internal marked edge survived a near-coincident seam", flush=True)

    opened = bpy.data.meshes.new("One missing facet")
    opened.from_pydata([v.co for v in source.vertices], [], [tuple(p.vertices) for p in source.polygons][:-1])
    try:
        prepare_mesh(opened, matrix)
    except ValueError as exc:
        assert "open or non-manifold" in str(exc)
    else:
        raise AssertionError("Preparation accepted an open shell")
    print("A missing facet was rejected", flush=True)


if __name__ == "__main__":
    block_control()
    annulus_control()
    constrained_patch_control()
