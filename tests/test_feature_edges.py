"""Headless filtered edge detection checks."""

import sys
from collections import Counter
from math import radians
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

root = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from blender_lattice.feature_edges import (
    clear_edge_marks, detect_feature_edges, excluded_edge_indices, manual_edge_indices,
    marked_edge_indices, marked_edge_vertices, set_edge_marks, set_manual_edge_marks,
)
from blender_lattice.demo import _outline_points, create_breastplate


def check_cube():
    bpy.ops.mesh.primitive_cube_add(size=0.08)
    obj = bpy.context.active_object
    mesh = obj.data
    sharp = detect_feature_edges(mesh, radians(60), 0.0)
    assert len(sharp) == 12, sharp
    assert set_edge_marks(mesh, sharp) == 12
    edge_pairs = {tuple(sorted(mesh.edges[index].vertices)) for index in sharp}
    assert {tuple(sorted(edge)) for edge in marked_edge_vertices(mesh)} == edge_pairs
    assert set_edge_marks(mesh, sharp) == 0 and marked_edge_indices(mesh) == sharp
    assert set_edge_marks(mesh, [min(sharp)], marked=False) == 1
    assert len(marked_edge_indices(mesh)) == 11
    assert set_edge_marks(mesh, [min(sharp)]) == 1
    assert marked_edge_indices(mesh) == sharp
    assert set_edge_marks(mesh, sharp, marked=False) == 12
    first = min(sharp)
    assert set_manual_edge_marks(mesh, {first}) == 1
    assert marked_edge_indices(mesh) == manual_edge_indices(mesh) == {first}
    assert set_manual_edge_marks(mesh, {first}, marked=False) == 1
    assert not marked_edge_indices(mesh) and not manual_edge_indices(mesh)
    assert excluded_edge_indices(mesh) == {first}
    clear_edge_marks(mesh)
    assert not excluded_edge_indices(mesh)

    edit = bmesh.new()
    edit.from_mesh(mesh)
    bmesh.ops.triangulate(edit, faces=list(edit.faces))
    edit.to_mesh(mesh)
    edit.free()
    assert len(detect_feature_edges(mesh, radians(60), 0.012)) == 12
    print("PASS: twelve sharp cube edges, editable marks, coplanar mesh diagonals excluded", flush=True)


def check_bevel():
    bpy.ops.mesh.primitive_cube_add(size=0.08)
    obj = bpy.context.active_object
    bevel = obj.modifiers.new("Rounded 4 mm corners", "BEVEL")
    bevel.width = 0.004
    bevel.segments = 6
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), depsgraph=depsgraph)
    angle = radians(55)
    assert not detect_feature_edges(mesh, angle, 0.0)
    for span in (0.007, 0.010, 0.013, 0.018):
        rounded = detect_feature_edges(mesh, angle, span)
        long = sum((mesh.vertices[mesh.edges[i].vertices[0]].co
                    - mesh.vertices[mesh.edges[i].vertices[1]].co).length > 0.05 for i in rounded)
        print(f"rounded cube span {span * 1000:.0f} mm: {len(rounded)} picked edges, {long} longitudinal", flush=True)
        assert long == 12


def check_sphere():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=24, radius=0.04)
    mesh = bpy.context.active_object.data
    assert not detect_feature_edges(mesh, radians(55), 0.014)
    print("PASS: broad smooth sphere rejected at the selected angle and width", flush=True)


def check_demo():
    obj = create_breastplate(bpy.context.collection)
    mesh = obj.data
    ring_size = len(_outline_points())
    for angle, span in ((55, 0), (55, 6), (55, 10), (55, 16), (40, 10), (45, 8)):
        selected = detect_feature_edges(mesh, radians(angle), span, transform=Matrix.Scale(1000, 4))
        rings = Counter()
        ruled = 0
        for i in selected:
            a, b = mesh.edges[i].vertices
            ra, rb = (a - 1) // ring_size, (b - 1) // ring_size
            if ra == rb:
                rings[ra] += 1
            else:
                ruled += 1
        print(f"breastplate {angle} degrees span {span} mm: {len(selected)} total; rings {rings}, off-ring {ruled}; ring size {ring_size}", flush=True)


check_cube()
check_bevel()
check_sphere()
check_demo()
