"""Headless regression cases for topology-aware edge mark repair."""

from math import cos, pi, sin
from pathlib import Path
import sys

import bmesh
import bpy

sys.dont_write_bytecode = True
root = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
if (root / "blender_lattice" / "edge_cleanup.py").is_file():
    from blender_lattice.edge_cleanup import plan_edge_cleanup
else:
    from edge_cleanup import plan_edge_cleanup


def bmesh_with_edges(vertices, faces):
    mesh = bpy.data.meshes.new("Edge cleanup test surface")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    edit = bmesh.new()
    edit.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    edit.normal_update()
    for sequence in (edit.verts, edit.edges, edit.faces):
        sequence.index_update()
        sequence.ensure_lookup_table()
    by_pair = {tuple(sorted(v.index for v in edge.verts)): edge.index for edge in edit.edges}
    return edit, by_pair


def test_planar_chain():
    width, height = 14, 12

    def vertex(x, y):
        return y * (width + 1) + x

    edit, by_pair = bmesh_with_edges(
        [(x, y, 0) for y in range(height + 1) for x in range(width + 1)],
        [[vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1), vertex(x, y + 1)]
         for y in range(height) for x in range(width)],
    )

    def edge(x, y, dx=1, dy=0):
        return by_pair[tuple(sorted((vertex(x, y), vertex(x + dx, y + dy))))]

    try:
        marks = {edge(x, 3) for x in (1, 2, 3, 6, 7, 8, 9)}
        repaired = {edge(x, 3) for x in range(1, 10)}
        spur, speck = edge(3, 3, 0, 1), edge(1, 7)
        dirty = marks | {spur, speck}
        assert plan_edge_cleanup(edit, dirty, 2.1) == repaired
        assert plan_edge_cleanup(edit, dirty, 2.1, protected_edge_ids={spur}) == repaired | {spur}
        assert plan_edge_cleanup(edit, dirty, 2.1, excluded_edge_ids={edge(4, 3)}) == marks
        assert plan_edge_cleanup(edit, dirty, 1.5) == marks
        assert plan_edge_cleanup(edit, {speck}, 2.1) == {speck}
        corner = {edge(11, 8), edge(12, 8, 0, 1)}
        loop = {edge(1, 8), edge(1, 9), edge(1, 8, 0, 1), edge(2, 8, 0, 1)}
        assert plan_edge_cleanup(edit, repaired | corner | loop, 4.2) == repaired | corner | loop
    finally:
        edit.free()


def test_rounded_contours():
    samples = 32
    profile = ((-5, 8), (-3, 12), (0, 15), (2, 15), (5, 12), (7, 8))

    def index(row, sample):
        return samples * row + sample % samples

    def point(z, radius, sample):
        angle = 2 * pi * sample / samples
        return radius * cos(angle), radius * sin(angle), z

    def quad(row, s):
        return index(row, s), index(row, s + 1), index(row + 1, s + 1), index(row + 1, s)

    vertices = [point(z, radius, sample) for z, radius in profile for sample in range(samples)]
    panels = [quad(row, sample) for row in range(len(profile) - 1) for sample in range(samples)]
    panels += [tuple(index(0, s) for s in reversed(range(samples))),
               tuple(index(len(profile) - 1, s) for s in range(samples))]
    edit, by_pair = bmesh_with_edges(vertices, panels)

    def along(row, sample):
        return by_pair[tuple(sorted((index(row, sample), index(row, sample + 1))))]

    try:
        lower = {along(2, sample) for sample in range(samples)}
        upper = {along(3, sample) for sample in range(samples)}
        assert plan_edge_cleanup(edit, lower | upper, 4.5) == lower | upper

        removed = {along(2, sample) for sample in range(6, 11)}
        alternate = {along(3, sample) for sample in range(6, 11)}
        mixed = (lower - removed) | alternate
        assert plan_edge_cleanup(edit, mixed, 4.5) == lower
        assert plan_edge_cleanup(edit, lower, 4.5) == lower
        protected = along(3, 8)
        excluded = along(2, 8)
        safe = plan_edge_cleanup(edit, mixed, 4.5, protected_edge_ids={protected}, excluded_edge_ids={excluded})
        assert protected in safe and excluded not in safe

        incoming = {along(2, sample) for sample in range(3, 6)}
        outgoing = {along(3, sample) for sample in range(6, 9)}
        connector = by_pair[(index(2, 6), index(3, 6))]
        assert plan_edge_cleanup(edit, incoming | outgoing, 4.5) == incoming | outgoing | {connector}
    finally:
        edit.free()


test_planar_chain()
test_rounded_contours()
print("PASS: gap, spur, protected marks, row shifts, duplicate rounded strips, separate closed ridges")
