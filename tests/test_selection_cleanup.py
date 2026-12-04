"""Headless regression checks for cleanup distance and protected mark topology."""

from pathlib import Path
import sys

import bpy
from mathutils import Matrix

root = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(root))
if (root / "blender_lattice").is_dir():
    from blender_lattice.selection_cleanup import plan_cleanup
else:
    from blender_lattice.selection_cleanup import plan_cleanup


def grid(width, height, fold=False):
    def vertex(x, y):
        return y * (width + 1) + x

    def position(x, y):
        return x, y, 2 * max(0, y - 4) if fold else 0.0

    mesh = bpy.data.meshes.new("Cleanup test grid")
    mesh.from_pydata(
        [position(x, y) for y in range(height + 1) for x in range(width + 1)],
        [],
        [[vertex(x, y), vertex(x+1, y), vertex(x+1, y+1), vertex(x, y+1)]
         for y in range(height) for x in range(width)],
    )
    mesh.update()
    edges = {tuple(sorted(edge.vertices)): edge.index for edge in mesh.edges}

    def edge(x, y, dx=1, dy=0):
        return edges[tuple(sorted((vertex(x, y), vertex(x + dx, y + dy))))]

    def face(x, y):
        return y * width + x

    return mesh, face, edge


def check_faces():
    mesh, face, _ = grid(12, 9)
    clean = {face(x, y) for x in range(3, 8) for y in range(2, 6)}
    hole = face(5, 3)
    speck = face(1, 6)
    spike = face(8, 3)
    dirty = (clean - {hole}) | {speck, spike}
    planned, nothing = plan_cleanup(mesh, dirty, [], 1.5)
    assert planned == clean and not nothing, (planned ^ clean)
    assert plan_cleanup(mesh, planned, [], 1.5)[0] == planned
    assert plan_cleanup(mesh, dirty, [], 3.0, Matrix.Scale(2, 4))[0] == planned
    assert plan_cleanup(mesh, dirty, [], 0)[0] == dirty
    assert plan_cleanup(mesh, dirty, [], 0.5)[0] == dirty
    assert plan_cleanup(mesh, {speck}, [], 1.5)[0] == {speck}
    print("PASS: small hole, detached face, and one-face spike; physical tolerance honored", flush=True)


def check_fold():
    mesh, face, _ = grid(12, 9, fold=True)
    patch = {face(x, y) for x in range(3, 8) for y in range(1, 4)}
    boundary_gap = face(5, 3)
    independent_other_side = face(4, 5)
    marked = (patch - {boundary_gap}) | {independent_other_side}
    planned, _ = plan_cleanup(mesh, marked, [], 2.0)
    assert planned == marked, planned ^ marked
    print("PASS: boundary gap and independently marked other side preserved at a 63-degree crease", flush=True)


def chain(edge, x0, x1, y):
    return {edge(x, y) for x in range(x0, x1)}


def check_edges():
    mesh, _, edge = grid(14, 12)
    first = chain(edge, 1, 4, 2)
    second = chain(edge, 6, 10, 2)
    speck = {edge(1, 8)}
    marked = first | second | speck
    bridged = chain(edge, 1, 10, 2)
    _, planned = plan_cleanup(mesh, [], marked, 2.1)
    assert planned == bridged, planned ^ bridged
    assert plan_cleanup(mesh, [], planned, 2.1)[1] == planned
    assert plan_cleanup(mesh, [], marked, 1.5)[1] == first | second
    assert plan_cleanup(mesh, [], speck, 2.1)[1] == speck

    tiny_square = {edge(1, 8), edge(1, 9), edge(1, 8, 0, 1), edge(2, 8, 0, 1)}
    tiny_corner = {edge(11, 8), edge(12, 8, 0, 1)}
    reinforced = bridged | tiny_square | tiny_corner
    assert plan_cleanup(mesh, [], reinforced, 4.1)[1] == reinforced
    print("PASS: two-edge aligned gap repaired; long gap, loop, corner, and lone mark preserved", flush=True)


def check_thin_face_cleanup():
    mesh, face, _ = grid(20, 16)
    rectangle = {face(x, y) for x in range(3, 17) for y in range(3, 13)}
    notch = {face(8, y) for y in range(7, 13)}
    dirty = rectangle - notch
    planned, _ = plan_cleanup(mesh, dirty, [], 1.5)
    assert planned == rectangle, planned ^ rectangle
    assert plan_cleanup(mesh, planned, [], 1.5)[0] == planned
    wide = {face(x, y) for x in (8, 9) for y in range(7, 13)}
    wide_result = plan_cleanup(mesh, rectangle - wide, [], 1.5)[0]
    assert wide_result == rectangle - wide
    print("PASS: narrow notch restored through its open mouth, wider notch retained", flush=True)

    mesh, face, edge = grid(16, 14)
    rectangle = {face(x, y) for x in range(3, 12) for y in range(3, 8)}
    strip = {face(x, 8) for x in range(3, 12)}
    rails = {edge(x, 9) for x in range(3, 12)}
    stretch = Matrix.Diagonal((10.0, 1.0, 1.0, 1.0))
    assert plan_cleanup(mesh, rectangle, [], 1.5, stretch)[0] == rectangle
    planned, edges = plan_cleanup(mesh, rectangle, [], 1.5, stretch, support_edge_ids=rails)
    assert planned == rectangle | strip and not edges
    assert plan_cleanup(mesh, planned, [], 1.5, stretch, support_edge_ids=rails)[0] == planned
    assert plan_cleanup(mesh, rectangle, [], 0.9, stretch, support_edge_ids=rails)[0] == rectangle
    print("PASS: rail-supported strip respects transverse physical width on stretched faces", flush=True)


if __name__ == "__main__":
    check_faces()
    check_fold()
    check_edges()
    check_thin_face_cleanup()
