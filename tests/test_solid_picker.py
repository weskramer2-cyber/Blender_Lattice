"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_solid_picker.py.

When testing staged helpers, pass the package's parent directory after --.
"""

from math import cos, radians, sin
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
from mathutils import Matrix, Vector


script = Path(__file__).resolve()
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else script.parents[1]
sys.path.insert(0, str(repo))
import blender_lattice


from blender_lattice import feature_edges
from blender_lattice import solid_picker as picker


def check_linked_region():
    # Angles of consecutive facets differ by 20 degrees. Each facet is triangulated.
    vertices = [
        (cos(radians(angle)), y, sin(radians(angle)))
        for angle in (0, 20, 40, 60, 80)
        for y in (0.0, 1.0)
    ]
    triangles = []
    for a in range(0, 8, 2):
        triangles.extend(((a, a + 2, a + 3), (a, a + 3, a + 1)))
    vertices.extend((u + 3.0, v, w) for u, v, w in vertices[:4])
    triangles.extend(((10, 12, 13), (10, 13, 11)))
    mesh = bpy.data.meshes.new("Angled triangulated strip")
    mesh.from_pydata(vertices, [], triangles)
    mesh.update()
    assert picker.linked_face_indices(mesh, 0, radians(0.0)) == {0, 1}
    linked = picker.linked_face_indices(mesh, 0, radians(25.0))
    assert linked == {0, 1, 2, 3}, f"Patch walked past the seed angle: {linked}"
    assert picker.linked_face_indices(mesh, 0, radians(70.0)) == set(range(8))
    assert picker.set_face_marks(mesh, linked, True) == 4
    assert picker.set_face_marks(mesh, linked, True) == 0
    assert picker.set_face_marks(mesh, {1, 3}, False) == 2
    flags = mesh.attributes[picker.PRESERVE_ATTRIBUTE].data
    assert {index for index, flag in enumerate(flags) if flag.value} == {0, 2}
    print("PASS: connected coplanar triangles, seed angle cap, disconnected island, mark and erase")


def check_viewport_rays():
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    source = bpy.context.active_object
    region = SimpleNamespace(width=400, height=400)
    view_matrix = Matrix.Translation((0.0, 0.0, -5.0))
    projection = Matrix.Diagonal((1.0, 1.0, -0.1, 1.0))
    view = SimpleNamespace(
        view_matrix=view_matrix,
        perspective_matrix=projection @ view_matrix,
        is_perspective=False,
        view_perspective="ORTHO",
        view_location=Vector((0.0, 0.0, 0.0)),
        view_distance=5.0,
    )
    face = picker._pick(source, "FACE", region, view, Vector((200.0, 200.0)), 12.0)
    assert face is not None and source.data.polygons[face].normal.z > 0.99
    assert picker._pick(source, "EDGE", region, view, Vector((200.0, 200.0)), 12.0) is None
    # Four pixels outside the visible silhouette still resolves to its front mesh edge.
    edge = picker._pick(source, "EDGE", region, view, Vector((304.0, 200.0)), 12.0)
    assert edge is not None
    coords = [source.data.vertices[index].co for index in source.data.edges[edge].vertices]
    assert all(co.x == 0.5 and co.z == 0.5 for co in coords)
    assert {co.y for co in coords} == {-0.5, 0.5}
    assert feature_edges.set_edge_marks(source.data, {edge}) == 1
    assert feature_edges.marked_edge_indices(source.data) == {edge}
    assert feature_edges.set_edge_marks(source.data, {edge}, False) == 1
    assert not feature_edges.marked_edge_indices(source.data)
    assert bpy.context.mode == "OBJECT"
    print("PASS: orthographic face ray and silhouette edge mark/erase in Object Mode")


def main():
    bpy.utils.register_class(picker.LATTICE_OT_pick_solid_region)
    try:
        check_linked_region()
        check_viewport_rays()
    finally:
        bpy.utils.unregister_class(picker.LATTICE_OT_pick_solid_region)


if __name__ == "__main__":
    main()
