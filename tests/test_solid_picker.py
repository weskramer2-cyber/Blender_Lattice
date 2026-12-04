"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_solid_picker.py.

When testing staged helpers, pass the package's parent directory after --.
"""

from math import cos, radians, sin
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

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


def check_modal_screen_membership():
    context = bpy.context
    screen = context.window.screen
    area = next(candidate for candidate in screen.areas if candidate.type == "VIEW_3D")
    restored = []
    op = picker.LATTICE_OT_pick_solid_region
    session = SimpleNamespace(
        _source=context.active_object,
        _area=area,
        _window=SimpleNamespace(screen=screen, cursor_modal_restore=lambda: restored.append("cursor")),
        _workspace=SimpleNamespace(status_text_set=restored.append),
        _changed=False,
    )
    session.cancel = lambda ctx: op.cancel(session, ctx)
    session._finish = lambda: op._finish(session)
    session._handle_event = lambda ctx, event: op._handle_event(session, ctx, event)
    assert op.modal(session, context, SimpleNamespace(type="MOUSEMOVE", value="NOTHING")) == {"PASS_THROUGH"}
    assert op.modal(session, context, SimpleNamespace(type="ESC", value="PRESS")) == {"CANCELLED"}
    assert restored == ["cursor", None] and session._window is None
    # An error in a subsequent pick must restore the cursor and allow another session.
    session._window = SimpleNamespace(screen=screen, cursor_modal_restore=lambda: restored.append("cursor"))
    session.report = lambda levels, message: restored.append((levels, message))

    def fail(*args):
        raise TypeError("simulated viewport error")

    session._handle_event = fail
    assert op.modal(session, context, SimpleNamespace(type="LEFTMOUSE", value="PRESS")) == {"CANCELLED"}
    assert restored[-3:-1] == ["cursor", None] and session._window is None
    assert "simulated viewport error" in restored[-1][1]
    with context.temp_override(area=area):
        assert bpy.ops.lattice.pick_solid_region.poll()
    print("PASS: modal navigation, Escape, and error recovery use real Blender area RNA")


def check_single_facet_pick():
    context = bpy.context
    window = context.window
    area = next(candidate for candidate in window.screen.areas if candidate.type == "VIEW_3D")
    source = context.active_object
    operator = picker.LATTICE_OT_pick_solid_region
    session = SimpleNamespace(
        _source=source, _area=area, _window=window, _changed=False,
        target="FACE", action="ADD", report=lambda *_: None,
    )
    event = SimpleNamespace(type="LEFTMOUSE", value="PRESS", ctrl=True, shift=False)
    region = next(r for r in area.regions if r.type == "WINDOW")
    with patch.object(picker, "_view_at", return_value=(region, None, None)), (
        patch.object(picker, "_pick", return_value=0)
    ):
        assert operator._handle_event(session, context, event) == {"RUNNING_MODAL"}
        marks = source.data.attributes[picker.PRESERVE_ATTRIBUTE]
        assert {index for index, flag in enumerate(marks.data) if flag.value} == {0}
        event.shift = True
        assert operator._handle_event(session, context, event) == {"RUNNING_MODAL"}
        assert not any(flag.value for flag in marks.data)
    print("PASS: Ctrl-click and Ctrl-Shift-click mark and erase a single facet")


def main():
    bpy.utils.register_class(picker.LATTICE_OT_pick_solid_region)
    try:
        check_linked_region()
        check_viewport_rays()
        check_modal_screen_membership()
        check_single_facet_pick()
    finally:
        bpy.utils.unregister_class(picker.LATTICE_OT_pick_solid_region)


if __name__ == "__main__":
    main()
