"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_solid_faces.py.

If running a staged helper outside the checkout, pass the repository path after --.
"""

from pathlib import Path
import sys

import bmesh
import bpy


script = Path(__file__).resolve()
repo = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else script.parents[1]
sys.path.insert(0, str(repo))
import blender_lattice
from blender_lattice.demo import create_breastplate


staged = script.with_name("solid_faces.py").is_file()
if staged:
    sys.path.insert(0, str(script.parent))
    import solid_faces
else:
    from blender_lattice import solid_faces


class TestSettings(bpy.types.PropertyGroup):
    solid_weight_group: bpy.props.StringProperty()


def check_preserve_masks():
    bpy.ops.mesh.primitive_cube_add(size=0.050)
    source = bpy.context.active_object
    mesh = source.data
    top = max(mesh.polygons, key=lambda face: face.normal.z).index
    bottom = min(mesh.polygons, key=lambda face: face.normal.z).index
    mask = mesh.attributes.new(solid_faces.PRESERVE_ATTRIBUTE, "BOOLEAN", "FACE")
    mask.data[bottom].value = True
    top_vertices = [vertex.index for vertex in mesh.vertices if vertex.co.z > 0]
    group = source.vertex_groups.new(name="Paint Top")
    group.add(top_vertices, 1.0, "REPLACE")
    zero = source.vertex_groups.new(name="Explicit zero")
    zero.add(top_vertices, 0.0, "REPLACE")
    masks = solid_faces.preserved_face_indices
    assert masks(mesh, source, group.name, 0.6) == {top, bottom}
    assert masks(mesh, source, group.name, 0.5) == set(range(6)), "Threshold must be inclusive"
    assert masks(mesh, source, zero.name, 0.0) == {bottom}, "Zero-weight faces must stay open"
    assert masks(mesh, source, "Missing", 0.6) == {bottom}

    modifier = source.modifiers.new(name="Topology changes in evaluation", type="TRIANGULATE")
    bpy.context.view_layer.update()
    evaluated_mesh = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    evaluated = masks(evaluated_mesh, source, group.name, 0.8)
    assert len(evaluated_mesh.polygons) == 12 and len(evaluated) == 4
    assert all(abs(evaluated_mesh.polygons[index].normal.z) > 0.99 for index in evaluated)
    source.modifiers.remove(modifier)

    settings = bpy.context.scene.lattice_settings
    settings.solid_weight_group = group.name
    if not staged:
        settings.solid_weight_threshold = 0.6
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode="EDIT")
    editable = bmesh.from_edit_mesh(mesh)
    side = max(editable.faces, key=lambda face: face.normal.x)
    layer = editable.faces.layers.bool.get(solid_faces.PRESERVE_ATTRIBUTE)
    side[layer] = True
    protected = solid_faces.preserved_edit_faces(editable, source, group.name, 0.6)
    assert len(protected) == 3 and side in protected
    assert sum(abs(face.normal.z) > 0.99 for face in protected) == 2
    if not staged:
        assert bpy.ops.lattice.select_marked() == {"FINISHED"}
        assert {face.index for face in editable.faces if face.select} == {face.index for face in protected}
    bpy.ops.object.mode_set(mode="OBJECT")
    print("PASS: explicit and painted masks, Edit Mode selection, and evaluated triangle propagation")
    return source


def check_paint_operator(source):
    settings = bpy.context.scene.lattice_settings
    settings.solid_weight_group = ""
    assert bpy.ops.lattice.paint_solid_faces() == {"FINISHED"}
    assert bpy.context.mode == "PAINT_WEIGHT"
    default = source.vertex_groups.get("Lattice Solid Faces")
    assert default and settings.solid_weight_group == default.name
    assert source.vertex_groups.active == default
    bpy.ops.object.mode_set(mode="OBJECT")
    settings.solid_weight_group = "Paint Top"
    group_count = len(source.vertex_groups)
    assert bpy.ops.lattice.paint_solid_faces() == {"FINISHED"}
    assert bpy.context.mode == "PAINT_WEIGHT"
    assert source.vertex_groups.active.name == "Paint Top"
    assert len(source.vertex_groups) == group_count
    bpy.ops.object.mode_set(mode="OBJECT")
    print("PASS: painting activates the configured group or creates the default group")


def check_demo_marks():
    source = create_breastplate(bpy.context.collection)
    mesh = source.data
    preserved = solid_faces.preserved_face_indices(mesh, source, "", 0.6)
    assert 0 < len(preserved) < len(mesh.polygons)
    uppermost = max(mesh.polygons[index].center.z * 1000.0 for index in preserved)
    assert -160.0 < uppermost < -100.0, f"Demo solid region reached z={uppermost:.1f} mm"
    print(f"PASS: demo has {len(preserved)} explicitly marked lower mounting-band faces")


def main():
    if staged:
        bpy.utils.register_class(TestSettings)
        bpy.types.Scene.lattice_settings = bpy.props.PointerProperty(type=TestSettings)
        bpy.utils.register_class(solid_faces.LATTICE_OT_paint_solid_faces)
    else:
        blender_lattice.register()
    try:
        source = check_preserve_masks()
        check_paint_operator(source)
        check_demo_marks()
    finally:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if staged:
            bpy.utils.unregister_class(solid_faces.LATTICE_OT_paint_solid_faces)
            del bpy.types.Scene.lattice_settings
            bpy.utils.unregister_class(TestSettings)
        else:
            blender_lattice.unregister()


if __name__ == "__main__":
    main()
