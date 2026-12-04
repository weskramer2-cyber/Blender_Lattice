"""Smoke-test marked stock edges through preparation, preview, and baking."""

from math import radians
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
root = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import blender_lattice
from blender_lattice import preview
from blender_lattice.engine import prepare_lattice
from blender_lattice.feature_edges import (
    FEATURE_ATTRIBUTE, marked_edge_indices, marked_edge_vertices,
)


def create_beveled_box():
    bpy.ops.mesh.primitive_cube_add(size=0.052, location=(0.1, -0.04, 0.06))
    stock = bpy.context.active_object
    stock.rotation_euler = (0.2, -0.3, 0.5)
    bevel = stock.modifiers.new("Rounded 3 mm corners", "BEVEL")
    bevel.width = 0.003
    bevel.segments = 6
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    bpy.context.view_layer.update()
    return stock


def length(mesh, pair):
    a, b = (mesh.vertices[index].co for index in pair)
    return (a - b).length


def check_preparation(context, source, settings):
    scene_objects = set(context.scene.objects)
    original_mesh = source.data
    settings.feature_angle = radians(55)
    settings.feature_reach_mm = 0.0
    assert bpy.ops.lattice.find_feature_edges() == {"FINISHED"}
    assert not marked_edge_indices(source.data)

    settings.feature_reach_mm = 8.0
    assert bpy.ops.lattice.find_feature_edges() == {"FINISHED"}
    marks = marked_edge_indices(source.data)
    pairs = marked_edge_vertices(source.data)
    long_edges = [pair for pair in pairs if length(source.data, pair) > 0.035]
    assert len(long_edges) == 12
    assert bpy.ops.lattice.find_feature_edges() == {"FINISHED"}
    assert marked_edge_indices(source.data) == marks

    preparation = preview.preparation_state(context, source)
    assert preparation.edge_count == len(pairs)
    expected_edges = np.asarray([
        source.matrix_world @ source.data.vertices[i].co for pair in pairs for i in pair
    ], dtype=np.float32)
    lifts = np.linalg.norm(preparation.geometries["edges"] - expected_edges, axis=1)
    assert np.allclose(lifts, 0.0001, atol=2e-7)
    assert set(context.scene.objects) == scene_objects
    assert source.data == original_mesh and context.active_object == source
    attribute = source.data.attributes[FEATURE_ATTRIBUTE]
    assert attribute.domain == "EDGE" and attribute.data_type == "BOOLEAN"
    return long_edges[0]


def check_plan(context, source, settings):
    settings.use_edge_beams = False
    base = prepare_lattice(context, source, settings)
    assert abs(base.voxel - 1.6) < 1e-7 and base.feature_start == len(base.beams)
    settings.use_edge_beams = True
    with_edges = prepare_lattice(context, source, settings)
    assert with_edges.net_segments == base.net_segments
    assert with_edges.feature_start == len(base.beams)
    assert with_edges.beams[:with_edges.feature_start] == base.beams
    assert abs(with_edges.voxel - 0.8) < 1e-7
    stock = with_edges.stock
    assert stock.feature_edges == marked_edge_vertices(source.data)
    feature_beams = with_edges.beams[with_edges.feature_start:]
    assert feature_beams == [
        (stock.vertices[i], stock.vertices[j], settings.edge_beam_diameter_mm / 2,
         settings.edge_beam_diameter_mm / 2)
        for i, j in stock.feature_edges
    ]

    settings.preview_mode = "BEAMS"
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    displayed, stale = preview.preview_state(context, source)
    assert displayed is not None and not stale
    assert displayed.edge_count == len(feature_beams)
    assert np.allclose(
        displayed.geometries["edges"],
        [stock.to_world @ stock.vertices[i] for pair in stock.feature_edges for i in pair],
        atol=1e-6,
    )
    return len(feature_beams)


def bake(context, settings, with_edges):
    settings.use_edge_beams = with_edges
    assert bpy.ops.lattice.generate() == {"FINISHED"}
    output = context.active_object
    context.view_layer.update()
    assert abs(output["lattice_voxel_mm"] - 0.8) < 1e-7
    return output


def ray_at_edge(context, source, output, edge):
    a, b = (source.data.vertices[index].co for index in edge)
    relative = output.matrix_world.inverted() @ source.matrix_world
    point = relative @ ((a + b) * 0.5)
    outward = (relative.to_3x3() @ ((a + b) * 0.5).normalized()).normalized()
    tree = BVHTree.FromObject(output, context.evaluated_depsgraph_get())
    location, _, _, _ = tree.ray_cast(point + outward * 0.002, -outward, 0.004)
    return tree, point, outward, location


def check_bake(context, source, settings, probe):
    # Hold the volume spacing fixed when comparing with and without an edge beam.
    settings.voxel_size_mm = 0.8
    settings.mesh_method = "DENSE"
    base = bake(context, settings, False)
    _, _, _, absent = ray_at_edge(context, source, base, probe)
    assert absent is None, absent
    assert bpy.ops.lattice.show_source() == {"FINISHED"}
    reinforced = bake(context, settings, True)
    tree, point, outward, present = ray_at_edge(context, source, reinforced, probe)
    assert present is not None, "The marked edge is missing from the clipped bake."
    assert (point - present).length < 0.000075, (point, present)
    inner, _, _, _ = tree.ray_cast(present - outward * 0.0002, -outward, 0.0025)
    assert inner is not None and 0.0006 < (present - inner).length < 0.0016
    return (present - inner).length * 1000


def main():
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        source = create_beveled_box()
        settings = context.scene.lattice_settings
        settings.cell = "BCC"
        settings.mapping = "CARTESIAN"
        settings.cell_size_mm = 70.0
        settings.thickness_mode = "UNIFORM"
        settings.diameter_mm = 4.8
        settings.edge_beam_diameter_mm = 2.4
        settings.use_edge_beams = False
        settings.surface_net = False
        settings.preserve_depth_mm = 0.0
        settings.voxel_size_mm = 0.0
        probe = check_preparation(context, source, settings)
        count = check_plan(context, source, settings)
        wall_mm = check_bake(context, source, settings, probe)
        assert bpy.ops.lattice.show_source() == {"FINISHED"}
        assert bpy.ops.lattice.clear_preparation(target="EDGE") == {"FINISHED"}
        assert not marked_edge_indices(source.data)
        assert preview.preparation_state(context, source).edge_count == 0
        print(f"PASS: {count} feature beams tied to source edges, and measured clipped beam depth {wall_mm:.3f} mm",
              flush=True)
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
