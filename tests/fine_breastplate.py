"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/fine_breastplate.py.

When this script is outside the checkout, pass the repository path after --.
"""

import sys
from math import ceil
from pathlib import Path
from time import perf_counter

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


if "--" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blender_lattice


def mesh_geometry(mesh):
    """Verify surface integrity and return volume, face count and component sizes."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        assert bm.faces, "Generated breastplate is empty"
        bad_edges = sum(not edge.is_manifold or not edge.is_contiguous for edge in bm.edges)
        assert not bad_edges, f"Generated breastplate has {bad_edges:,} open or misoriented edges"
        bad_vertices = sum(not vertex.is_manifold for vertex in bm.verts)
        assert not bad_vertices, f"Generated breastplate has {bad_vertices:,} non-manifold vertices"
        sizes = []
        for vertex in bm.verts:
            if vertex.tag:
                continue
            vertex.tag = True
            stack = [vertex]
            count = 0
            while stack:
                member = stack.pop()
                count += 1
                for edge in member.link_edges:
                    neighbor = edge.other_vert(member)
                    if not neighbor.tag:
                        neighbor.tag = True
                        stack.append(neighbor)
            sizes.append(count)
        return bm.calc_volume(signed=True), len(bm.faces), sorted(sizes, reverse=True)
    finally:
        bm.free()


def clipped_to_stock(output, source, source_surface):
    to_source = source.matrix_world.inverted() @ output.matrix_world
    low = [min(corner[axis] for corner in source.bound_box) for axis in range(3)]
    high = [max(corner[axis] for corner in source.bound_box) for axis in range(3)]
    for corner in output.bound_box:
        point = to_source @ Vector(corner)
        assert all(lo - 0.0001 <= value <= hi + 0.0001 for lo, value, hi in zip(low, point, high)), (
            f"Generated breastplate escaped stock bounds at {tuple(point)}"
        )

    vertices = output.data.vertices
    stride = max(1, ceil(len(vertices) / 4_000))
    max_outside = 0.0
    for index in range(0, len(vertices), stride):
        point = to_source @ vertices[index].co
        location, normal, _, _ = source_surface.find_nearest(point)
        assert location is not None, "No nearest point on breastplate input"
        max_outside = max(max_outside, (point - location).dot(normal))
    assert max_outside < 0.0001, f"Sampled lattice protrusion was {max_outside * 1000:.3f} mm"
    return max_outside


def main():
    blender_lattice.register()
    try:
        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.scale_length = 1.0
        assert bpy.ops.lattice.add_breastplate() == {"FINISHED"}
        bpy.context.view_layer.update()
        source = bpy.context.view_layer.objects.active
        source_faces = len(source.data.polygons)
        source_surface = BVHTree.FromObject(source, bpy.context.evaluated_depsgraph_get())
        bm = bmesh.new()
        try:
            bm.from_mesh(source.data)
            stock_volume = bm.calc_volume(signed=True)
        finally:
            bm.free()

        settings = scene.lattice_settings
        settings.cell = "BCC"
        settings.cell_size_mm = 15.0
        settings.mapping = "CONTOUR"
        settings.depth_axis = "Y"
        settings.thickness_mode = "UNIFORM"
        settings.diameter_mm = 2.0
        settings.surface_net = True
        settings.net_diameter_mm = 2.0
        settings.preserve_depth_mm = 2.0
        settings.voxel_size_mm = 1.2

        print("Generating BCC breastplate: 15 mm cells, 2 mm beams, 2 mm net, 1.2 mm requested voxel", flush=True)
        started = perf_counter()
        objects_before = set(bpy.data.objects)
        meshes_before = set(bpy.data.meshes)
        node_groups_before = set(bpy.data.node_groups)
        assert bpy.ops.lattice.generate() == {"FINISHED"}
        duration = perf_counter() - started
        output = bpy.context.view_layer.objects.active
        assert output != source and output.data != source.data
        assert set(bpy.data.objects) - objects_before == {output}
        assert set(bpy.data.meshes) - meshes_before == {output.data}
        assert set(bpy.data.node_groups) == node_groups_before
        assert abs(settings.voxel_size_mm - 1.2) < 1e-6
        voxel = output["lattice_voxel_mm"]
        print(f"Generated in {duration:.1f} s, effective voxel {voxel:.3f} mm", flush=True)
        assert 0.0 < voxel <= 1.0, f"Two-millimeter beams were meshed at {voxel:.3f} mm voxels"
        assert len(source.data.polygons) == source_faces, "Generation changed the stock mesh"

        volume, faces, components = mesh_geometry(output.data)
        material_fraction = volume / stock_volume
        largest_fraction = components[0] / sum(components)
        print(
            f"{faces:,} faces, {material_fraction:.1%} material, "
            f"{len(components)} components (largest {components[:5]} vertices)",
            flush=True,
        )
        assert faces >= 100_000 and 0.04 < material_fraction < 0.30, "Unexpected fill for the fine settings"
        assert largest_fraction >= 0.999, f"Detached geometry accounts for {1 - largest_fraction:.2%} of vertices"
        protrusion = clipped_to_stock(output, source, source_surface)
        print(f"PASS: fine breastplate, sampled protrusion {protrusion * 1000:.4f} mm")
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
