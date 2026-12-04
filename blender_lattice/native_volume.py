"""Bake a sparse Blender OpenVDB surface from tapered beam paths."""

from math import isfinite

import bpy
import numpy as np


_RADIUS_ATTRIBUTE = "lattice_radius"
_MAX_RADIUS_SAMPLES = 2_000_000
_ADAPTIVITY = 0.15


def supports_sparse_volume():
    return hasattr(bpy.types, "GeometryNodePointsToSDFGrid") and hasattr(bpy.types, "GeometryNodeGridToMesh")


def _sample_beams(beams, voxel):
    starts, ends, start_radii, end_radii = zip(*beams)
    starts = np.asarray(starts, dtype=np.float32)
    offsets = np.asarray(ends, dtype=np.float32) - starts
    start_radii = np.asarray(start_radii, dtype=np.float32)
    radius_changes = np.asarray(end_radii, dtype=np.float32) - start_radii
    # Half-voxel spacing keeps the scallop from adjacent spheres below voxel error.
    intervals = np.maximum(1, np.ceil(np.linalg.norm(offsets, axis=1) / (0.5 * voxel)))
    counts = intervals + 1
    if not np.isfinite(counts).all() or counts.sum(dtype=np.float64) > _MAX_RADIUS_SAMPLES:
        raise ValueError("This lattice needs more than 2,000,000 beam samples. Increase Cell Size or use a coarser voxel.")
    counts = counts.astype(np.intp)
    endpoint = np.repeat(np.arange(len(counts)), counts)
    block_start = np.cumsum(counts) - counts
    fraction = (np.arange(len(endpoint)) - block_start[endpoint]).astype(np.float32)
    fraction /= intervals[endpoint]
    positions = starts[endpoint] + offsets[endpoint] * fraction[:, None]
    radii = start_radii[endpoint] + radius_changes[endpoint] * fraction
    return positions, radii


def _configure_surface_nodes(tree, voxel, adaptivity):
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source = tree.nodes.new("NodeGroupInput")
    result = tree.nodes.new("NodeGroupOutput")
    points = tree.nodes.new("GeometryNodeMeshToPoints")
    points.mode = "VERTICES"
    radii = tree.nodes.new("GeometryNodeInputNamedAttribute")
    radii.data_type = "FLOAT"
    radii.inputs["Name"].default_value = _RADIUS_ATTRIBUTE
    sdf = tree.nodes.new("GeometryNodePointsToSDFGrid")
    sdf.inputs["Voxel Size"].default_value = voxel
    surface = tree.nodes.new("GeometryNodeGridToMesh")
    surface.inputs["Threshold"].default_value = 0.0
    surface.inputs["Adaptivity"].default_value = adaptivity
    tree.links.new(source.outputs["Geometry"], points.inputs["Mesh"])
    tree.links.new(points.outputs["Points"], sdf.inputs["Points"])
    tree.links.new(radii.outputs["Attribute"], sdf.inputs["Radius"])
    tree.links.new(sdf.outputs["SDF Grid"], surface.inputs["Grid"])
    tree.links.new(surface.outputs["Mesh"], result.inputs["Geometry"])


def beam_volume(context, beams, voxel, adaptivity=_ADAPTIVITY):
    """Return a baked, unlinked mesh in the same units as the beam coordinates."""
    if not beams or not isfinite(voxel) or voxel <= 0:
        raise ValueError("Nonempty beams and a positive voxel size are required.")
    positions, radii = _sample_beams(beams, voxel)
    point_mesh = bpy.data.meshes.new("Lattice beam samples")
    obj = None
    tree = None
    try:
        point_mesh.vertices.add(len(radii))
        point_mesh.vertices.foreach_set("co", positions.ravel())
        radius_attribute = point_mesh.attributes.new(_RADIUS_ATTRIBUTE, "FLOAT", "POINT")
        radius_attribute.data.foreach_set("value", radii)
        point_mesh.update()
        obj = bpy.data.objects.new("Lattice beam volume", point_mesh)
        context.collection.objects.link(obj)
        tree = bpy.data.node_groups.new("Lattice volume surface", "GeometryNodeTree")
        _configure_surface_nodes(tree, voxel, adaptivity)
        obj.modifiers.new("Extract beam surface", "NODES").node_group = tree
        depsgraph = context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
        if not mesh.polygons:
            bpy.data.meshes.remove(mesh)
            raise ValueError("Voxelization found no beam surface. Try a finer voxel size.")
        return mesh
    finally:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if tree is not None:
            bpy.data.node_groups.remove(tree)
        bpy.data.meshes.remove(point_mesh)
