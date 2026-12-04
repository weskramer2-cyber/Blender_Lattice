"""Map unit cells, build the beam volume, and trim it to the source stock."""

from itertools import product
from math import ceil, prod
from statistics import median

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .graph import iter_lattice, iter_surface_net
from .native_volume import beam_volume, supports_sparse_volume
from .volume import VolumeBudgetError, mesh_from_beams


PRESERVE_ATTRIBUTE = "lattice_preserve"
_AXIS = {"X": 0, "Y": 1, "Z": 2}
_MAX_CELLS = 12_000
_RAY_EPSILON_MM = 0.0001


class Stock:
    """Evaluated source geometry in an orthogonal, object-aligned millimeter frame."""

    def __init__(self, context, source, settings):
        mm_per_unit = 1000.0 * context.scene.unit_settings.scale_length
        world = source.matrix_world
        rotation = world.to_quaternion().to_matrix()
        local_to_mm = (rotation.transposed() @ world.to_3x3()) * mm_per_unit
        self.to_world = (rotation * (1.0 / mm_per_unit)).to_4x4()
        self.to_world.translation = world.translation
        evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.data
        self.vertices = [local_to_mm @ vertex.co for vertex in mesh.vertices]
        if not mesh.polygons or not self.vertices:
            raise ValueError("Choose a closed mesh solid with faces.")

        self.low = Vector(tuple(min(p[axis] for p in self.vertices) for axis in range(3)))
        self.high = Vector(tuple(max(p[axis] for p in self.vertices) for axis in range(3)))
        self.size = self.high - self.low
        if min(self.size) <= _RAY_EPSILON_MM:
            raise ValueError("The source solid must have measurable thickness in all three axes.")

        check = bmesh.new()
        try:
            check.from_mesh(mesh)
            if any(not edge.is_manifold or not edge.is_contiguous for edge in check.edges):
                raise ValueError("The source needs a watertight mesh with consistent face normals.")
            if any(not vert.is_manifold for vert in check.verts):
                raise ValueError("The source contains a non-manifold or loose vertex.")
            signed_volume = check.calc_volume(signed=True) * local_to_mm.determinant()
            if abs(signed_volume) < 1e-8:
                raise ValueError("The source mesh has no measurable enclosed volume.")
        finally:
            check.free()

        self.faces = [tuple(poly.vertices) for poly in mesh.polygons]
        if signed_volume < 0:
            self.faces = [face[::-1] for face in self.faces]
        marked = mesh.attributes.get(PRESERVE_ATTRIBUTE)
        self.preserved = []
        if marked and marked.domain == "FACE" and marked.data_type == "BOOLEAN":
            self.preserved = [face for face, flag in zip(self.faces, marked.data) if flag.value]

        mesh.calc_loop_triangles()
        self.triangles = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.vertices, self.triangles, all_triangles=True)
        self.weights = None
        if settings.thickness_mode == "WEIGHT":
            group = source.vertex_groups.get(settings.weight_group)
            if group is None:
                raise ValueError("Choose a vertex group for the thickness field.")
            self.weights = [
                next((item.weight for item in vertex.groups if item.group == group.index), 0.0)
                for vertex in mesh.vertices
            ]

    def weight_at(self, point):
        closest, _, index, _ = self.tree.find_nearest(point)
        ids = self.triangles[index]
        a, b, c = (self.vertices[i] for i in ids)
        ab = b - a
        ac = c - a
        ap = closest - a
        aa, cross, cc = ab.dot(ab), ab.dot(ac), ac.dot(ac)
        denom = aa * cc - cross * cross
        wa, wb, wc = (self.weights[i] for i in ids)
        if denom <= 0:
            return wa
        u = (cc * ap.dot(ab) - cross * ap.dot(ac)) / denom
        v = (aa * ap.dot(ac) - cross * ap.dot(ab)) / denom
        return min(1.0, max(0.0, wa * (1.0 - u - v) + wb * u + wc * v))


class Grid:
    """Map cell-space positions to a box or between two opposed stock surfaces."""

    def __init__(self, stock, settings):
        self.stock = stock
        self.axis = _AXIS[settings.depth_axis]
        self.planar = tuple(axis for axis in range(3) if axis != self.axis)
        self.direction = Vector((0.0, 0.0, 0.0))
        self.direction[self.axis] = 1.0
        self.contour = settings.mapping == "CONTOUR"
        self.spans = stock.size.copy()
        self.rays = {}
        self.inset = settings.net_diameter_mm * 0.18 if settings.surface_net else 0.0
        if self.contour:
            u, v = self.planar
            depths = []
            for i, j in product(range(1, 8), repeat=2):
                interval = self.column(stock.low[u] + stock.size[u] * i / 8,
                                       stock.low[v] + stock.size[v] * j / 8)
                if interval:
                    depths.append(interval[1] - interval[0])
            if not depths:
                raise ValueError("No pad thickness was found on this depth axis. Try Cartesian mapping.")
            self.spans[self.axis] = median(depths)

        self.counts = tuple(max(1, ceil(span / settings.cell_size_mm)) for span in self.spans)
        if prod(self.counts) > _MAX_CELLS:
            raise ValueError("The grid exceeds 12,000 cells. Increase Cell Size.")

    def column(self, u, v):
        key = (round(u, 7), round(v, 7))
        if key not in self.rays:
            self.rays[key] = self._depth_interval(u, v)
        return self.rays[key]

    def _depth_interval(self, u, v):
        stock = self.stock
        depth = self.axis
        origin = stock.low.copy()
        origin[self.planar[0]], origin[self.planar[1]] = u, v
        origin[depth] -= 1.0
        front, _, _, _ = stock.tree.ray_cast(origin, self.direction, stock.size[depth] + 2.0)
        if front is None:
            return None

        origin[depth] = stock.high[depth] + 1.0
        back, _, _, _ = stock.tree.ray_cast(origin, -self.direction, stock.size[depth] + 2.0)
        if back is None or back[depth] - front[depth] <= 4.0 * _RAY_EPSILON_MM:
            return None

        after_front = front + self.direction * _RAY_EPSILON_MM
        first_exit, _, _, _ = stock.tree.ray_cast(after_front, self.direction)
        if first_exit is None:
            return None
        if abs(first_exit[depth] - back[depth]) > 10.0 * _RAY_EPSILON_MM:
            raise ValueError("A contour ray crosses multiple solid spans. Use Cartesian mapping or another depth axis.")
        return front[depth], back[depth]

    def map(self, point):
        fractions = tuple(value / count for value, count in zip(point, self.counts))
        mapped = Vector(tuple(start + span * fraction for start, span, fraction
                              in zip(self.stock.low, self.stock.size, fractions)))
        if self.contour:
            interval = self.column(*(mapped[axis] for axis in self.planar))
            if interval is None:
                return None
            front, back = interval
            inset = min(self.inset, 0.22 * (back - front))
            mapped[self.axis] = front + inset + fractions[self.axis] * (back - front - 2.0 * inset)
        return mapped

    def trim_end(self, inside, outside, mapped_inside):
        for _ in range(8):
            mid = tuple((a + b) * 0.5 for a, b in zip(inside, outside))
            mapped = self.map(mid)
            if mapped is None:
                outside = mid
            else:
                inside, mapped_inside = mid, mapped
        return mapped_inside


def _beam_paths(stock, grid, settings):
    points, edges = iter_lattice(settings.cell, grid.counts)
    paths = {tuple(sorted((points[a], points[b]))): False for a, b in edges}
    if grid.contour and settings.surface_net:
        points, edges = iter_surface_net(settings.cell, grid.counts, grid.axis)
        for a, b in edges:
            paths[tuple(sorted((points[a], points[b])))] = True

    radius_start = 0.5 * settings.diameter_mm
    radius_end = 0.5 * settings.end_diameter_mm
    gradient_axis = _AXIS[settings.gradient_axis]
    radii = {}

    def radius_at(point, is_net):
        if is_net:
            return settings.net_diameter_mm * 0.5
        if settings.thickness_mode == "UNIFORM":
            return radius_start
        key = tuple(point)
        if key not in radii:
            if settings.thickness_mode == "WEIGHT":
                factor = stock.weight_at(point)
            else:
                factor = (point[gradient_axis] - stock.low[gradient_axis]) / stock.size[gradient_axis]
            radii[key] = radius_start + (radius_end - radius_start) * factor
        return radii[key]

    beams = []
    for (start, end), is_net in paths.items():
        delta = tuple(b - a for a, b in zip(start, end))
        # Chord subdivision lets beams follow curvature and resolve silhouette crossings.
        steps = 1
        if grid.contour:
            distance = max(abs(delta[axis]) * grid.spans[axis] / grid.counts[axis] for axis in grid.planar)
            steps = max(1, ceil(distance / (settings.cell_size_mm / 6.0)))
        if settings.thickness_mode == "WEIGHT" and not is_net:
            steps = max(4, steps)
        last_point, last_mapped = start, grid.map(start)
        for i in range(1, steps + 1):
            point = tuple(a + d * i / steps for a, d in zip(start, delta))
            mapped = grid.map(point)
            a, b = last_mapped, mapped
            if grid.contour and (a is None) != (b is None):
                if a is None:
                    a = grid.trim_end(point, last_point, b)
                else:
                    b = grid.trim_end(last_point, point, a)
            if a is not None and b is not None and (a - b).length > 1e-5:
                beams.append((a, b, radius_at(a, is_net), radius_at(b, is_net)))
            last_point, last_mapped = point, mapped
    return beams


def _new_mesh(name, vertices, faces):
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def _beam_mesh(vertices, faces):
    """Fill the mesh arrays in bulk for dense voxel surfaces."""
    mesh = bpy.data.meshes.new("Lattice beam volume")
    try:
        mesh.vertices.add(len(vertices))
        mesh.vertices.foreach_set("co", vertices.astype(np.float32, copy=False).ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.astype(np.int32, copy=False).ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        mesh.update(calc_edges=True)
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def _mesh_beam_volume(context, beams, voxel):
    try:
        vertices, faces = mesh_from_beams(beams, voxel)
    except VolumeBudgetError:
        if not supports_sparse_volume():
            raise
    else:
        return _beam_mesh(vertices, faces)
    return beam_volume(context, beams, voxel)


def _component_volume(vertices):
    """Compute the enclosed volume of a small, oriented mesh component."""
    origin = vertices[0].co
    faces = {face for vertex in vertices for face in vertex.link_faces}
    six_volume = 0.0
    for face in faces:
        points = [vertex.co - origin for vertex in face.verts]
        six_volume += sum(points[0].dot(a.cross(b)) for a, b in zip(points[1:], points[2:]))
    return abs(six_volume) / 6.0


def _remove_voxel_slivers(check, voxel):
    """Remove detached fragments smaller than the volume grid can resolve."""
    scraps = []
    stack = []
    for seed in check.verts:
        if seed.tag:
            continue
        seed.tag = True
        stack.append(seed)
        component = []
        while stack:
            vertex = stack.pop()
            if len(component) <= 32:
                component.append(vertex)
            for edge in vertex.link_edges:
                neighbor = edge.other_vert(vertex)
                if not neighbor.tag:
                    neighbor.tag = True
                    stack.append(neighbor)

        if len(component) > 32:
            continue
        span = max(max(v.co[i] for v in component) - min(v.co[i] for v in component) for i in range(3))
        if span < voxel or _component_volume(component) < 0.01 * voxel ** 3:
            scraps.extend(component)

    if scraps and len(scraps) < len(check.verts):
        bmesh.ops.delete(check, geom=scraps, context="VERTS")
        return True
    return False


def _validate_result(mesh, voxel):
    if not mesh.polygons:
        raise ValueError("The lattice is empty after trimming. Try a smaller cell size or another mapping.")
    check = bmesh.new()
    try:
        check.from_mesh(mesh)
        cleaned = _remove_voxel_slivers(check, voxel)
        if any(not edge.is_manifold or not edge.is_contiguous for edge in check.edges):
            raise ValueError("The solid trim produced an open or non-manifold result. Try a finer voxel size.")
        if any(not vertex.is_manifold for vertex in check.verts):
            raise ValueError("The solid trim produced a non-manifold junction. Try a finer voxel size.")
        if cleaned:
            check.to_mesh(mesh)
            mesh.update()
    finally:
        check.free()


def build_lattice(context, source, settings):
    """Return a new, baked mesh without altering the source's geometry."""

    stock = Stock(context, source, settings)
    grid = Grid(stock, settings)
    diameters = [settings.diameter_mm]
    if settings.thickness_mode != "UNIFORM":
        diameters.append(settings.end_diameter_mm)
    if grid.contour and settings.surface_net:
        diameters.append(settings.net_diameter_mm)
    min_diameter = min(diameters)
    voxel = settings.voxel_size_mm
    if not voxel or voxel > min_diameter / 2.0:
        voxel = min_diameter / 3.0

    beams = _beam_paths(stock, grid, settings)
    if not beams:
        raise ValueError("No beams fit this solid. Try a smaller cell size or another depth axis.")

    collection = context.collection
    work_objects = []
    work_meshes = []
    result = None
    result_mesh = None

    def work_object(name, coordinates, polygons):
        mesh = _new_mesh(name, coordinates, polygons)
        work_meshes.append(mesh)
        obj = bpy.data.objects.new(name, mesh)
        work_objects.append(obj)
        collection.objects.link(obj)
        return obj

    try:
        volume_mesh = _mesh_beam_volume(context, beams, voxel)
        work_meshes.append(volume_mesh)
        lattice = bpy.data.objects.new(volume_mesh.name, volume_mesh)
        work_objects.append(lattice)
        collection.objects.link(lattice)
        boundary = work_object("Lattice clipping solid", stock.vertices, stock.faces)
        patch = None
        if stock.preserved and settings.preserve_depth_mm > 0:
            ids = dict.fromkeys(index for face in stock.preserved for index in face)
            remap = {index: i for i, index in enumerate(ids)}
            patch = work_object("Lattice face patches", [stock.vertices[index] for index in ids],
                                [tuple(remap[index] for index in face) for face in stock.preserved])
            skin = patch.modifiers.new("Thicken marked stock faces", "SOLIDIFY")
            skin.solidify_mode = "NON_MANIFOLD"
            skin.thickness = settings.preserve_depth_mm / 0.9
            skin.offset = -0.8
            skin.use_rim = True
            union = lattice.modifiers.new("Keep marked solid faces", "BOOLEAN")
            union.operation, union.solver, union.object = "UNION", "MANIFOLD", patch

        clip = lattice.modifiers.new("Trim to source solid", "BOOLEAN")
        clip.operation, clip.solver, clip.object = "INTERSECT", "MANIFOLD", boundary
        depsgraph = context.evaluated_depsgraph_get()
        result_mesh = bpy.data.meshes.new_from_object(lattice.evaluated_get(depsgraph), depsgraph=depsgraph)
        _validate_result(result_mesh, voxel)

        # Bake physical scale into mesh coordinates, leaving result transforms at unit scale.
        scene_scale = 1000.0 * context.scene.unit_settings.scale_length
        result_mesh.transform(Matrix.Scale(1.0 / scene_scale, 4))
        result = bpy.data.objects.new(f"{source.name} · {settings.cell.title()} Lattice", result_mesh)
        result.matrix_world = stock.to_world @ Matrix.Scale(scene_scale, 4)
        result_mesh.polygons.foreach_set("use_smooth", np.ones(len(result_mesh.polygons), dtype=np.bool_))
        result["lattice_source"] = source.name
        result["lattice_source_object"] = source
        result["lattice_cell"] = settings.cell
        result["lattice_voxel_mm"] = voxel
        result.color = (0.095, 0.52, 0.48, 1.0)
        collection.objects.link(result)
        return result
    except Exception:
        if result is not None:
            bpy.data.objects.remove(result, do_unlink=True)
        if result_mesh is not None:
            bpy.data.meshes.remove(result_mesh)
        raise
    finally:
        for obj in reversed(work_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in work_meshes:
            bpy.data.meshes.remove(mesh)
