"""Map unit cells, build the beam volume, and trim it to the source stock."""

from dataclasses import dataclass, replace
from itertools import product
from math import ceil, hypot, prod
from statistics import median

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .cartesian_net import projected_net_paths, projection_step
from .feature_edges import marked_edge_vertices
from .graph import cell_complexity, iter_lattice, iter_surface_net
from .cell_library import CELL_LABELS, SHEET_CELLS
from .cell_domain import FIT, resolve_grid, placement_settings
from .gyroid import mesh_gyroid, prepare_gyroid
from .normal_flow import NormalFlow
from .radial_grid import RadialGrid
from .spherical_grid import SphericalGrid
from .native_volume import beam_volume, supports_sparse_volume
from .solid_faces import preserved_face_indices
from .surface_inputs import read_surface_patch
from .thin_gyroid import mesh_thin_gyroid
from .volume import VolumeBudgetError, mesh_from_beams
from .voronoi import iter_voronoi
from .voronoi_net import voronoi_net_paths


_AXIS = {"X": 0, "Y": 1, "Z": 2}
_MAX_CELLS = 12_000
_RAY_EPSILON_MM = 0.0001


def stock_mm_frame(world, mm_per_unit):
    rotation = world.to_quaternion().to_matrix()
    local_to_mm = (rotation.transposed() @ world.to_3x3()) * mm_per_unit
    to_world = (rotation * (1.0 / mm_per_unit)).to_4x4()
    to_world.translation = world.translation
    return local_to_mm, to_world


class Stock:
    """Evaluated source geometry in an orthogonal, object-aligned millimeter frame."""

    def __init__(self, context, source, settings):
        mm_per_unit = 1000.0 * context.scene.unit_settings.scale_length
        local_to_mm, self.to_world = stock_mm_frame(source.matrix_world, mm_per_unit)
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
        self.preserved_ids = preserved_face_indices(
            mesh, source, settings.solid_weight_group, settings.solid_weight_threshold,
        )
        self.preserved = [self.faces[i] for i in sorted(self.preserved_ids)]
        self.feature_edges = marked_edge_vertices(mesh)

        mesh.calc_loop_triangles()
        self.triangles = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
        self.preserved_triangles = [
            tuple(triangle.vertices) for triangle in mesh.loop_triangles
            if triangle.polygon_index in self.preserved_ids
        ]
        if signed_volume < 0:
            self.triangles = [face[::-1] for face in self.triangles]
            self.preserved_triangles = [face[::-1] for face in self.preserved_triangles]
        self.tree = BVHTree.FromPolygons(self.vertices, self.triangles, all_triangles=True)

        self.surface_patch = None
        patch = getattr(source, "lattice_surface_patch", None)
        if patch is not None and settings.preserve_depth_mm > 0:
            if patch == source:
                raise ValueError("Choose a separate open mesh for the surfaces to keep.")
            self.surface_patch = read_surface_patch(context, self, patch)

        self.weights = None
        if settings.cell not in SHEET_CELLS and settings.thickness_mode == "WEIGHT":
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

    def __init__(self, stock, settings, pitches, offset, rotation):
        self.stock = stock
        self.axis = _AXIS[settings.depth_axis]
        self.planar = tuple(axis for axis in range(3) if axis != self.axis)
        self.direction = Vector(tuple(float(axis == self.axis) for axis in range(3)))
        self.contour = settings.mapping in {"CONTOUR", "NORMAL_FLOW"}
        self.radial = self.ray_projected = self.closed_arc = False
        self.flow = NormalFlow(stock, self.direction) if settings.mapping == "NORMAL_FLOW" else None
        self.normal_alignment = settings.normal_alignment
        self.rays = {}
        self.inset = settings.net_diameter_mm * 0.18 if self.contour and surface_net_enabled(settings) else 0.0
        self.rotation = rotation
        inverse = rotation.transposed()
        if settings.grid_spin:
            self.center = (stock.low + stock.high) * 0.5
            points = [inverse @ (p - self.center) for p in stock.vertices]
            low = Vector(tuple(min(p[d] for p in points) for d in range(3)))
            high = Vector(tuple(max(p[d] for p in points) for d in range(3)))
        else:
            self.center = Vector((0.0, 0.0, 0.0))
            low, high = stock.low, stock.high

        self.start = low.copy()
        self.spans = high - low
        if self.contour:
            depths = []
            for i, j in product(range(1, 8), repeat=2):
                location = low.copy()
                u, v = self.planar
                location[u] += self.spans[u] * i / 8
                location[v] += self.spans[v] * j / 8
                world = self.center + rotation @ location
                interval = self.column(world[u], world[v])
                if interval:
                    depths.append(interval.span if self.flow else interval[1] - interval[0])
            if not depths:
                raise ValueError("No pad thickness was found on this depth axis. Try Cartesian or another axis.")
            self.spans[self.axis] = median(depths)

        counts, self.pitch = resolve_grid(self.spans, pitches, settings)
        counts = list(counts)
        modes, _ = placement_settings(settings)
        self.depth_cells = (counts[self.axis] if modes[self.axis] == FIT
                            else self.spans[self.axis] / self.pitch[self.axis])
        offset = inverse @ offset
        for axis in self.planar if self.contour else range(3):
            phase = offset[axis] % self.pitch[axis]
            # An extra cell guarantees coverage while moving the grid phase.
            if min(phase, self.pitch[axis] - phase) > 1e-6:
                self.start[axis] += phase - self.pitch[axis]
                counts[axis] += 1
        self.counts = tuple(counts)
        self.labels = ("X", "Y", "Z")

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
        front_hit = stock.tree.ray_cast(origin, self.direction, stock.size[depth] + 2.0)
        front = front_hit[0]
        if front is None:
            return None

        origin[depth] = stock.high[depth] + 1.0
        back_hit = stock.tree.ray_cast(origin, -self.direction, stock.size[depth] + 2.0)
        back = back_hit[0]
        if back is None or back[depth] - front[depth] <= 4.0 * _RAY_EPSILON_MM:
            return None

        after_front = front + self.direction * _RAY_EPSILON_MM
        first_exit, _, _, _ = stock.tree.ray_cast(after_front, self.direction)
        if first_exit is None:
            return None
        if abs(first_exit[depth] - back[depth]) > 10.0 * _RAY_EPSILON_MM:
            raise ValueError("A contour ray crosses multiple solid spans. Try Radial Depth, Cartesian, or another depth axis.")
        if self.flow:
            return self.flow.column(front_hit, back_hit, self.normal_alignment)
        return front[depth], back[depth]

    def map(self, point):
        position = Vector(tuple(start + pitch * value for start, pitch, value
                                in zip(self.start, self.pitch, point)))
        mapped = self.center + self.rotation @ position
        if self.contour:
            interval = self.column(*(mapped[axis] for axis in self.planar))
            if interval is None:
                return None
            fraction = point[self.axis] / self.depth_cells
            if self.flow:
                inset = min(self.inset, 0.22 * interval.span)
                if fraction <= 1.0:
                    return interval.map(fraction, inset)
                end = interval.map(1.0, inset)
                tangent = end - interval.map(0.999, inset)
                return end + tangent * ((fraction - 1.0) / 0.001)
            front, back = interval
            inset = min(self.inset, 0.22 * (back - front))
            mapped[self.axis] = front + inset + fraction * (back - front - 2.0 * inset)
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


class VoronoiDomain:
    """Bound the scattered sites in stock space independently of the grid controls."""

    contour = False
    radial = False
    closed_arc = False
    flow = None
    labels = ("X", "Y", "Z")

    def __init__(self, stock, settings):
        self.axis = _AXIS[settings.depth_axis]
        self.planar = tuple(axis for axis in range(3) if axis != self.axis)
        self.direction = Vector(tuple(float(axis == self.axis) for axis in range(3)))
        spacing = settings.cell_size_mm
        self.counts = tuple(max(1, ceil(span / spacing)) for span in stock.size)
        # A small padding lets beams cross flat stock faces before the domain ends.
        padding = min(0.05 * spacing, 2.0)
        self.start = stock.low - Vector((padding,) * 3)
        self.pitch = tuple((span + 2.0 * padding) / count
                           for span, count in zip(stock.size, self.counts))

    def map(self, point):
        return Vector(tuple(start + pitch * value for start, pitch, value
                            in zip(self.start, self.pitch, point)))


def surface_net_enabled(settings):
    if settings.cell in SHEET_CELLS:
        return False
    if settings.cell == "VORONOI" or settings.mapping == "CARTESIAN":
        return settings.cartesian_surface_net
    return settings.surface_net


def effective_voxel(settings, include_edges=False):
    diameters = [settings.diameter_mm]
    if settings.thickness_mode != "UNIFORM":
        diameters.append(settings.end_diameter_mm)
    if surface_net_enabled(settings):
        diameters.append(settings.net_diameter_mm)
    if include_edges:
        diameters.append(settings.edge_beam_diameter_mm)
    smallest = min(diameters)
    requested = settings.voxel_size_mm
    return requested if 0.0 < requested <= smallest / 2.0 else smallest / 3.0


def _make_grid(stock, settings):
    if settings.mapping == "RADIAL":
        grid = RadialGrid(stock, settings)
    elif settings.mapping == "SPHERICAL":
        grid = SphericalGrid(stock, settings)
    else:
        pitches = tuple(value or settings.cell_size_mm for value in settings.grid_pitch_mm)
        offset = Vector(settings.grid_offset_mm)
        rotation = Matrix.Rotation(settings.grid_spin, 3, settings.depth_axis)
        grid = Grid(stock, settings, pitches, offset, rotation)
    if prod(grid.counts) > _MAX_CELLS:
        raise ValueError("The grid exceeds 12,000 cells. Increase the axis pitch or decrease the repeat count.")
    return grid


def mapped_paths(grid, paths, settings):
    """Yield the same mapped chords for guides, beams, and generation."""
    for start, end, kind in paths:
        delta = tuple(b - a for a, b in zip(start, end))
        steps = 1
        if grid.contour:
            planar_span = max(abs(delta[axis]) * grid.pitch[axis] for axis in grid.planar)
            steps = max(1, ceil(planar_span / (min(grid.pitch[axis] for axis in grid.planar) / 6.0)))
            if grid.flow:
                steps = max(steps, ceil(abs(delta[grid.axis]) * 8.0))
        if settings.thickness_mode == "WEIGHT" and kind != "net":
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
                yield a, b, kind
            last_point, last_mapped = point, mapped


def _graph_paths(grid, points, edges):
    if not grid.closed_arc:
        return (tuple(sorted((points[a], points[b]))) for a, b in edges)
    axis = grid.angle_axis
    seam = grid.counts[axis]
    # Keep the last angular cell and omit only the edges that duplicate
    # the zero-angle line. Its end points still map onto the same seam nodes.
    return (tuple(sorted((points[a], points[b]))) for a, b in edges
            if points[a][axis] != seam or points[b][axis] != seam)


def guide_paths(grid, settings):
    points, edges = iter_lattice("CUBIC", grid.counts)
    paths = (
        (start, end, "depth" if (grid.flow or grid.ray_projected) and start[grid.axis] != end[grid.axis] else "grid")
        for start, end in _graph_paths(grid, points, edges)
    )
    return mapped_paths(grid, paths, settings)


def _beam_paths(stock, grid, settings):
    if settings.cell == "VORONOI":
        points, edges = iter_voronoi(grid.counts, settings.voronoi_seed, spacing=grid.pitch)
    else:
        points, edges = iter_lattice(settings.cell, grid.counts, settings=settings)
    paths = dict.fromkeys(_graph_paths(grid, points, edges), "beams")
    use_net = surface_net_enabled(settings)
    if grid.contour and use_net:
        wrap_axis = grid.angle_axis if grid.closed_arc else None
        points, edges = iter_surface_net(
            settings.cell, grid.counts, grid.axis, wrap_axis=wrap_axis, settings=settings,
        )
        for pair in _graph_paths(grid, points, edges):
            paths[pair] = "net"

    radius_start = 0.5 * settings.diameter_mm
    radius_end = 0.5 * settings.end_diameter_mm
    net_radius = 0.5 * settings.net_diameter_mm
    gradient_axis = _AXIS[settings.gradient_axis]
    radii = {}

    def radius_at(point, is_net):
        if is_net:
            return net_radius
        if settings.thickness_mode == "UNIFORM":
            return radius_start
        key = tuple(point)
        if key not in radii:
            if settings.thickness_mode == "WEIGHT":
                factor = stock.weight_at(point)
            else:
                factor = (point[gradient_axis] - stock.low[gradient_axis]) / stock.size[gradient_axis]
                factor = min(1.0, max(0.0, factor))
            radii[key] = radius_start + (radius_end - radius_start) * factor
        return radii[key]

    beams = []
    net_segments = []
    for a, b, kind in mapped_paths(grid, ((a, b, kind) for (a, b), kind in paths.items()), settings):
        is_net = kind == "net"
        if is_net:
            net_segments.append(len(beams))
        beams.append((a, b, radius_at(a, is_net), radius_at(b, is_net)))
    if not grid.contour and use_net:
        net_paths = voronoi_net_paths if settings.cell == "VORONOI" else projected_net_paths
        net = [(a, b, net_radius, net_radius) for a, b in net_paths(stock, grid, beams, net_radius)]
        net_segments.extend(range(len(beams), len(beams) + len(net)))
        beams.extend(net)
    return beams, net_segments


@dataclass
class LatticePlan:
    stock: Stock
    grid: object
    beams: list
    net_segments: list
    feature_start: int
    voxel: float
    gyroid: object = None


class PreviewDeferred(ValueError):
    """A potentially slow plan is deferred to the explicit preview button."""


def _check_auto_preview(grid, settings):
    cells = prod(grid.counts)
    if settings.cell == "VORONOI":
        if cells > 650:
            raise PreviewDeferred("Large Voronoi preview. Click Update Preview.")
        return
    chords_per_cell, footprints_per_cell = cell_complexity(settings.cell)
    subdivisions = 6 if grid.contour else 1
    if grid.flow:
        edge_span = 0.5 if settings.cell in {"BCC", "OCTET", "KELVIN", "PYRAMID"} else 1.0
        # Kelvin struts span a quarter cell. Its net bridges span half a cell.
        if settings.cell == "KELVIN" and not settings.surface_net:
            edge_span = 0.25
        pitch_u, pitch_v = (grid.pitch[axis] for axis in grid.planar)
        planar_ratio = max(pitch_u, pitch_v) / min(pitch_u, pitch_v)
        subdivisions = ceil(edge_span * max(8.0, 6.0 * planar_ratio))
    if settings.thickness_mode == "WEIGHT":
        subdivisions = max(4, subdivisions)
    limit = 175_000 if grid.flow else 140_000
    if cells * chords_per_cell * subdivisions > limit:
        raise PreviewDeferred("Large grid preview. Click Update Preview.")
    if not grid.contour and settings.cartesian_surface_net:
        footprint_cells = prod(grid.counts[axis] for axis in grid.planar)
        span = hypot(*(grid.pitch[axis] for axis in grid.planar))
        samples = ceil(span / projection_step(grid, 0.5 * settings.net_diameter_mm))
        if 2 * footprint_cells * footprints_per_cell * samples > 140_000:
            raise PreviewDeferred("Large projected net. Click Update Preview.")


def prepare_lattice(context, source, settings, automatic=False):
    if automatic and len(source.data.polygons) > 80_000:
        raise PreviewDeferred("Detailed source mesh. Click Update Preview.")
    patch = getattr(source, "lattice_surface_patch", None)
    if automatic and settings.preserve_depth_mm > 0 and patch is not None and patch.type == "MESH":
        if len(patch.data.polygons) > 80_000:
            raise PreviewDeferred("Detailed surface mesh. Click Update Preview.")
    stock = Stock(context, source, settings)
    use_edges = settings.use_edge_beams and bool(stock.feature_edges)
    gyroid = None
    if settings.cell in SHEET_CELLS:
        grid = None
        gyroid = prepare_gyroid(stock, settings)
        voxel = gyroid.voxel
        beams, net_segments = [], []
    else:
        grid = VoronoiDomain(stock, settings) if settings.cell == "VORONOI" else _make_grid(stock, settings)
        if automatic:
            _check_auto_preview(grid, settings)
        voxel = effective_voxel(settings, use_edges)
        beams, net_segments = _beam_paths(stock, grid, settings)
    feature_start = len(beams)
    if use_edges:
        radius = settings.edge_beam_diameter_mm * 0.5
        for i, j in stock.feature_edges:
            a, b = stock.vertices[i], stock.vertices[j]
            if (a - b).length > 1e-5:
                beams.append((a, b, radius, radius))
    if gyroid is None and not beams:
        raise ValueError("No beams fit this solid. Try a smaller cell size or another depth axis.")
    return LatticePlan(stock, grid, beams, net_segments, feature_start, voxel, gyroid)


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


def _mesh_beam_volume(context, beams, voxel, method, adaptivity):
    sparse = supports_sparse_volume()
    if method != "SPARSE":
        try:
            vertices, faces = mesh_from_beams(beams, voxel)
        except VolumeBudgetError:
            if method != "AUTO" or not sparse:
                raise
        else:
            return _beam_mesh(vertices, faces), "DENSE"
    if not sparse:
        raise ValueError("Sparse OpenVDB meshing is unavailable in this Blender build. Choose Auto or Dense.")
    return beam_volume(context, beams, voxel, adaptivity), "SPARSE"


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


def _validate_result(mesh, voxel, remove_slivers):
    if not mesh.polygons:
        raise ValueError("The lattice is empty after trimming. Try a smaller cell size or another mapping.")
    check = bmesh.new()
    try:
        check.from_mesh(mesh)
        cleaned = remove_slivers and _remove_voxel_slivers(check, voxel)
        if any(not edge.is_manifold or not edge.is_contiguous for edge in check.edges):
            raise ValueError("The solid trim produced an open or non-manifold result. Try a finer voxel size.")
        if any(not vertex.is_manifold for vertex in check.verts):
            raise ValueError("The solid trim produced a non-manifold junction. Try a finer voxel size.")
        if cleaned:
            check.to_mesh(mesh)
            mesh.update()
    finally:
        check.free()


def _beams_near_stock(stock, beams, direction, voxel):
    """Skip beams whose entire voxelized capsule lies outside the trim solid."""
    directions = (direction, -direction)
    for beam in beams:
        a, b, radius_a, radius_b = beam
        midpoint = (a + b) * 0.5
        reach = (b - a).length * 0.5 + max(radius_a, radius_b) + 2.0 * voxel
        if stock.tree.find_nearest(midpoint, reach)[2] is not None:
            yield beam
            continue
        # The bounding sphere misses the boundary. Keep it unless a ray
        # reaches the exterior without crossing any surface.
        if all(stock.tree.ray_cast(midpoint, ray)[2] is not None for ray in directions):
            yield beam


def _gyroid_geometry(gyroid, beams):
    if not gyroid.thin_wall:
        vertices, faces = mesh_gyroid(gyroid, edge_beams=beams)
        return vertices, faces, gyroid.voxel

    steps = (gyroid.voxel,)
    if gyroid.automatic_sampling:
        # Trade some surface detail for fewer triangles while keeping at least
        # six samples per period and applying exactly the same wall offset.
        sample_counts = (7.25, 6.67, 6.0) if gyroid.cell == "GYROID" else (10.5, 9.2, 8.0)
        steps += tuple(gyroid.period / samples for samples in sample_counts)
    for step in steps:
        try:
            vertices, faces = mesh_thin_gyroid(replace(gyroid, voxel=step))
        except VolumeBudgetError:
            continue
        return vertices, faces, step

    if gyroid.automatic_sampling:
        raise VolumeBudgetError(
            "The surface lattice exceeds the mesh budget at automatic sampling. "
            "Increase Period or set a larger Sampling Step in Mesh Output."
        )
    raise VolumeBudgetError(
        f"The surface lattice exceeds the mesh budget at {gyroid.voxel:.3g} mm. "
        "Increase Sampling Step or set it to 0 for automatic sampling."
    )


def build_lattice_steps(context, source, settings):
    """Yield bake milestones and return the finished object."""

    yield 0.08, "Planning lattice…"
    view_layer = context.view_layer
    hidden = source.hide_get(view_layer=view_layer)
    try:
        if hidden:
            source.hide_set(False, view_layer=view_layer)
            view_layer.update()
        plan = prepare_lattice(context, source, settings)
    finally:
        if hidden:
            source.hide_set(True, view_layer=view_layer)
            view_layer.update()
    stock = plan.stock
    voxel = plan.voxel

    collection = context.collection
    scene_scale = 1000.0 * context.scene.unit_settings.scale_length
    work_objects = []
    work_meshes = []
    result = None
    result_mesh = None
    finished = False

    def work_object(name, coordinates, polygons):
        mesh = _new_mesh(name, coordinates, polygons)
        work_meshes.append(mesh)
        obj = bpy.data.objects.new(name, mesh)
        work_objects.append(obj)
        collection.objects.link(obj)
        return obj

    def add_solid_skin(lattice, vertices, faces, label, outward_padding=0.0):
        patch = work_object(label, vertices, faces)
        depth = settings.preserve_depth_mm
        outward = depth / 9.0 + outward_padding
        skin = patch.modifiers.new("Thicken surfaces inward", "SOLIDIFY")
        skin.solidify_mode = "NON_MANIFOLD"
        skin.thickness = depth + outward
        skin.offset = (outward - depth) / (outward + depth)
        skin.use_rim = True
        union = lattice.modifiers.new(label, "BOOLEAN")
        union.operation, union.solver, union.object = "UNION", "MANIFOLD", patch

    def discard_work():
        while work_objects:
            bpy.data.objects.remove(work_objects.pop(), do_unlink=True)
        while work_meshes:
            bpy.data.meshes.remove(work_meshes.pop())

    try:
        yield 0.30, "Building lattice geometry…"
        thin_wall = plan.gyroid is not None and plan.gyroid.thin_wall
        if plan.gyroid is not None:
            vertices, faces, voxel = _gyroid_geometry(plan.gyroid, plan.beams)
            volume_mesh, method = _beam_mesh(vertices, faces), "IMPLICIT"
        else:
            beams = plan.beams
            if not plan.grid.contour and (settings.cell == "VORONOI" or surface_net_enabled(settings)):
                beams = list(_beams_near_stock(stock, beams, plan.grid.direction, voxel))
            volume_mesh, method = _mesh_beam_volume(
                context, beams, voxel, settings.mesh_method, settings.mesh_adaptivity,
            )
        work_meshes.append(volume_mesh)

        edge_mesh = None
        if thin_wall and plan.beams:
            yield 0.50, "Building marked edge beams…"
            edge_voxel = min(voxel, settings.edge_beam_diameter_mm / 3.0)
            edge_mesh, _ = _mesh_beam_volume(context, plan.beams, edge_voxel, "AUTO", 0.15)
            work_meshes.append(edge_mesh)

        # Link the Boolean operands only while evaluating the trim so they do
        # not draw in the viewport between milestones.
        yield 0.64, "Fusing and trimming to the solid…"
        lattice = bpy.data.objects.new(volume_mesh.name, volume_mesh)
        work_objects.append(lattice)
        collection.objects.link(lattice)
        boundary = work_object("Lattice clipping solid", stock.vertices, stock.faces)
        if edge_mesh is not None:
            edge_volume = bpy.data.objects.new("Marked edge volume", edge_mesh)
            work_objects.append(edge_volume)
            collection.objects.link(edge_volume)
            union = lattice.modifiers.new("Use marked edge beams", "BOOLEAN")
            union.operation, union.solver, union.object = "UNION", "MANIFOLD", edge_volume
        if stock.preserved and settings.preserve_depth_mm > 0:
            ids = dict.fromkeys(index for face in stock.preserved for index in face)
            remap = {index: i for i, index in enumerate(ids)}
            vertices = [stock.vertices[index] for index in ids]
            faces = [tuple(remap[index] for index in face) for face in stock.preserved]
            add_solid_skin(lattice, vertices, faces, "Keep marked solid faces")
        if stock.surface_patch is not None:
            patch = stock.surface_patch
            add_solid_skin(lattice, patch.vertices, patch.faces, "Keep imported surfaces", patch.max_gap_mm)

        clip = lattice.modifiers.new("Trim to source solid", "BOOLEAN")
        clip.operation, clip.solver, clip.object = "INTERSECT", "MANIFOLD", boundary
        depsgraph = context.evaluated_depsgraph_get()
        result_mesh = bpy.data.meshes.new_from_object(lattice.evaluated_get(depsgraph), depsgraph=depsgraph)
        discard_work()

        yield 0.84, "Checking the mesh…"
        cleanup_scale = min(voxel, plan.gyroid.wall / 2.4) if thin_wall else voxel
        _validate_result(result_mesh, cleanup_scale, settings.cleanup_slivers)

        yield 0.96, "Finishing the mesh…"
        # Bake physical scale into mesh coordinates, leaving result transforms at unit scale.
        result_mesh.transform(Matrix.Scale(1.0 / scene_scale, 4))
        result = bpy.data.objects.new(f"{source.name} · {CELL_LABELS[settings.cell]} Lattice", result_mesh)
        result.matrix_world = stock.to_world @ Matrix.Scale(scene_scale, 4)
        if settings.smooth_shading:
            result_mesh.polygons.foreach_set("use_smooth", np.ones(len(result_mesh.polygons), dtype=np.bool_))
        result["lattice_source"] = source.name
        result["lattice_source_object"] = source
        result["lattice_cell"] = settings.cell
        result["lattice_voxel_mm"] = voxel
        result["lattice_mesh_method"] = method
        result.color = (0.095, 0.52, 0.48, 1.0)
        collection.objects.link(result)
        finished = True
        return result
    finally:
        discard_work()
        if not finished:
            if result is not None:
                bpy.data.objects.remove(result, do_unlink=True)
            if result_mesh is not None:
                bpy.data.meshes.remove(result_mesh)


def build_lattice(context, source, settings):
    """Return a new, baked mesh without altering the source's geometry."""
    steps = build_lattice_steps(context, source, settings)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value
