"""Tie nearby exposed Voronoi beam ends together on each outer face."""

from math import ceil, dist

from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

from .cartesian_net import _Projection, _RAY_EPSILON, _crossings, _planar_key, projection_step


# The BVH reports float32 positions. Compare hits from two different rays in mm.
_HIT_TOLERANCE = 0.004


def _visible_exits(project, beams):
    sides = ({}, {})
    checked = {}
    for start, end, *_ in beams:
        # Include beam ends that lie exactly on the stock boundary.
        step = (end - start).normalized() * (2.0 * _RAY_EPSILON)
        for hit in _crossings(project.stock, start - step, end + step):
            coordinate = _planar_key(hit, project.planar)
            for side, direction in enumerate(project.directions):
                key = coordinate, side
                if key not in checked:
                    origin = hit.copy()
                    origin[project.axis] = project.origins[side]
                    point, _, _, _ = project.stock.tree.ray_cast(origin, direction, project.ray_length)
                    checked[key] = point
                point = checked[key]
                if point is None or abs(hit[project.axis] - point[project.axis]) > _HIT_TOLERANCE:
                    continue
                inset = project.at(coordinate, side)
                if inset is not None:
                    sides[side][coordinate] = inset
    return sides


def _cluster_exits(exits, radius):
    """Coalesce nearby attachment points within one net beam's reach."""
    indexed = sorted(exits.items())
    tree = KDTree(len(indexed))
    for index, (_, point) in enumerate(indexed):
        tree.insert(point, index)
    tree.balance()
    nearby = set()
    retained = []
    for index, (coordinate, point) in enumerate(indexed):
        if index in nearby:
            continue
        retained.append((coordinate, point))
        nearby.update(neighbor for _, neighbor, _ in tree.find_range(point, 0.5 * radius))
    return retained


def _neighbors(points, max_length):
    """Suggest short, noncrossing neighbors in the footprint of one face."""
    if len(points) < 2:
        return []
    coords = [Vector(coordinate) for coordinate, _ in points]
    _, edges, _, original, _, _ = delaunay_2d_cdt(coords, [], [], 0, 1e-5)
    pairs = [tuple(sorted((original[a][0], original[b][0]))) for a, b in edges]
    # A row of collinear exits can have no triangles.
    if not pairs:
        pairs = zip(range(len(points) - 1), range(1, len(points)))
    distances = ((dist(points[a][1], points[b][1]), a, b) for a, b in pairs)
    return [(a, b) for length, a, b in sorted(distances) if length <= max_length]


def _full_link(project, a, b, side, step, max_length):
    """A link must stay attached from end to end without crossing a hole."""
    count = max(1, ceil(dist(a, b) / step))
    pieces = []
    previous = a
    for index in range(1, count + 1):
        t = index / count
        next_point = b if index == count else tuple(round(u + (v - u) * t, 5) for u, v in zip(a, b))
        pieces.extend(project.drape(previous, next_point, side))
        previous = next_point
    if not pieces:
        return None
    if pieces[0][0] != project.at(a, side) or pieces[-1][1] != project.at(b, side):
        return None
    if any(left[1] != right[0] for left, right in zip(pieces, pieces[1:])):
        return None
    return pieces if sum(dist(u, v) for u, v in pieces) <= max_length else None


def _net_links(project, points, side, step, max_length):
    neighbors = _neighbors(points, max_length)
    parent = list(range(len(points)))
    degree = [0] * len(points)
    connected = set()
    rejected = set()

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def place(a, b):
        pieces = _full_link(project, points[a][0], points[b][0], side, step, max_length)
        if pieces is None:
            rejected.add((a, b))
        else:
            connected.add((a, b))
            degree[a] += 1
            degree[b] += 1
        return pieces

    # Connect local groups with a minimum spanning forest of valid links.
    for a, b in neighbors:
        first, second = root(a), root(b)
        if first == second:
            continue
        pieces = place(a, b)
        if pieces is not None:
            parent[second] = first
            yield from pieces

    # Brace terminal nodes where a short neighboring link fits.
    for a, b in neighbors:
        if min(degree[a], degree[b]) >= 2 or max(degree[a], degree[b]) >= 3:
            continue
        if (a, b) in connected or (a, b) in rejected:
            continue
        pieces = place(a, b)
        if pieces is not None:
            yield from pieces


def voronoi_net_paths(stock, grid, beams, radius):
    """Yield net segments attached to visible front and back beam exits."""
    project = _Projection(stock, grid, radius)
    step = projection_step(grid, radius)
    max_length = 1.75 * max(grid.pitch[axis] for axis in grid.planar)
    for side, exits in enumerate(_visible_exits(project, beams)):
        if len(exits) < 2:
            continue
        points = _cluster_exits(exits, radius)
        yield from _net_links(project, points, side, step, max_length)
