"""Seeded 3D Voronoi beam graphs bounded by a Cartesian grid box."""

from itertools import product
from math import prod

import numpy as np


MAX_SITES = 5_000
_SITE_JITTER = 0.28
_CUT_TOLERANCE = 1e-11
_CUBE_CORNERS = tuple(product((0, 1), repeat=3))
_CUBE_FACES = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
               (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))


def _seed_sites(counts, seed):
    """Jitter one site within each unit cube, preserving a local distance bound."""
    rng = np.random.default_rng(int(seed) % (1 << 64))
    centers = np.moveaxis(np.indices(counts, dtype=np.float64), 0, -1) + 0.5
    return centers + rng.uniform(-_SITE_JITTER, _SITE_JITTER, size=centers.shape)


def _start_cell(site, bounds, reach):
    low = np.maximum(-site, -reach)
    high = np.minimum(bounds - site, reach)
    vertices = np.asarray([
        tuple(high[axis] if sides[axis] else low[axis] for axis in range(3))
        for sides in _CUBE_CORNERS
    ])
    faces = []
    for axis in range(3):
        left = -(2 * axis + 1) if low[axis] == -site[axis] else None
        right = -(2 * axis + 2) if high[axis] == bounds[axis] - site[axis] else None
        faces.extend(((left, _CUBE_FACES[2 * axis]), (right, _CUBE_FACES[2 * axis + 1])))
    return vertices, faces


def _cap_face(points, normal):
    """Order the intersections around the new planar convex face."""
    unit = normal / np.linalg.norm(normal)
    reference = np.zeros(3)
    reference[np.argmin(np.abs(unit))] = 1.0
    tangent = np.cross(unit, reference)
    bitangent = np.cross(unit, tangent)
    relative = points - points.mean(axis=0)
    return np.argsort(np.arctan2(relative @ bitangent, relative @ tangent))


def _clip_cell(vertices, faces, plane, delta, signed):
    """Clip a convex indexed polyhedron by one site bisector."""
    keep = signed <= 0.0
    retained = np.flatnonzero(keep)
    new_vertices = list(vertices[retained])
    remap = {int(previous): current for current, previous in enumerate(retained)}
    crossings = {}
    cap = set()
    result = []

    for face_plane, polygon in faces:
        outline = []
        a = polygon[-1]
        for b in polygon:
            if keep[a] != keep[b]:
                key = (min(a, b), max(a, b))
                index = crossings.get(key)
                if index is None:
                    if signed[a] == 0:
                        index = remap[a]
                    elif signed[b] == 0:
                        index = remap[b]
                    else:
                        fraction = signed[a] / (signed[a] - signed[b])
                        index = len(new_vertices)
                        new_vertices.append(vertices[a] + fraction * (vertices[b] - vertices[a]))
                    crossings[key] = index
                    cap.add(index)
                if not outline or outline[-1] != index:
                    outline.append(index)
            if keep[b]:
                index = remap[b]
                if not outline or outline[-1] != index:
                    outline.append(index)
            a = b
        if len(outline) > 1 and outline[0] == outline[-1]:
            outline.pop()
        if len(outline) >= 3:
            result.append((face_plane, tuple(outline)))

    coords = np.asarray(new_vertices)
    cap = tuple(sorted(cap))
    if len(cap) >= 3:
        order = _cap_face(coords[np.asarray(cap)], delta)
        result.append((plane, tuple(cap[corner] for corner in order)))
    return coords, result


def _cell(site, bounds, neighbors, indices, reach):
    vertices, faces = _start_cell(site, bounds, reach)
    differences = neighbors - site
    squared = np.einsum("ij,ij->i", differences, differences)
    consider = np.flatnonzero((squared > 0) & (squared < 4 * reach ** 2))
    order = consider[np.argsort(squared[consider])]
    radius_sq = np.einsum("ij,ij->i", vertices, vertices).max()

    for candidate in order:
        distance_sq = squared[candidate]
        if distance_sq > 4 * radius_sq:
            break
        delta = differences[candidate]
        signed = vertices @ delta - 0.5 * distance_sq
        if signed.max() <= _CUT_TOLERANCE:
            continue
        signed[np.abs(signed) < _CUT_TOLERANCE] = 0.0
        vertices, faces = _clip_cell(vertices, faces, int(indices[candidate]), delta, signed)
        radius_sq = np.einsum("ij,ij->i", vertices, vertices).max()

    return site + vertices, faces


def iter_voronoi(counts, seed, spacing=(1.0, 1.0, 1.0)):
    """Return the unique vertices and struts of a bounded 3D Voronoi diagram.

    Counts define both the number of seeded sites and the bounds 0..counts on
    each axis. Each cell is clipped by the exact Euclidean bisectors and the
    six box planes. The struts include the subdivided boundary skeleton.
    Spacing sets the Euclidean metric without changing the output coordinates.
    """
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError("Voronoi needs a positive cell count on all three axes.")
    if prod(counts) > MAX_SITES:
        raise ValueError(f"Voronoi supports up to {MAX_SITES:,} sites. Increase Cell Size.")

    steps = np.asarray(spacing, dtype=np.float64)
    if steps.shape != (3,) or not np.isfinite(steps).all() or (steps <= 0).any():
        raise ValueError("Voronoi needs positive, finite spacing on all axes.")
    steps = steps / steps.max()
    reach = np.linalg.norm(steps) * (0.5 + _SITE_JITTER) + 1e-6

    sites = _seed_sites(counts, seed) * steps
    indices = np.arange(prod(counts), dtype=np.int32).reshape(counts)
    bounds = np.asarray(counts, dtype=np.float64) * steps
    search = np.minimum(counts, 2 * reach / steps + 2 * _SITE_JITTER).astype(np.int32)
    points = []
    point_indices = {}
    edges = {}

    for location in np.ndindex(counts):
        owner = int(indices[location])
        # A rival beyond 2R cannot influence the cell, since any point inside
        # the box has a site within R in its own grid cube.
        region = tuple(slice(max(0, i - window), i + window + 1)
                       for i, window in zip(location, search))
        coords, faces = _cell(sites[location], bounds, sites[region].reshape(-1, 3),
                              indices[region].ravel(), reach)

        # A corner's unique key is its equidistant sites and bounding planes,
        # which avoids coordinate rounding at independently built cells.
        incident = [[owner] for _ in coords]
        for plane, polygon in faces:
            if plane is None:
                raise RuntimeError("A Voronoi cell exceeded its local clipping bound.")
            for corner in polygon:
                incident[corner].append(plane)

        local = {}
        for corner, planes in enumerate(incident):
            if len(planes) < 4:
                continue
            key = tuple(sorted(planes))
            point = point_indices.get(key)
            if point is None:
                point = len(points)
                point_indices[key] = point
                points.append(tuple(float(x) for x in np.clip(coords[corner] / steps, 0.0, counts)))
            local[corner] = point

        for _, polygon in faces:
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                start, end = local[a], local[b]
                if start != end:
                    edges[min(start, end), max(start, end)] = None

    return points, list(edges)
