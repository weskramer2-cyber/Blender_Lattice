"""A shaded center-surface preview of the clipped gyroid sheet."""

from math import ceil, prod

import numpy as np
from mathutils import Vector

from .gyroid import _trig
from .volume import _extract_surface


_MAX_SAMPLES = 245_000
_SAMPLES_PER_PERIOD = 6.0
_CLASSIFY_RAY = Vector((0.37, 0.59, 0.71)).normalized()


def _stock_distance(stock, point):
    sample = Vector(point)
    nearest, normal, _, distance = stock.tree.find_nearest(sample)
    if nearest is None:
        return 1.0
    signed = (sample - nearest).dot(normal)
    if distance > 1e-4 and abs(signed) <= 1e-4 * distance:
        # On an edge the nearest triangle normal can be tangent to the sample.
        # An oblique ray distinguishes an entry from an exit in that case.
        hit, surface_normal, _, _ = stock.tree.ray_cast(sample, _CLASSIFY_RAY)
        if hit is None:
            return distance
        return -distance if surface_normal.dot(_CLASSIFY_RAY) > 0 else distance
    return distance if signed > 0.0 else -distance


def _clip_surface(stock, vertices, faces):
    """Trim the coarse sheet to the stock boundary along crossing edges."""
    distance = np.fromiter((_stock_distance(stock, point) for point in vertices),
                           dtype=np.float32, count=len(vertices))
    inside = distance <= 0.0
    face_inside = inside[faces]
    keep_count = face_inside.sum(axis=1)
    kept = [faces[keep_count == 3]]
    mixed = (keep_count == 1) | (keep_count == 2)
    if mixed.any():
        border_faces = faces[mixed]
        signs = face_inside[mixed]
        crosses = signs != np.roll(signs, -1, axis=1)
        pairs = np.stack((border_faces[crosses], np.roll(border_faces, -1, axis=1)[crosses]), axis=1)
        pairs, cut_indices = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
        a, b = pairs.T
        fraction = distance[a] / (distance[a] - distance[b])
        edge_nodes = vertices[a] + (vertices[b] - vertices[a]) * fraction[:, None]
        outside = np.where(inside[a], b, a)
        inside_nodes = np.where(inside[a], a, b)
        # Signed distance provides the split, while the ray places the cut
        # point on the actual stock rather than extrapolating around a corner.
        for index, (outer, inner) in enumerate(zip(outside, inside_nodes)):
            start = Vector(vertices[outer])
            delta = Vector(vertices[inner]) - start
            if not delta.length_squared:
                continue
            hit, _, _, _ = stock.tree.ray_cast(start, delta.normalized(), delta.length + 1e-5)
            if hit is None:
                hit, _, _, _ = stock.tree.find_nearest(Vector(edge_nodes[index]))
            if hit is not None:
                edge_nodes[index] = hit
        edge_ids = np.full(border_faces.shape, -1, dtype=np.int64)
        edge_ids[crosses] = cut_indices + len(vertices)
        vertices = np.concatenate((vertices, edge_nodes))

        single = signs.sum(axis=1) == 1
        for pivot in range(3):
            next_corner = (pivot + 1) % 3
            prev_corner = (pivot + 2) % 3
            one = single & signs[:, pivot]
            kept.append(np.column_stack((border_faces[one, pivot], edge_ids[one, pivot],
                                         edge_ids[one, prev_corner])))
            two = ~single & ~signs[:, pivot]
            kept.append(np.column_stack((edge_ids[two, pivot], border_faces[two, next_corner],
                                         border_faces[two, prev_corner])))
            kept.append(np.column_stack((edge_ids[two, pivot], border_faces[two, prev_corner],
                                         edge_ids[two, prev_corner])))

    faces = np.concatenate(kept)
    a, b, c = (vertices[faces[:, index]] for index in range(3))
    normals = np.cross(b - a, c - a)
    faces = faces[np.einsum("ij,ij->i", normals, normals) > 1e-12]
    kept_vertices, indices = np.unique(faces, return_inverse=True)
    return (vertices[kept_vertices].astype(np.float32),
            indices.reshape((-1, 3)).astype(np.int32))


def preview_gyroid(gyroid):
    """Return a coarse clipped center sheet as stock-space vertices and triangles."""
    stock = gyroid.stock
    step = max(gyroid.period / _SAMPLES_PER_PERIOD, (prod(stock.size) / _MAX_SAMPLES) ** (1.0 / 3.0))
    origin = np.asarray(stock.low, dtype=np.float32)
    counts = tuple(ceil(span / step) + 1 for span in stock.size)
    while prod(counts) > _MAX_SAMPLES:
        step *= 1.04
        counts = tuple(ceil(span / step) + 1 for span in stock.size)
    coords = tuple(start + step * np.arange(n, dtype=np.float32)
                   for start, n in zip(origin, counts))
    (sx, cx), (sy, cy), (sz, cz) = tuple(
        tuple(value.reshape(tuple(-1 if index == axis else 1 for index in range(3)))
              for value in pair)
        for axis, pair in enumerate(_trig(gyroid, coords))
    )
    field = sx * cy + sy * cz + sz * cx
    if field.min() >= 0.0 or field.max() < 0.0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    epsilon = 1e-5
    field[(field >= 0.0) & (field < epsilon)] = epsilon
    field[(field < 0.0) & (field > -epsilon)] = -epsilon
    vertices, faces = _extract_surface(field, origin, step)
    return _clip_surface(stock, vertices, faces)
