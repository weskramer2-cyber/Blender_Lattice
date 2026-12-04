"""Build a thin shell from a sampled gyroid middle surface."""

from math import ceil, prod, sqrt

import numpy as np

from .gyroid import _MAX_FIELD_SAMPLES, _MAX_FIELD_TRIANGLES, _trig
from .volume import VolumeBudgetError, _extract_surface, _mixed_cubes


_TILE_WIDTH = 1


def _center_mesh(gyroid, spacing):
    # Leave room for both wall offsets and the Boolean trim at the stock boundary.
    padding = 2.0 * spacing + 0.5 * gyroid.wall
    origin = np.asarray(gyroid.stock.low, dtype=np.float64) - padding
    upper = np.asarray(gyroid.stock.high, dtype=np.float64) + padding
    dimensions = tuple(ceil((high - low) / spacing) + 1 for low, high in zip(origin, upper))
    if prod(dimensions) > _MAX_FIELD_SAMPLES:
        raise VolumeBudgetError(
            "The gyroid middle surface exceeds the sampling budget. "
            "Increase the sampling step or period."
        )

    coordinates = tuple((low + spacing * np.arange(count)).astype(np.float32)
                        for low, count in zip(origin, dimensions))
    (sx, cx), (sy, cy), (sz, cz) = _trig(gyroid, coordinates)
    field = sx[:, None, None] * cy[None, :, None] + sy[None, :, None] * cz[None, None, :]
    field += sz[None, None, :] * cx[:, None, None]

    # Avoid degenerate triangles when a grid sample is too close to zero.
    epsilon = 0.001
    field = np.copysign(np.maximum(np.abs(field), epsilon), field)
    floor, ceiling = _support_envelope(gyroid, origin, spacing, dimensions)
    cubes = _supported_cubes(field, floor, ceiling)
    vertices, faces = _extract_surface(
        field, origin, spacing, max_triangles=_MAX_FIELD_TRIANGLES, cubes=cubes,
    )
    scaled = (vertices - origin) / spacing
    plane = tuple(np.clip(np.floor(scaled[:, axis] / _TILE_WIDTH).astype(int), 0, count - 1)
                  for axis, count in zip((0, 2), floor.shape))
    supported = (scaled[:, 1] >= floor[plane]) & (scaled[:, 1] <= ceiling[plane])
    return _cut_middle(vertices, faces, supported)


def _support_envelope(gyroid, origin, spacing, dimensions):
    # Project triangle bounds onto XZ tiles, enclosing every stock span on Y.
    # A cap on the line between two cut midpoints lies within sqrt(7)/4 of
    # the triangle's longest side from an excluded vertex. The cube's
    # diagonal is sqrt(3), so include sqrt(21)/4 plus the wall offset.
    tile_shape = tuple(ceil(dimensions[axis] / _TILE_WIDTH) for axis in (0, 2))
    floor = np.full(tile_shape, np.inf)
    ceiling = np.full(tile_shape, -np.inf)
    halo = sqrt(21.0) / 4.0 + 0.5 * gyroid.wall / spacing + 0.1
    stock = gyroid.stock
    triangles = (np.asarray(stock.vertices)[np.asarray(stock.triangles)] - origin) / spacing
    low = triangles.min(axis=1) - halo
    high = triangles.max(axis=1) + halo
    starts = np.maximum(np.floor(low[:, (0, 2)] / _TILE_WIDTH).astype(int), 0)
    stops = np.minimum(np.floor(high[:, (0, 2)] / _TILE_WIDTH).astype(int) + 1, tile_shape)
    for start, stop, bottom, top in zip(starts, stops, low[:, 1], high[:, 1]):
        footprint = tuple(slice(a, b) for a, b in zip(start, stop))
        np.minimum(floor[footprint], bottom, out=floor[footprint])
        np.maximum(ceiling[footprint], top, out=ceiling[footprint])
    return floor, ceiling


def _supported_cubes(field, floor, ceiling):
    # A unit cube can straddle an XZ tile boundary. Keep it if its Y extent
    # touches the envelope of any tile containing part of the cube.
    cubes = _mixed_cubes(field)
    x, y, z = np.unravel_index(cubes, field.shape)
    keep = np.zeros(len(cubes), dtype=bool)
    for dx in (0, 1):
        tx = (x + dx) // _TILE_WIDTH
        for dz in (0, 1):
            tz = (z + dz) // _TILE_WIDTH
            keep |= (y <= ceiling[tx, tz]) & (y + 1 >= floor[tx, tz])
    return cubes[keep]


def _cut_middle(vertices, faces, inside):
    # Clip the open surface before offsetting it. Shared cut edges generate
    # a single midpoint and avoid open or nonmanifold cracks in the wall.
    masks = inside[faces] @ np.array((1, 2, 4), dtype=np.uint8)
    count = len(vertices)
    retained = [faces[masks == 7] * (count + 1)]
    for i in range(3):
        bit = 1 << i
        order = (i, (i + 1) % 3, (i + 2) % 3)
        a, b, c = faces[masks == bit][:, order].T
        ab = np.minimum(a, b) * count + np.maximum(a, b)
        ac = np.minimum(a, c) * count + np.maximum(a, c)
        retained.append(np.column_stack((a * (count + 1), ab, ac)))
        a, b, c = faces[masks == (7 - bit)][:, order].T
        ab = np.minimum(a, b) * count + np.maximum(a, b)
        ac = np.minimum(a, c) * count + np.maximum(a, c)
        b, c = b * (count + 1), c * (count + 1)
        retained.extend((np.column_stack((ab, b, c)), np.column_stack((ab, c, ac))))
    faces = np.concatenate(retained)
    keys, faces = np.unique(faces.ravel(), return_inverse=True)
    a, b = np.divmod(keys, count)
    return 0.5 * (vertices[a] + vertices[b]), faces.reshape(-1, 3)


def _offsets(gyroid, vertices):
    (sx, cx), (sy, cy), (sz, cz) = _trig(gyroid, vertices.T)
    gradient = np.column_stack((
        cx * cy - sx * sz,
        cy * cz - sx * sy,
        cz * cx - sy * sz,
    ))
    return gradient * (0.5 * gyroid.wall / np.linalg.norm(gradient, axis=1))[:, None]


def _boundary_edges(faces, count):
    # Preserve edge directions so caps meet both sheet faces with consistent winding.
    directed = np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    start, end = directed.T
    keys = np.minimum(start, end) * count + np.maximum(start, end)
    _, indices, multiples = np.unique(keys, return_index=True, return_counts=True)
    return directed[indices[multiples == 1]].T


def mesh_thin_gyroid(gyroid):
    """Return a closed gyroid wall with thickness independent of sample spacing."""
    vertices, middle = _center_mesh(gyroid, gyroid.voxel)
    if len(middle) > _MAX_FIELD_TRIANGLES // 2:
        raise VolumeBudgetError("The gyroid wall exceeds the triangle budget. Increase the sampling step or period.")
    count = len(vertices)
    start, end = _boundary_edges(middle, count)
    if 2 * (len(middle) + len(start)) > _MAX_FIELD_TRIANGLES:
        raise VolumeBudgetError("The capped gyroid wall exceeds the triangle budget. Increase the sampling step or period.")
    delta = _offsets(gyroid, vertices)
    faces = np.concatenate((
        middle,
        middle[:, ::-1] + count,
        np.column_stack((end, start, start + count)),
        np.column_stack((end, start + count, end + count)),
    ))
    return np.concatenate((vertices + delta, vertices - delta)), faces
