"""Sample a sheet gyroid in millimeter coordinates and extract its wall volume."""

from dataclasses import dataclass
from math import ceil, pi, prod

import numpy as np
from mathutils import Vector

from .volume import VolumeBudgetError, _extract_surface, _rasterize


_MAX_FIELD_SAMPLES = 30_000_000
_MAX_FIELD_TRIANGLES = 5_500_000
_TILE_SAMPLES = 4
_PREVIEW_SLICES = (0.25, 0.50, 0.75)
_PREVIEW_SIDE = 168
_CORNERS_2D = ((0, 0), (1, 0), (1, 1), (0, 1))
_EDGES_2D = tuple(zip(_CORNERS_2D, _CORNERS_2D[1:] + _CORNERS_2D[:1]))
_PHASE = (0.173, 0.113, 0.237)
_CLIP_EPS = 0.0001


@dataclass
class GyroidPlan:
    stock: object
    period: float
    wall: float
    voxel: float
    counts: tuple
    triangle_range: tuple


def prepare_gyroid(stock, settings):
    """Plan a sheet gyroid independently of beam layout and grid settings."""
    period = settings.tpms_period_mm
    wall = settings.tpms_wall_mm
    voxel = settings.voxel_size_mm or min(wall / 2.4, period / 12.0)
    counts = tuple(max(1, ceil(span / period)) for span in stock.size)
    triangles = np.asarray(stock.vertices, dtype=np.float64)[np.asarray(stock.triangles)]
    triangles -= np.asarray(stock.low, dtype=np.float64)
    a, b, c = triangles.transpose(1, 0, 2)
    stock_volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    # Estimate both gyroid sheets inside the part, excluding the meshing halo.
    surface_samples = 6.0 * stock_volume / (period * voxel ** 2)
    triangle_range = int(3.0 * surface_samples), int(8.0 * surface_samples)
    return GyroidPlan(stock, period, wall, voxel, counts, triangle_range)


def _trig(gyroid, coordinates):
    angles = tuple(((values - low) / gyroid.period + phase) * (2.0 * pi)
                   for values, low, phase in zip(coordinates, gyroid.stock.low, _PHASE))
    return tuple((np.sin(angle), np.cos(angle)) for angle in angles)


def _wall_distance(gyroid, trig):
    (sx, cx), (sy, cy), (sz, cz) = trig
    value = sx * cy + sy * cz + sz * cx
    dx = cx * cy - sx * sz
    dy = cy * cz - sx * sy
    dz = cz * cx - sy * sz
    gradient = np.sqrt(dx * dx + dy * dy + dz * dz)
    # The first-order distance gives the control approximately physical units.
    # The gradient floor avoids a singularity away from the dividing surface.
    return (gyroid.period / (2.0 * pi)) * np.abs(value) / np.maximum(gradient, 0.1) - 0.5 * gyroid.wall


def _field_tiles(gyroid, extent, origin):
    stock = gyroid.stock
    voxel = gyroid.voxel
    # For each XZ tile, bound the full Y span of every triangle overlapping the
    # tile's footprint. Include a halo wider than the tetrahedron diagonal.
    # This also preserves separated or reentrant stock spans on the same ray.
    x, y, z = extent
    planes = tuple(ceil((size - 2) / _TILE_SAMPLES) for size in (x, z))
    floor = np.full(planes, np.inf)
    ceiling = np.full(planes, -np.inf)
    triangles = (np.asarray(stock.vertices)[np.asarray(stock.triangles)] - origin) / voxel
    low = triangles.min(axis=1)
    high = triangles.max(axis=1)
    starts = np.floor((low[:, (0, 2)] - 3.0) / _TILE_SAMPLES).astype(int)
    stops = np.floor((high[:, (0, 2)] + 1.0) / _TILE_SAMPLES).astype(int) + 1
    starts = np.maximum(starts, 0)
    stops = np.minimum(stops, planes)
    for start, stop, bottom, top in zip(starts, stops, low[:, 1], high[:, 1]):
        window = tuple(slice(a, b) for a, b in zip(start, stop))
        np.minimum(floor[window], bottom, out=floor[window])
        np.maximum(ceiling[window], top, out=ceiling[window])
    for i, k in zip(*np.nonzero(np.isfinite(floor))):
        bottom = max(1, int(np.floor(floor[i, k])) - 2)
        top = min(y - 1, int(np.ceil(ceiling[i, k])) + 3)
        first_x, first_z = i * _TILE_SAMPLES + 1, k * _TILE_SAMPLES + 1
        yield (slice(first_x, min(x - 1, first_x + _TILE_SAMPLES)),
               slice(bottom, top),
               slice(first_z, min(z - 1, first_z + _TILE_SAMPLES)))


def _raster_edges(field, origin, voxel, beams):
    dimensions = np.asarray(field.shape)
    for a, b, ra, rb in beams:
        start, end = np.asarray(a), np.asarray(b)
        lo = np.maximum(1, np.floor(
            (np.minimum(start - ra, end - rb) - origin) / voxel
        ).astype(np.int64) - 2)
        hi = np.minimum(dimensions - 1, np.ceil(
            (np.maximum(start + ra, end + rb) - origin) / voxel
        ).astype(np.int64) + 3)
        if np.all(hi > lo):
            _rasterize(field, start, end, ra, rb, lo, hi, origin, voxel)


def mesh_gyroid(gyroid, edge_beams=()):
    """Extract a closed wall mesh extending past the stock for exact trimming."""
    voxel = gyroid.voxel
    if voxel > min(gyroid.wall, gyroid.period / 8.0):
        raise ValueError("The gyroid wall is too thin for this voxel size. Decrease Voxel Size or increase Wall Thickness.")
    origin = (np.floor(np.asarray(gyroid.stock.low, dtype=np.float64) / voxel) - 3.0) * voxel
    upper = np.asarray(gyroid.stock.high, dtype=np.float64) + 3.0 * voxel
    extent = tuple(int(ceil((b - a) / voxel)) + 1 for a, b in zip(origin, upper))
    if prod(extent) > _MAX_FIELD_SAMPLES:
        raise VolumeBudgetError(
            f"The gyroid field exceeds {_MAX_FIELD_SAMPLES:,} samples. "
            "Increase Voxel Size or Wall Thickness."
        )

    field = np.full(extent, 2.0 * voxel, dtype=np.float32)
    coordinates = tuple((a + voxel * np.arange(n)).astype(np.float32)
                        for a, n in zip(origin, extent))
    trig = _trig(gyroid, coordinates)
    for region in _field_tiles(gyroid, extent, origin):
        terms = []
        for axis, ((sine, cosine), selection) in enumerate(zip(trig, region)):
            shape = tuple(-1 if index == axis else 1 for index in range(3))
            terms.append((sine[selection].reshape(shape), cosine[selection].reshape(shape)))
        field[region] = _wall_distance(gyroid, terms)
    if edge_beams:
        _raster_edges(field, origin, voxel, edge_beams)

    # Maintain distinct edge vertices even when a sample almost equals the iso-value.
    epsilon = voxel * 0.001
    field[(field >= 0) & (field < epsilon)] = epsilon
    field[(field < 0) & (field > -epsilon)] = -epsilon
    if not (field < 0).any():
        raise ValueError("The gyroid wall is too thin to mesh. Decrease Voxel Size or increase Wall Thickness.")
    return _extract_surface(field, origin, voxel, max_triangles=_MAX_FIELD_TRIANGLES)


def _section_cases(field):
    signs = field < 0.0
    regions = tuple((slice(a, -1 if not a else None), slice(b, -1 if not b else None))
                    for a, b in _CORNERS_2D)
    first = signs[regions[0]]
    mixed = np.logical_or.reduce(tuple(first != signs[region] for region in regions[1:]))
    for row, column in zip(*np.nonzero(mixed)):
        yield int(row), int(column)


def _section_lines(gyroid, axis, offset):
    stock = gyroid.stock
    u, v = (other for other in range(3) if other != axis)
    step = max(min(gyroid.period / 24.0, gyroid.wall * 0.5), max(stock.size) / _PREVIEW_SIDE)
    coordinates = [np.array([offset], dtype=np.float32) for _ in range(3)]
    for other in (u, v):
        coordinates[other] = np.linspace(stock.low[other], stock.high[other],
                                         ceil(stock.size[other] / step) + 1, dtype=np.float32)
    terms = []
    for index, (sine, cosine) in enumerate(_trig(gyroid, coordinates)):
        terms.append((sine[:, None], cosine[:, None]) if index == u else
                     (sine[None, :], cosine[None, :]))
    field = _wall_distance(gyroid, terms)
    for row, column in _section_cases(field):
        crossings = []
        for (i, j), (k, l) in _EDGES_2D:
            a, b = field[row + i, column + j], field[row + k, column + l]
            if (a < 0.0) == (b < 0.0):
                continue
            fraction = float(a / (a - b))
            point = [offset, offset, offset]
            point[u] = coordinates[u][row + i] + fraction * (coordinates[u][row + k] - coordinates[u][row + i])
            point[v] = coordinates[v][column + j] + fraction * (coordinates[v][column + l] - coordinates[v][column + j])
            crossings.append(Vector(point))
        if len(crossings) == 4 and (field[row, column] < 0.0) != (
            field[row:row + 2, column:column + 2].sum() < 0.0
        ):
            crossings = crossings[1:] + crossings[:1]
        yield from zip(crossings[::2], crossings[1::2])


def _clip_preview_line(stock, a, b):
    delta = b - a
    length = delta.length
    if length <= _CLIP_EPS:
        return
    direction = delta / length
    cuts = [0.0]
    offset = _CLIP_EPS
    while offset < length:
        hit, _, _, distance = stock.tree.ray_cast(a + offset * direction, direction, length - offset)
        if hit is None:
            break
        cuts.append(offset + distance)
        offset += distance + _CLIP_EPS
    cuts.append(length)
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo <= _CLIP_EPS:
            continue
        center = a + 0.5 * (lo + hi) * direction
        surface, normal, _, _ = stock.tree.find_nearest(center)
        if surface is not None and (center - surface).dot(normal) <= _CLIP_EPS:
            yield a + lo * direction
            yield a + hi * direction


def preview_gyroid(gyroid):
    """Return line pairs on section planes for a lightweight, clipped preview."""
    stock = gyroid.stock
    return [
        point
        for axis in range(3)
        for section in _PREVIEW_SLICES
        for a, b in _section_lines(gyroid, axis, stock.low[axis] + section * stock.size[axis])
        for point in _clip_preview_line(stock, a, b)
    ]
