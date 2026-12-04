"""Rasterize variable-radius struts and extract their shared volume boundary."""

from itertools import permutations, product
from math import ceil, isfinite, prod, sqrt

import numpy as np


_MAX_SAMPLES = 16_000_000
_MAX_TRIANGLES = 3_000_000
_RASTER_BATCH = 500_000
_CORNERS = tuple(product((0, 1), repeat=3))
# Every cube uses the same body diagonal and the same split on shared faces.
_TETRAHEDRA = tuple((0, first, first | second, 7) for first, second, _ in permutations((4, 2, 1)))


class VolumeBudgetError(ValueError):
    """The dense meshing path exceeded its working grid or face limit."""


def _tetrahedron_cases(tetrahedron):
    corners = np.asarray(_CORNERS)
    cases = {}
    for case in range(1, 15):
        inside = [corner for index, corner in enumerate(tetrahedron) if case & (1 << index)]
        outside = [corner for corner in tetrahedron if corner not in inside]
        outward = corners[outside].mean(axis=0) - corners[inside].mean(axis=0)
        if len(inside) == 2:
            a, b = inside
            c, d = outside
            triangles = [[(a, c), (a, d), (b, d)], [(a, c), (b, d), (b, c)]]
        else:
            triangles = [[(a, b) for a, b in product(inside, outside)]]
        for triangle in triangles:
            p, q, r = ((corners[a] + corners[b]) * 0.5 for a, b in triangle)
            if np.dot(np.cross(q - p, r - p), outward) < 0:
                triangle.reverse()
        cases[case] = np.sort(np.asarray(triangles), axis=-1)

    return cases


_CASES = tuple(_tetrahedron_cases(tetrahedron) for tetrahedron in _TETRAHEDRA)


def _distance(x, y, z, axis, length, radius, slope):
    if axis is None:
        return np.sqrt(x * x + y * y + z * z) - radius

    projection = x * axis[0] + y * axis[1] + z * axis[2]
    if slope:
        radial = np.sqrt(
            (x - axis[0] * projection) ** 2
            + (y - axis[1] * projection) ** 2
            + (z - axis[2] * projection) ** 2
        )
        projection += radial * (slope / sqrt(1 - slope * slope))
    position = np.clip(projection, 0, length)
    nearest = np.sqrt(
        (x - axis[0] * position) ** 2
        + (y - axis[1] * position) ** 2
        + (z - axis[2] * position) ** 2
    )
    return nearest - (radius + slope * position)


def _rasterize(field, start, end, radius_start, radius_end, low, high, origin, voxel):
    segment = end - start
    length = float(np.linalg.norm(segment))
    slope = (radius_end - radius_start) / length if length else 0.0
    if length == 0 or abs(slope) >= 1:
        # When the radius changes faster than center displacement, the larger
        # endpoint sphere contains the whole tapered beam.
        if radius_end > radius_start:
            start = end
            radius_start = radius_end
        axis = None
        slope = 0.0
    else:
        axis = (segment / length).astype(np.float32)

    columns = max(1, (high[1] - low[1]) * (high[2] - low[2]))
    rows = max(1, _RASTER_BATCH // columns)
    for first in range(low[0], high[0], rows):
        last = min(first + rows, high[0])
        region = np.s_[first:last, low[1]:high[1], low[2]:high[2]]
        coordinates = tuple(
            (origin[index] - start[index] + voxel * grid).astype(np.float32)
            for index, grid in enumerate(np.ogrid[region])
        )
        distance = _distance(*coordinates, axis, length, radius_start, slope)
        np.minimum(field[region], distance, out=field[region])


def _mixed_cubes(field):
    inside = field < 0
    shape = tuple(size - 1 for size in field.shape)
    first = inside[:-1, :-1, :-1]
    mixed = np.zeros(shape, dtype=bool)
    for corner in _CORNERS[1:]:
        region = tuple(slice(offset, offset + size) for offset, size in zip(corner, shape))
        mixed |= first != inside[region]
    coordinates = np.nonzero(mixed)
    return np.ravel_multi_index(coordinates, field.shape)


def _triangle_keys(field, voxels):
    steps = np.asarray((field.shape[1] * field.shape[2], field.shape[2], 1), dtype=np.int64)
    offsets = np.asarray(_CORNERS) @ steps
    bits = (field.ravel()[voxels[:, None] + offsets] < 0).astype(np.uint8)
    anchors = voxels.astype(np.int64, copy=False) * (field.size + 1)
    chunks = []
    count = 0

    for tetrahedron, cases in zip(_TETRAHEDRA, _CASES):
        a, b, c, d = tetrahedron
        masks = bits[:, a] | (bits[:, b] << 1) | (bits[:, c] << 2) | (bits[:, d] << 3)
        for mask, triangles in cases.items():
            selected = anchors[masks == mask]
            if not selected.size:
                continue
            count += selected.size * len(triangles)
            if count > _MAX_TRIANGLES:
                raise VolumeBudgetError(
                    f"The volume surface exceeds {_MAX_TRIANGLES:,} triangles. Increase voxel size."
                )
            endpoints = offsets[triangles]
            keys = endpoints[..., 0] * field.size + endpoints[..., 1]
            chunks.append((selected[:, None, None] + keys).reshape(-1, 3))

    return np.concatenate(chunks) if chunks else np.empty((0, 3), dtype=np.int64)


def _extract_surface(field, origin, voxel):
    triangles = _triangle_keys(field, _mixed_cubes(field))
    if not triangles.size:
        raise ValueError("The raster contains no beam surfaces. Decrease voxel size or increase beam diameter.")

    keys, faces = np.unique(triangles.ravel(), return_inverse=True)
    first, second = np.divmod(keys, field.size)
    samples = field.ravel()
    start_value = samples[first].astype(np.float64)
    end_value = samples[second].astype(np.float64)
    fraction = start_value / (start_value - end_value)
    start = np.column_stack(np.unravel_index(first, field.shape))
    end = np.column_stack(np.unravel_index(second, field.shape))
    vertices = origin + (start + (end - start) * fraction[:, None]) * voxel
    return vertices, faces.reshape(-1, 3)


def _beam_arrays(beams, voxel):
    if not isfinite(voxel) or voxel <= 0:
        raise ValueError("Voxel size must be positive.")

    beams = [(tuple(a), tuple(b), ra, rb) for a, b, ra, rb in beams]
    if not beams:
        raise ValueError("No beams remain to mesh.")
    start = np.asarray([beam[0] for beam in beams], dtype=np.float64)
    end = np.asarray([beam[1] for beam in beams], dtype=np.float64)
    radius = np.asarray([(beam[2], beam[3]) for beam in beams], dtype=np.float64)
    if start.shape != (len(beams), 3) or end.shape != start.shape:
        raise ValueError("Every beam endpoint must have three coordinates.")
    if not (np.isfinite(start).all() and np.isfinite(end).all() and np.isfinite(radius).all()):
        raise ValueError("Beam coordinates and radii must be finite.")
    if (radius <= 0).any():
        raise ValueError("Every beam radius must be positive.")

    return start, end, radius


def _sample_bounds(start, end, radius, voxel):
    band = voxel * 2
    low = np.minimum(start - radius[:, :1], end - radius[:, 1:]) - band
    high = np.maximum(start + radius[:, :1], end + radius[:, 1:]) + band
    origin = np.floor(low.min(axis=0) / voxel) * voxel
    extent = np.ceil((high.max(axis=0) - origin) / voxel) + 1
    return low, high, origin, extent


def _raster_field(start, end, radius, voxel, max_samples):
    low, high, origin, extent = _sample_bounds(start, end, radius, voxel)
    if not np.isfinite(extent).all() or (extent > max_samples).any() or prod(extent) > max_samples:
        raise VolumeBudgetError(f"The volume grid exceeds {max_samples:,} samples. Increase voxel size.")

    shape = tuple(int(size) for size in extent)
    field = np.full(shape, 2 * voxel, dtype=np.float32)
    first = np.maximum(0, np.floor((low - origin) / voxel).astype(np.int64))
    last = np.minimum(shape, np.ceil((high - origin) / voxel).astype(np.int64) + 1)
    for a, b, (ra, rb), lo, hi in zip(start, end, radius, first, last):
        _rasterize(field, a, b, ra, rb, lo, hi, origin, voxel)

    return field, origin


def mesh_from_beams(beams, voxel):
    """Build the triangulated union of tapered beam sweeps."""
    start, end, radius = _beam_arrays(beams, voxel)
    field, origin = _raster_field(start, end, radius, voxel, _MAX_SAMPLES)
    # Keep intersections away from grid vertices so separate edge keys cannot
    # produce coincident vertices or numerically collapsed triangles.
    epsilon = voxel * 0.001
    field[(field >= 0) & (field < epsilon)] = epsilon
    field[(field < 0) & (field > -epsilon)] = -epsilon
    return _extract_surface(field, origin, voxel)


def preview_voxels(beams, voxel):
    """Sample the beam volume without triangulating or applying the final Boolean."""
    max_grid = 8_000_000
    max_points = 100_000
    start, end, radius = _beam_arrays(beams, voxel)
    while True:
        _, _, _, shape = _sample_bounds(start, end, radius, voxel)
        if not np.isfinite(shape).all():
            raise ValueError("The preview volume dimensions exceed the supported range.")
        samples = prod(shape)
        if samples <= max_grid:
            break
        voxel *= max(1.05, (samples / max_grid) ** (1 / 3))
    field, origin = _raster_field(start, end, radius, voxel, max_grid)
    occupied = np.flatnonzero(field.ravel() < 0.0)
    stride = max(1, ceil(len(occupied) / max_points))
    indices = np.column_stack(np.unravel_index(occupied[::stride], field.shape))
    return origin + indices * voxel, voxel, stride > 1
