"""Sample periodic sheets in millimeter coordinates and extract their wall volume."""

from dataclasses import dataclass
from math import ceil, prod
from types import SimpleNamespace

import numpy as np
from mathutils import Vector

from .cell_domain import (
    FIXED_PITCH, FULL_CROP, crop_box, fitted_crop_axes, orientation, placement_settings, resolve_grid,
)
from .surface_fields import (
    broadcast_axes, cell_angles, cell_coordinates, center_value, crop_field,
    half_wall, honeycomb_distance, physical_gradient, repeat_factors,
)
from .volume import VolumeBudgetError, _extract_surface, _rasterize


_MAX_FIELD_SAMPLES = 30_000_000
_MAX_FIELD_TRIANGLES = 5_500_000
_TILE_SAMPLES = 4
_THIN_WALL_FRACTION = 0.12



@dataclass
class GyroidPlan:
    stock: object
    period: float
    wall: float
    voxel: float
    counts: tuple
    triangle_range: tuple
    thin_wall: bool
    automatic_sampling: bool
    cell: str = "GYROID"
    schwartz_weights: tuple = (1.0, 1.0)
    pitch: tuple = (1.0, 1.0, 1.0)
    axis_periods: tuple = (1.0, 1.0, 1.0)
    axes: tuple = (1, 2, 3)
    crop: tuple = FULL_CROP
    fitted_crop: tuple = (False, False, False)


def sheet_repeats(settings):
    axes = orientation(settings)
    factors = repeat_factors(settings.cell)
    factors = tuple(factors[abs(axis) - 1] for axis in axes)
    natural = tuple(settings.tpms_period_mm * factor for factor in factors)
    return axes, factors, natural


def prepare_gyroid(stock, settings):
    """Plan a sheet gyroid independently of beam layout and grid settings."""
    axes, factors, natural = sheet_repeats(settings)
    modes, _ = placement_settings(settings)
    requested = tuple((value or spacing) if mode == FIXED_PITCH else spacing
                      for value, spacing, mode in zip(
                          getattr(settings, "grid_pitch_mm", (0.0, 0.0, 0.0)), natural, modes))
    counts, pitch = resolve_grid(stock.size, requested, settings, fitted=False)
    axis_periods = tuple(value / factor for value, factor in zip(pitch, factors))
    period = min(axis_periods)
    window = crop_box(settings)
    wall = settings.tpms_wall_mm
    cell = settings.cell
    thin_wall = (cell != "HONEYCOMB" and window == FULL_CROP
                 and wall <= _THIN_WALL_FRACTION * period)
    samples = 8.0 if cell == "GYROID" else 12.0
    auto_step = period / samples if thin_wall else min(wall / 2.4, period / 12.0)
    voxel = settings.voxel_size_mm or auto_step
    triangles = np.asarray(stock.vertices, dtype=np.float64)[np.asarray(stock.triangles)]
    triangles -= np.asarray(stock.low, dtype=np.float64)
    a, b, c = triangles.transpose(1, 0, 2)
    stock_volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    # Estimate both gyroid sheets inside the part, excluding the meshing halo.
    surface_samples = 6.0 * stock_volume / (period * voxel ** 2)
    low, high = (4.0, 11.0) if thin_wall else (3.0, 8.0)
    triangle_range = int(low * surface_samples), int(high * surface_samples)
    return GyroidPlan(
        stock, period, wall, voxel, counts, triangle_range, thin_wall,
        automatic_sampling=settings.voxel_size_mm == 0.0,
        cell=cell,
        schwartz_weights=tuple(settings.schwartz_weights) if cell == "SCHWARTZ" else (1.0, 1.0),
        pitch=pitch, axis_periods=axis_periods, axes=axes, crop=window,
        fitted_crop=fitted_crop_axes(settings, window),
    )


def _wall_distance(plan, coordinates):
    if plan.cell == "HONEYCOMB":
        return honeycomb_distance(plan, *coordinates)
    value = center_value(plan, *coordinates)
    dx, dy, dz = physical_gradient(plan, coordinates)
    magnitude = np.sqrt(dx * dx + dy * dy + dz * dz)
    # The first-order distance keeps the wall control in physical units.
    return np.abs(value) / np.maximum(magnitude, 0.2 * np.pi / plan.period) - half_wall(plan, coordinates)


def sample_sheet_field(plan, coordinates, *, preview=False):
    local = cell_coordinates(plan, broadcast_axes(coordinates))
    phases = cell_angles(plan, local)
    if not preview or plan.crop != FULL_CROP:
        wall = _wall_distance(plan, phases)
        return np.maximum(wall, crop_field(plan, local))
    if plan.cell == "HONEYCOMB":
        return honeycomb_distance(plan, *phases, preview=True).copy()
    return center_value(plan, *phases)


def sample_sheet_cell(settings):
    """Low-resolution surface of exactly one full repeat in the grid frame."""
    axes, factors, pitch = sheet_repeats(settings)
    window = crop_box(settings)
    plan = SimpleNamespace(
        stock=SimpleNamespace(low=(0.0, 0.0, 0.0)), cell=settings.cell,
        axes=axes, pitch=pitch, axis_periods=tuple(p/f for p, f in zip(pitch, factors)),
        period=settings.tpms_period_mm, wall=settings.tpms_wall_mm, crop=window,
        schwartz_weights=settings.schwartz_weights,
        fitted_crop=fitted_crop_axes(settings, window),
    )
    step = 1.0 / 28.0
    # Use the limits just inside the displayed tile at a fitted repeat seam.
    margin = 1e-6 if any(plan.fitted_crop) else 0.0
    sample = np.linspace(margin, 1.0 - margin, 29, dtype=np.float32)
    field = sample_sheet_field(plan, tuple(sample * p for p in pitch), preview=True)
    if field.min() >= 0.0 or field.max() < 0.0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    epsilon = 1e-5
    field = np.where(abs(field) < epsilon, np.copysign(epsilon, field), field)
    return _extract_surface(field, np.zeros(3), step)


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
        raise ValueError("The lattice wall is too thin for this voxel size. Decrease Sampling Step or increase Wall Thickness.")
    origin = (np.floor(np.asarray(gyroid.stock.low, dtype=np.float64) / voxel) - 3.0) * voxel
    upper = np.asarray(gyroid.stock.high, dtype=np.float64) + 3.0 * voxel
    extent = tuple(int(ceil((b - a) / voxel)) + 1 for a, b in zip(origin, upper))
    if prod(extent) > _MAX_FIELD_SAMPLES:
        raise VolumeBudgetError(
            f"The surface field exceeds {_MAX_FIELD_SAMPLES:,} samples. "
            "Increase Sampling Step or Wall Thickness."
        )

    field = np.full(extent, 2.0 * voxel, dtype=np.float32)
    coordinates = tuple((a + voxel * np.arange(n)).astype(np.float32)
                        for a, n in zip(origin, extent))
    for region in _field_tiles(gyroid, extent, origin):
        field[region] = sample_sheet_field(gyroid, tuple(
            axis[selection] for axis, selection in zip(coordinates, region)))
    if edge_beams:
        _raster_edges(field, origin, voxel, edge_beams)

    # Maintain distinct edge vertices even when a sample almost equals the iso-value.
    epsilon = voxel * 0.001
    field[(field >= 0) & (field < epsilon)] = epsilon
    field[(field < 0) & (field > -epsilon)] = -epsilon
    if not (field < 0).any():
        raise ValueError("The lattice wall is too thin to mesh. Decrease Sampling Step or increase Wall Thickness.")
    return _extract_surface(field, origin, voxel, max_triangles=_MAX_FIELD_TRIANGLES)
