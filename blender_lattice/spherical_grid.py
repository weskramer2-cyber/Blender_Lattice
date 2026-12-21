"""Project a crown-oriented grid onto both sides of a dome shell."""

from math import cos, hypot, radians, sin
from statistics import median

import numpy as np
from mathutils import Vector

from .cell_domain import FIT, placement_settings, resolve_grid
from .shell_grid import RayShellGrid, reference_span, shell_spans


_AXES = {axis: i for i, axis in enumerate("XYZ")}
_MAX_ANGLE = radians(170)
_SAMPLE_COUNT = 21


def _fit_sphere(vertices, triangles):
    """Fit a center using triangle area and downweighting radius outliers."""
    a, b, c = vertices[np.asarray(triangles)].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mask = areas > 1e-9
    areas = areas[mask]
    points = (a[mask] + b[mask] + c[mask]) / 3.0
    if len(points) < 4:
        raise ValueError("Spherical Depth needs enough curved faces to fit a center.")
    ref = np.average(points, axis=0, weights=areas)
    scale = float(np.ptp(vertices, axis=0).max())
    samples = (points - ref) / scale
    matrix = np.column_stack((2.0 * samples, np.ones(len(samples))))
    rhs = np.einsum("ij,ij->i", samples, samples)
    weights = areas
    for _ in range(5):
        w = np.sqrt(weights)
        fit, _, rank, _ = np.linalg.lstsq(matrix * w[:, None], rhs * w, rcond=1e-6)
        if rank < 4 or np.linalg.norm(fit[:3]) > 4.0:
            raise ValueError("Could not fit a sphere to the stock. Spherical Depth needs a dome-shaped shell.")
        radius = np.linalg.norm(samples - fit[:3], axis=1)
        residual = (radius - np.average(radius, weights=weights)) / 0.055
        weights = areas / (1.0 + residual ** 2)
    return ref + scale * fit[:3], points, areas


def _basis(center, points, areas, pole_axis, spin):
    if pole_axis == "AUTO":
        directions = points - center
        lengths = np.linalg.norm(directions, axis=1)
        mask = lengths > 1e-7
        mean = np.average(directions[mask] / lengths[mask, None], axis=0, weights=areas[mask])
        pole = Vector(mean)
        if pole.length < 0.06:
            raise ValueError("Could not find a crown. Spherical Depth needs a shell with an open side.")
        pole.normalize()
    else:
        pole = Vector((0.0, 0.0, 0.0))
        pole[_AXES[pole_axis[1]]] = 1.0 if pole_axis[0] == "+" else -1.0
    reference = Vector((1.0, 0.0, 0.0)) if abs(pole.x) < 0.92 else Vector((0.0, 1.0, 0.0))
    u = (reference - pole * reference.dot(pole)).normalized()
    v = pole.cross(u)
    return pole, u * cos(spin) + v * sin(spin), v * cos(spin) - u * sin(spin)


def _chart_bounds(relative, pole, u, v):
    planar = relative @ np.asarray((u, v), dtype=np.float64).T
    radial = np.linalg.norm(planar, axis=1)
    angle = np.arctan2(radial, relative @ np.asarray(pole))
    if angle.max() >= _MAX_ANGLE:
        raise ValueError(
            "The shell wraps behind the projection. Set Crown Direction to face away from "
            "the opening, or adjust the sphere center under Grid Placement."
        )
    # Azimuthal equidistant projection. The crown maps to (0, 0), and
    # distance from the crown is measured as an angle along the sphere.
    chart = planar * np.divide(angle, radial, out=np.zeros_like(angle), where=radial > 1e-9)[:, None]
    return chart.min(axis=0), chart.max(axis=0)


class SphericalGrid(RayShellGrid):
    """Map square grid coordinates to spherical directions and fit shell depth."""

    radial = False
    closed_arc = False
    labels = ("R", "U", "V")

    def __init__(self, stock, settings):
        self.stock = stock
        vertices = np.asarray(stock.vertices, dtype=np.float64)
        fit, points, areas = _fit_sphere(vertices, stock.triangles)
        center = fit + np.asarray(settings.spherical_offset_mm, dtype=np.float64)
        self.center = Vector(center)
        self.pole, self.u, self.v = _basis(center, points, areas, settings.spherical_pole, settings.grid_spin)
        relative = vertices - center
        self.reach = float(np.linalg.norm(relative, axis=1).max()) + 1.0
        low, high = _chart_bounds(relative, self.pole, self.u, self.v)
        self.start = tuple(float(value) for value in low)
        angular_span = tuple(float(value) for value in (high - low))
        self.rays = {}
        self.inset = 0.18 * settings.net_diameter_mm if settings.surface_net else 0.0

        cast = [
            self._spans(u, v)
            for u in np.linspace(low[0], high[0], _SAMPLE_COUNT)
            for v in np.linspace(low[1], high[1], _SAMPLE_COUNT)
        ]
        nominal_radius = float(np.median(np.linalg.norm(points - center, axis=1)))
        samples = [spans[0] for spans in cast if len(spans) == 1]
        if not samples:
            samples = [reference_span(spans, nominal_radius) for spans in cast if spans]
        if not samples:
            raise ValueError(
                "No inner and outer dome surfaces were found. Spherical Depth needs a hollow shell "
                "with its projection center in the cavity. Check the Center Offset."
            )

        self.reference_radius = median((inner + outer) * 0.5 for inner, outer in samples)
        spans = (median(outer - inner for inner, outer in samples),
                 *(angle * self.reference_radius for angle in angular_span))
        requested = tuple(pitch or settings.cell_size_mm for pitch in settings.spherical_pitch_mm)
        self.counts, self.pitch = resolve_grid(spans, requested, settings)
        modes, _ = placement_settings(settings)
        self.depth_cells = self.counts[self.axis] if modes[self.axis] == FIT else spans[0] / self.pitch[0]
        self.angle_step = tuple(pitch / self.reference_radius for pitch in self.pitch[1:])

    def direction(self, u, v):
        angle = hypot(u, v)
        if angle < 1e-10:
            return self.pole
        return (self.pole * cos(angle) + (self.u * u + self.v * v) * (sin(angle) / angle)).normalized()

    def _spans(self, u, v):
        if hypot(u, v) >= _MAX_ANGLE:
            return ()
        return shell_spans(self.stock, self.center, self.direction(u, v), self.reach)

    def column(self, u, v):
        key = (round(u, 9), round(v, 9))
        if key not in self.rays:
            self.rays[key] = reference_span(self._spans(*key), self.reference_radius)
        return self.rays[key]

    def map(self, point):
        u, v = (start + step * value
                for start, step, value in zip(self.start, self.angle_step, point[1:]))
        interval = self.column(u, v)
        if interval is None:
            return None
        inner, outer = interval
        inset = min(self.inset, 0.22 * (outer - inner))
        fraction = point[self.axis] / self.depth_cells
        radius = inner + inset + fraction * (outer - inner - 2.0 * inset)
        return self.center + self.direction(u, v) * radius
