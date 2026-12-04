"""Map a rectilinear unit cell into an open or closed curved shell."""

from math import ceil, cos, radians, sin, tau
from statistics import median

from mathutils import Vector
import numpy as np


_AXES = {"X": 0, "Y": 1, "Z": 2}
_EPS_MM = 0.0001


def fit_radial_center(vertices, triangles, axial, transverse):
    """Locate the axis with an area-weighted fit to projected face normals."""
    vertices = np.asarray(vertices, dtype=np.float64)
    a, b, c = vertices[np.asarray(triangles)].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1)
    side = (area > 1e-9) & (np.abs(normals[:, axial]) < 0.25 * area)
    planar_center = ((vertices.min(axis=0) + vertices.max(axis=0)) * 0.5)[list(transverse)]
    if np.count_nonzero(side) < 3:
        return planar_center

    directions = normals[side][:, transverse]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    tangents = np.column_stack((-directions[:, 1], directions[:, 0]))
    points = ((a[side] + b[side] + c[side]) / 3.0)[:, transverse] - planar_center
    rhs = np.einsum("ij,ij->i", tangents, points)
    weights = area[side]
    spread = max(np.ptp(vertices[:, transverse], axis=0))
    robust_width = max(0.01, 0.055 * spread)

    for _ in range(6):
        scale = np.sqrt(weights)
        center, _, rank, _ = np.linalg.lstsq(tangents * scale[:, None], rhs * scale, rcond=1e-5)
        if rank < 2 or np.linalg.norm(center) > 4.0 * spread:
            return planar_center
        residual = (tangents @ center - rhs) / robust_width
        weights = area[side] / (1.0 + residual ** 2)
    return planar_center + center


class RadialGrid:
    """Map normalized thickness between two radial intersections of stock."""

    axis = 0
    angle_axis = 1
    axial_axis = 2
    planar = (angle_axis, axial_axis)
    contour = True
    flow = None
    radial = True
    labels = ("R", "Arc", "Axial")

    def __init__(self, stock, settings):
        self.stock = stock
        self.axial = _AXES[settings.radial_axis]
        self.transverse = tuple(index for index in range(3) if index != self.axial)
        vertices = np.asarray(stock.vertices, dtype=np.float64)
        fit = fit_radial_center(vertices, stock.triangles, self.axial, self.transverse)
        center = fit + np.asarray(settings.radial_offset_mm, dtype=np.float64)
        self.center = Vector((0.0, 0.0, 0.0))
        for index, value in zip(self.transverse, center):
            self.center[index] = float(value)

        relative = vertices[:, self.transverse] - center
        radii = np.linalg.norm(relative, axis=1)
        self.max_radius = float(radii.max()) + 1.0
        self.axial_start = stock.low[self.axial]
        self.axial_span = stock.size[self.axial]
        self.inset = settings.net_diameter_mm * 0.18 if settings.surface_net else 0.0
        self.rays = {}

        angles = np.sort(np.arctan2(relative[:, 1], relative[:, 0]) % tau)
        turns = np.append(angles, angles[0] + tau)
        gaps = np.diff(turns)
        gap_index = int(gaps.argmax())
        gap = float(gaps[gap_index])
        start = float(turns[gap_index + 1] % tau)
        heights = tuple(self.axial_start + self.axial_span * i / 10.0 for i in range(1, 10))

        # Tessellation can leave an angular gap between vertices even on a
        # closed ring. Check through its midpoint before opening a seam.
        gap_middle = float(turns[gap_index]) + gap * 0.5
        self.closed_arc = gap <= radians(12) or any(self._spans(gap_middle, z) for z in heights)
        angular_span = tau if self.closed_arc else tau - gap
        if angular_span <= 1e-8:
            raise ValueError("No radial shell was found. Choose another Cylinder Axis or adjust Center Offset.")
        if self.closed_arc:
            start = 0.0
        sample_sets = [
            self._spans(start + (index + 0.5) * angular_span / 32.0, z)
            for index in range(32) for z in heights
        ]
        samples = [spans[0] for spans in sample_sets if len(spans) == 1]
        if not samples:
            samples = [max(spans, key=lambda span: span[1] - span[0]) for spans in sample_sets if spans]
        if not samples:
            raise ValueError(
                "No inner and outer shell surfaces were found. Choose another Cylinder Axis or adjust Center Offset."
            )

        radial_span = median(outer - inner for inner, outer in samples)
        self.reference_radius = median((inner + outer) * 0.5 for inner, outer in samples)
        arc_length = angular_span * self.reference_radius
        spans = (radial_span, arc_length, self.axial_span)
        pitches = tuple(value or settings.cell_size_mm for value in settings.radial_pitch_mm)
        counts = [max(1, ceil(span / pitch)) for span, pitch in zip(spans, pitches)]
        if self.closed_arc:
            counts[self.angle_axis] = max(4, counts[self.angle_axis])
        self.pitch = tuple(span / count for span, count in zip(spans, counts))
        self.angle_step = angular_span / counts[self.angle_axis]
        if self.closed_arc:
            start += settings.grid_spin
        else:
            phase = settings.grid_spin % self.angle_step
            if min(phase, self.angle_step - phase) > 1e-8:
                start += phase - self.angle_step
                counts[self.angle_axis] += 1
        self.start_angle = start
        self.counts = tuple(counts)

    def _ray(self, angle, z):
        origin = self.center.copy()
        origin[self.axial] = z
        direction = Vector((0.0, 0.0, 0.0))
        direction[self.transverse[0]] = cos(angle)
        direction[self.transverse[1]] = sin(angle)
        return origin, direction

    def _spans(self, angle, z):
        origin, direction = self._ray(angle, z)
        spans = []
        inner = None
        traveled = _EPS_MM
        while traveled < self.max_radius:
            _, normal, _, distance = self.stock.tree.ray_cast(
                origin + direction * traveled, direction, self.max_radius - traveled,
            )
            if distance is None:
                break
            hit = traveled + distance
            sign = normal.dot(direction)
            if sign < -1e-5:
                inner = hit
            elif sign > 1e-5:
                if inner is None:
                    if not spans:
                        # This ray began in material. Radial cells require an inner skin.
                        return ()
                elif hit - inner > 4.0 * _EPS_MM:
                    spans.append((inner, hit))
                inner = None
            traveled = hit + _EPS_MM
        return spans

    def column(self, angle, z):
        """Return one contiguous radial material span, or None at a gap."""
        angle %= tau
        if min(angle, tau - angle) < 1e-9:
            angle = 0.0
        key = (round(angle, 8), round(z, 6))
        if key not in self.rays:
            spans = self._spans(angle, z)
            self.rays[key] = (
                min(spans, key=lambda span: (
                    abs((span[0] + span[1]) * 0.5 - self.reference_radius), span[0] - span[1],
                ))
                if spans else None
            )
        return self.rays[key]

    def map(self, point):
        angle = (self.start_angle + self.angle_step * point[self.angle_axis]) % tau
        z = self.axial_start + self.pitch[self.axial_axis] * point[self.axial_axis]
        # Avoid shooting exactly along a stock cap, where the ray is coplanar.
        nudge = min(0.001, self.axial_span * 1e-5)
        z = max(self.axial_start + nudge, min(z, self.axial_start + self.axial_span - nudge))
        interval = self.column(angle, z)
        if interval is None:
            return None
        inner, outer = interval
        inset = min(self.inset, 0.22 * (outer - inner))
        fraction = point[self.axis] / self.counts[self.axis]
        radius = inner + inset + fraction * (outer - inner - 2.0 * inset)
        origin, direction = self._ray(angle, z)
        return origin + direction * radius

    def trim_end(self, inside, outside, mapped_inside):
        for _ in range(8):
            mid = tuple((a + b) * 0.5 for a, b in zip(inside, outside))
            mapped = self.map(mid)
            if mapped is None:
                outside = mid
            else:
                inside, mapped_inside = mid, mapped
        return mapped_inside
