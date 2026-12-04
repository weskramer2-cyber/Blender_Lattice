"""Map a unit-cell grid into a cylinder in stock millimeter coordinates."""

from math import ceil, cos, floor, hypot, isfinite, prod, sin, sqrt, tau

from mathutils import Matrix, Vector


_AXIS = {"X": 0, "Y": 1, "Z": 2}
_CELL_LIMIT = 12_000


class CylindricalGrid:
    """Use radial, circumferential, and axial coordinates in the graph."""

    contour = False
    labels = ("R", "Theta", "Axial")

    def __init__(self, stock, settings, *, pitches=None, offset=None, rotation=None):
        # Each pitch targets a physical length. The angular pitch is measured at
        # the outer cylinder radius, where the circumferential cells are widest.
        if pitches is None:
            pitches = (settings.cell_size_mm,) * 3
        if len(pitches) != 3 or not all(isfinite(pitch) and pitch > 0 for pitch in pitches):
            raise ValueError("Cylindrical grid pitches must be positive.")

        axis = getattr(settings, 'cylinder_axis', getattr(settings, 'depth_axis', 'Z'))
        self.axis = _AXIS[axis]
        u, v = self.planar = ((self.axis + 1) % 3, (self.axis + 2) % 3)
        self.rotation = Matrix.Identity(3) if rotation is None else rotation.to_3x3()
        translation = Vector((0.0, 0.0, 0.0) if offset is None else offset)
        self.origin = (stock.low + stock.high) * 0.5 + translation
        to_grid = self.rotation.transposed()
        radial_limit_squared = 0.0
        axial_low = float("inf")
        axial_high = float("-inf")
        for vertex in stock.vertices:
            local = to_grid @ (vertex - self.origin)
            radial_limit_squared = max(radial_limit_squared, local[u]**2 + local[v]**2)
            axial_low = min(axial_low, local[self.axis])
            axial_high = max(axial_high, local[self.axis])

        radial_limit = sqrt(radial_limit_squared)
        axial_span = axial_high - axial_low
        if radial_limit <= 0 or axial_span <= 0:
            raise ValueError("The stock must have radial and axial extent for a cylindrical grid.")

        circumference = tau * radial_limit
        radial_count = max(1, ceil(radial_limit / pitches[0]))
        angular_count = max(3, ceil(circumference / pitches[1]))
        nominal_axial = max(1, ceil(axial_span / pitches[2]))
        self.radial_step = radial_limit / radial_count
        self.angular_step = tau / angular_count
        self.axial_step = axial_span / nominal_axial

        # Phase the axial layers against the unshifted stock frame. Expand to
        # the next layer on either side when a translation shifts the layers.
        shift = (to_grid @ translation)[self.axis]
        axial_anchor = axial_low + shift
        phase = shift / self.axial_step
        first = floor(-phase + 1e-7)
        last = ceil(nominal_axial - phase - 1e-7)
        self.axial_origin = axial_anchor + first * self.axial_step
        axial_count = last - first
        self.counts = (radial_count, angular_count, axial_count)
        self.spans = (radial_limit, circumference, self.axial_step * axial_count)
        if prod(self.counts) > _CELL_LIMIT:
            raise ValueError("The cylindrical grid exceeds 12,000 cells. Increase the grid pitch.")

    def map(self, point):
        """Return the stock-frame point for a graph-space point."""
        radial, angular, axial = point
        radius = radial * self.radial_step
        # Wrap at the integer cell count before computing trig, so the seam's
        # coordinates match bit for bit at both ends of the graph.
        angle = (angular % self.counts[1]) * self.angular_step
        local = Vector((0.0, 0.0, 0.0))
        u, v = self.planar
        local[u] = radius * cos(angle)
        local[v] = radius * sin(angle)
        local[self.axis] = self.axial_origin + axial * self.axial_step
        return self.origin + self.rotation @ local

    def path_key(self, start, end):
        """Identify geometrically identical periodic paths before sampling."""
        if start[0] == end[0] == 0 or start[1] == end[1] == self.counts[1]:
            start = (start[0], 0.0, start[2])
            end = (end[0], 0.0, end[2])
        return tuple(sorted((start, end)))

    def subdivisions(self, start, end, error_mm):
        """Return a chord count that bounds the cylindrical curve error."""
        angle_change = abs(end[1] - start[1]) * self.angular_step
        if not angle_change:
            return 1
        outer_radius = max(start[0], end[0]) * self.radial_step
        radial_change = abs(end[0] - start[0]) * self.radial_step
        # For r and theta both linear, the radial and tangential parts of the
        # second derivative are bounded by r*theta'^2 and 2*r'*theta'.
        acceleration = hypot(
            outer_radius * angle_change**2,
            2 * radial_change * angle_change,
        )
        return max(1, ceil(sqrt(acceleration / (8 * error_mm))))
