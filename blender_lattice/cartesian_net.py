"""Drape the footprint of a straight lattice onto its visible front and back."""

from math import ceil


_RAY_EPSILON = 0.0001
_BOUNDARY_REFINEMENT = 6


def projection_step(grid, radius):
    """Spacing between front/back projection samples, in stock millimeters."""
    planar_pitch = min(grid.pitch[axis] for axis in grid.planar)
    return min(planar_pitch / 6.0, max(1.0, 1.5 * radius))


def _planar_key(point, planar):
    return tuple(round(point[axis], 5) for axis in planar)


def _crossings(stock, start, end):
    delta = end - start
    length = delta.length
    direction = delta / length
    offset = _RAY_EPSILON
    while offset < length - _RAY_EPSILON:
        hit, _, _, distance = stock.tree.ray_cast(start + direction * offset, direction, length - offset)
        if hit is None:
            break
        yield hit
        offset += distance + _RAY_EPSILON


def _footprints(stock, grid, beams):
    paths = {}
    for start, end, *_ in beams:
        a, b = sorted((_planar_key(start, grid.planar), _planar_key(end, grid.planar)))
        if a == b:
            continue
        anchors = paths.setdefault((a, b), set())
        # Project the precise stock intersections as shared attachment points,
        # including terminations along sloping or diagonal interior beams.
        axis = max(range(2), key=lambda index: abs(b[index] - a[index]))
        span = b[axis] - a[axis]
        for hit in _crossings(stock, start, end):
            fraction = (hit[grid.planar[axis]] - a[axis]) / span
            if 1e-6 < fraction < 1.0 - 1e-6:
                anchors.add(round(fraction, 6))
    return paths


class _Projection:
    def __init__(self, stock, grid, radius):
        self.stock = stock
        self.axis = grid.axis
        self.planar = grid.planar
        self.directions = (grid.direction, -grid.direction)
        self.origins = (stock.low[self.axis] - 1.0, stock.high[self.axis] + 1.0)
        self.ray_length = stock.size[self.axis] + 2.0
        self.inset = 0.36 * radius
        self.depth_tolerance = max(2.0 * _RAY_EPSILON, 0.25 * radius)
        self.cache = {}

    def at(self, coordinate, side):
        key = (coordinate, side)
        if key not in self.cache:
            self.cache[key] = self._cast(coordinate, side)
        return self.cache[key]

    def _cast(self, coordinate, side):
        direction = self.directions[side]
        origin = direction.copy()
        origin[self.axis] = self.origins[side]
        for axis, value in zip(self.planar, coordinate):
            origin[axis] = value
        hit, normal, _, _ = self.stock.tree.ray_cast(origin, direction, self.ray_length)
        if hit is None or normal.dot(direction) >= -1e-6:
            return None

        # Keep net centers inside the first contiguous span, including at thin
        # rims and on stock with separated solid spans along the depth axis.
        start = hit + direction * _RAY_EPSILON
        _, _, face, distance = self.stock.tree.ray_cast(start, direction, 4.0 * self.inset)
        inset = self.inset if face is None else min(self.inset, 0.22 * (distance + _RAY_EPSILON))
        return hit + direction * inset if inset > _RAY_EPSILON else None

    def _inside_chord(self, start, end):
        delta = end - start
        length = delta.length
        if length <= _RAY_EPSILON:
            return False
        _, _, face, _ = self.stock.tree.ray_cast(start, delta / length, length)
        return face is None

    def drape(self, a, b, side, depth=_BOUNDARY_REFINEMENT):
        mid = tuple(round((u + v) * 0.5, 5) for u, v in zip(a, b))
        start, center, end = (self.at(coordinate, side) for coordinate in (a, mid, b))
        if start is not None and center is not None and end is not None:
            error = abs(center[self.axis] - (start[self.axis] + end[self.axis]) * 0.5)
            if error <= self.depth_tolerance and self._inside_chord(start, end):
                yield start, end
                return
        if depth and a != mid != b and any(p is not None for p in (start, center, end)):
            yield from self.drape(a, mid, side, depth - 1)
            yield from self.drape(mid, b, side, depth - 1)


def projected_net_paths(stock, grid, beams, radius):
    """Yield stock-space net chords on the two sides along the chosen depth axis."""
    project = _Projection(stock, grid, radius)
    step = projection_step(grid, radius)
    for (a, b), anchors in _footprints(stock, grid, beams).items():
        span = tuple(v - u for u, v in zip(a, b))
        steps = max(1, ceil(sum(d * d for d in span) ** 0.5 / step))
        fractions = sorted(anchors.union(i / steps for i in range(steps + 1)))
        coords = [tuple(round(u + d * t, 5) for u, d in zip(a, span)) for t in fractions]
        for start, end in zip(coords, coords[1:]):
            if start != end:
                for side in (0, 1):
                    yield from project.drape(start, end, side)
