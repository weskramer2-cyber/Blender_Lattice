"""Ray casting and boundary trimming shared by curved shell grids."""

_EPS_MM = 0.0001


def shell_spans(stock, origin, direction, reach):
    """Return contiguous material intervals for a ray starting outside the stock."""
    spans = []
    inner = None
    traveled = _EPS_MM
    while traveled < reach:
        _, normal, _, distance = stock.tree.ray_cast(
            origin + direction * traveled, direction, reach - traveled,
        )
        if distance is None:
            break
        hit = traveled + distance
        sign = normal.dot(direction)
        if sign < -1e-5:
            inner = hit
        elif sign > 1e-5:
            if inner is None and not spans:
                # The center is in material along this ray, with no inner face.
                return ()
            if inner is not None and hit - inner > 4.0 * _EPS_MM:
                spans.append((inner, hit))
            inner = None
        traveled = hit + _EPS_MM
    return spans


def reference_span(spans, radius):
    """Select the shell nearest the fitted radius if a ray crosses several spans."""
    return min(spans, key=lambda span: (
        abs((span[0] + span[1]) * 0.5 - radius), span[0] - span[1],
    ), default=None)


class RayShellGrid:
    """A fitted grid with one depth column per projected shell direction."""

    axis = 0
    planar = (1, 2)
    contour = True
    flow = None
    ray_projected = True

    def trim_end(self, inside, outside, mapped_inside):
        for _ in range(8):
            midpoint = tuple((a + b) * 0.5 for a, b in zip(inside, outside))
            mapped = self.map(midpoint)
            if mapped is None:
                outside = midpoint
            else:
                inside, mapped_inside = midpoint, mapped
        return mapped_inside
