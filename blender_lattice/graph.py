"""Shared-node beam graphs in unit-cell coordinates."""

from itertools import combinations, product


# Integer half-cell coordinates make shared corners and face centers exact.
_CORNERS = tuple(product((0, 2), repeat=3))
_FACE_CENTERS = tuple(point for point in product((0, 1, 2), repeat=3) if point.count(1) == 2)
_CELL_EDGES = {
    "CUBIC": tuple(
        (a, b) for a, b in combinations(_CORNERS, 2)
        if sum(abs(u - v) for u, v in zip(a, b)) == 2
    ),
    "BCC": tuple((corner, (1, 1, 1)) for corner in _CORNERS),
    "OCTET": tuple(
        (a, b) for a, b in combinations(_CORNERS + _FACE_CENTERS, 2)
        if sum((u - v) ** 2 for u, v in zip(a, b)) == 2
    ),
}
_SQUARE = (
    ((0, 0), (2, 0)),
    ((2, 0), (2, 2)),
    ((2, 2), (0, 2)),
    ((0, 2), (0, 0)),
)
_OCTET_SURFACE = _SQUARE + tuple((corner, (1, 1)) for corner in product((0, 2), repeat=2))


def _indexed_graph(segments):
    """Index each point and undirected edge once, keeping encounter order."""
    indices = {}
    edges = {}

    for start, end in segments:
        a = indices.setdefault(start, len(indices))
        b = indices.setdefault(end, len(indices))
        edges[min(a, b), max(a, b)] = None

    points = [tuple(value * 0.5 for value in point) for point in indices]
    return points, list(edges)


def _lattice_segments(cell, counts):
    cell_edges = _CELL_EDGES[cell]
    for i, j, k in product(*(range(count) for count in counts)):
        offset_x, offset_y, offset_z = 2 * i, 2 * j, 2 * k
        for start, end in cell_edges:
            yield (
                (start[0] + offset_x, start[1] + offset_y, start[2] + offset_z),
                (end[0] + offset_x, end[1] + offset_y, end[2] + offset_z),
            )


def iter_lattice(cell, counts):
    """Return (points, edges) for a tiled CUBIC, BCC, or OCTET unit cell.

    Each coordinate ranges from zero to the respective cell count. Edges are
    pairs of indices into points. All three cell counts must be positive.
    """
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError("The lattice needs a positive cell count on each axis.")
    return _indexed_graph(_lattice_segments(cell, counts))


def _surface_segments(cell, counts, depth_axis):
    u, v = (axis for axis in range(3) if axis != depth_axis)
    face_edges = _OCTET_SURFACE if cell == "OCTET" else _SQUARE

    for depth, i, j in product((0, 2 * counts[depth_axis]), range(counts[u]), range(counts[v])):
        for start, end in face_edges:
            a = [0, 0, 0]
            b = [0, 0, 0]
            a[depth_axis] = b[depth_axis] = depth
            a[u], a[v] = 2 * i + start[0], 2 * j + start[1]
            b[u], b[v] = 2 * i + end[0], 2 * j + end[1]
            yield tuple(a), tuple(b)


def iter_surface_net(cell, counts, depth_axis):
    """Return a two-sided net sharing the depth boundary nodes of the cell.

    The net follows cell borders and includes face-center connections for the
    octet cell. The caller maps the two depth planes onto the source surfaces.
    """
    if cell not in _CELL_EDGES:
        raise ValueError(f"Unknown lattice unit cell: {cell}")
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError("The lattice needs a positive cell count on each axis.")
    if depth_axis not in (0, 1, 2):
        raise ValueError("The depth axis must be 0 (X), 1 (Y), or 2 (Z).")
    return _indexed_graph(_surface_segments(cell, counts, depth_axis))
