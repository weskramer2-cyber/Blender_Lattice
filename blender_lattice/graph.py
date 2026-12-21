"""Shared-node beam graphs in unit-cell coordinates."""

from itertools import combinations, permutations, product

from .cell_domain import (
    FULL_CROP, IDENTITY, clip_segment, crop_box, fit_cropped_point, fitted_crop_axes, orient, orientation,
)
from .library_beams import LIBRARY_BEAM_EDGES, beam_edges


# Cell templates use quarter-cell coordinates. Sampled curves are snapped to a
# dyadic fraction before tiling so adjacent repeats share exactly equal nodes.
_SNAP = 2 ** 18
_CORNERS = tuple(product((0, 4), repeat=3))
_FACE_CENTERS = tuple(point for point in product((0, 2, 4), repeat=3) if point.count(2) == 2)

# A centered truncated octahedron shares its square faces with adjacent
# repeats. The gaps between eight repeats form the corner-centered cells.
_KELVIN_VERTICES = tuple(
    point for near, far in product((1, 3), (0, 4)) for point in permutations((2, near, far))
)
_KELVIN_EDGES = tuple(
    (a, b) for a, b in combinations(_KELVIN_VERTICES, 2)
    if sum((u - v) ** 2 for u, v in zip(a, b)) == 2
)

_CELL_EDGES = {
    "CUBIC": tuple(
        (a, b) for a, b in combinations(_CORNERS, 2)
        if sum(abs(u - v) for u, v in zip(a, b)) == 4
    ),
    "BCC": tuple((corner, (2, 2, 2)) for corner in _CORNERS),
    "OCTET": tuple(
        (a, b) for a, b in combinations(_CORNERS + _FACE_CENTERS, 2)
        if sum((u - v) ** 2 for u, v in zip(a, b)) == 8
    ),
    "KELVIN": _KELVIN_EDGES,
}
_CELL_EDGES["SQUARE_CELL"] = _CELL_EDGES["CUBIC"]
_CELL_EDGES["PYRAMID"] = _CELL_EDGES["BCC"]
_SQUARE = (
    ((0, 0), (4, 0)),
    ((4, 0), (4, 4)),
    ((4, 4), (0, 4)),
    ((0, 4), (0, 0)),
)
_SURFACE_EDGES = {
    "OCTET": _SQUARE + tuple((corner, (2, 2)) for corner in product((0, 4), repeat=2)),
    # Cubic symmetry gives the same square face on each of the six sides.
    "KELVIN": tuple((a[1:], b[1:]) for a, b in _KELVIN_EDGES if a[0] == b[0] == 0),
}


def _indexed_graph(segments):
    """Index each point and undirected edge once, keeping encounter order."""
    indices = {}
    edges = {}

    for start, end in segments:
        a = indices.setdefault(start, len(indices))
        b = indices.setdefault(end, len(indices))
        edges[min(a, b), max(a, b)] = None

    points = [tuple(value * 0.25 for value in point) for point in indices]
    return points, list(edges)


def _cell_edges(cell, settings=None):
    if cell in _CELL_EDGES:
        return _CELL_EDGES[cell]
    return tuple(
        tuple(tuple(round(value * _SNAP) / _SNAP for value in point) for point in edge)
        for edge in beam_edges(cell, settings)
    )


def cell_complexity(cell):
    """Return a preview work estimate without constructing a tiled graph."""
    legacy = {
        "CUBIC": (4, 2), "BCC": (9, 4), "OCTET": (24, 8), "KELVIN": (36, 20),
        "SQUARE_CELL": (4, 2), "PYRAMID": (9, 4),
    }
    if cell in legacy:
        return legacy[cell]
    edges = LIBRARY_BEAM_EDGES[cell]
    return len(edges), len(edges)


def cell_segments(cell, settings=None, *, edited=True):
    """Return edge coordinates within one cell in the grid's oriented frame."""
    axes = orientation(settings)
    crop = crop_box(settings) if edited else FULL_CROP
    fitted = fitted_crop_axes(settings, crop)
    stretch = any(fitted)
    for a, b in _cell_edges(cell, settings):
        segment = (tuple(c / 4 for c in a), tuple(c / 4 for c in b))
        if crop != FULL_CROP:
            segment = clip_segment(*segment, crop)
        if segment is not None:
            if stretch:
                segment = tuple(fit_cropped_point(point, crop, fitted) for point in segment)
            yield tuple(orient(point, axes) for point in segment)


def _lattice_segments(cell, counts, settings):
    if orientation(settings) == IDENTITY and crop_box(settings) == FULL_CROP:
        cell_edges = _cell_edges(cell, settings)
    else:
        cell_edges = tuple(tuple(tuple(value * 4 for value in p) for p in edge)
                           for edge in cell_segments(cell, settings))
    for i, j, k in product(*(range(count) for count in counts)):
        offset_x, offset_y, offset_z = 4 * i, 4 * j, 4 * k
        for start, end in cell_edges:
            yield (
                (start[0] + offset_x, start[1] + offset_y, start[2] + offset_z),
                (end[0] + offset_x, end[1] + offset_y, end[2] + offset_z),
            )


def iter_lattice(cell, counts, *, settings=None):
    """Return (points, edges) for a tiled beam unit cell.

    Each coordinate ranges from zero to the respective cell count. Edges are
    pairs of indices into points. All three cell counts must be positive.
    """
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError("The lattice needs a positive cell count on each axis.")
    return _indexed_graph(_lattice_segments(cell, counts, settings))


def _library_net(edges, axis, depth, u, v):
    points = {point for pair in edges for point in pair if point[axis] == depth}
    face_edges = {tuple(sorted(((a[u], a[v]), (b[u], b[v]))))
                  for a, b in edges if a[axis] == b[axis] == depth}
    for point in points:
        x, y = point[u], point[v]
        if x in (0, 4) or y in (0, 4):
            continue
        anchors = ((0, y), (4, y), (x, 0), (x, 4))
        anchor = min(anchors, key=lambda p: (x - p[0]) ** 2 + (y - p[1]) ** 2)
        face_edges.add(tuple(sorted(((x, y), anchor))))
    return _SQUARE + tuple(sorted(face_edges))


def _surface_segments(cell, counts, depth_axis, wrap_axis, settings):
    u, v = (axis for axis in range(3) if axis != depth_axis)
    face_edges = _SURFACE_EDGES.get(cell, _SQUARE)
    faces = (face_edges, face_edges)
    if cell in LIBRARY_BEAM_EDGES:
        edges = tuple(tuple(tuple(value * 4 for value in p) for p in edge)
                      for edge in cell_segments(cell, settings))
        faces = tuple(_library_net(edges, depth_axis, depth, u, v) for depth in (0, 4))
    for side, i, j in product((0, 1), range(counts[u]), range(counts[v])):
        depth = side * 4 * counts[depth_axis]
        edges = faces[side]
        if cell == "KELVIN":
            # Join facing tips of adjacent diamonds. On a closed radial grid,
            # extending past the last angular cell maps back into the first.
            if i + 1 < counts[u] or wrap_axis == u:
                edges += (((3, 2), (5, 2)),)
            if j + 1 < counts[v] or wrap_axis == v:
                edges += (((2, 3), (2, 5)),)

        for start, end in edges:
            a = [0, 0, 0]
            b = [0, 0, 0]
            a[depth_axis] = b[depth_axis] = depth
            a[u], a[v] = 4 * i + start[0], 4 * j + start[1]
            b[u], b[v] = 4 * i + end[0], 4 * j + end[1]
            yield tuple(a), tuple(b)


def iter_surface_net(cell, counts, depth_axis, *, wrap_axis=None, settings=None):
    """Return a two-sided net sharing the depth boundary nodes of the cell.

    The caller maps the two depth planes onto the source surfaces. On a
    periodic planar axis, Kelvin bridges may extend into the next repeat.
    """
    if cell not in _CELL_EDGES and cell not in LIBRARY_BEAM_EDGES:
        raise ValueError(f"Unknown lattice unit cell: {cell}")
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError("The lattice needs a positive cell count on each axis.")
    if depth_axis not in (0, 1, 2):
        raise ValueError("The depth axis must be 0 (X), 1 (Y), or 2 (Z).")
    if wrap_axis is not None and (wrap_axis not in (0, 1, 2) or wrap_axis == depth_axis):
        raise ValueError("The wrap axis must be a planar axis.")
    return _indexed_graph(_surface_segments(cell, counts, depth_axis, wrap_axis, settings))
