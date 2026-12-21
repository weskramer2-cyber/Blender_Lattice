"""Beam and hex centerlines for the Houdini library, in quarter-cell units."""

from itertools import combinations, permutations, product
from math import cos, pi, sin


def _ring(points):
    return tuple(zip(points, points[1:] + points[:1]))


def _tetra_edges(reflections):
    tips = ((0, 0, 0), (2, 2, 0), (0, 2, 2), (2, 0, 2))
    return tuple((reflect((1, 1, 1)), reflect(tip)) for reflect in reflections for tip in tips)


def _mirror_corner(point, flags):
    return tuple(4 - value if flag else value for value, flag in zip(point, flags))


def _reflect_diagonal(point, axes):
    a, b = axes
    result = list(point)
    result[a], result[b] = 4 - point[b], 4 - point[a]
    return tuple(result)


_FLUORITE = _tetra_edges(tuple(
    lambda point, flags=flags: _mirror_corner(point, flags)
    for flags in product((False, True), repeat=3)
))
_DIAMOND = _tetra_edges((
    lambda point: point,
    *(lambda point, axes=axes: _reflect_diagonal(point, axes) for axes in combinations(range(3), 2)),
))


def _curve_edges(edges, amplitude, *, torpedo=False):
    segments = []
    junctions = {}
    for node, tip in edges:
        delta = tuple(b - a for a, b in zip(node, tip))
        normal = (delta[0], delta[1], -2 * delta[2])
        points = [node]
        for step in range(1, 8):
            t = step / 8
            bulge = amplitude * sin(pi * t)
            points.append(tuple(a + t * d + bulge * n for a, d, n in zip(node, delta, normal)))
        points.append(tip)
        segments.extend(zip(points, points[1:]))
        if torpedo:
            junctions.setdefault(node, []).append(points[2])
    for points in junctions.values():
        segments.extend(combinations(points, 2))
    return tuple(segments)


def _bubble_edges():
    edges = []
    for u, v in combinations(range(3), 2):
        points = []
        for step in range(32):
            point = [2.0, 2.0, 2.0]
            angle = step * pi / 16
            point[u], point[v] = 2 + 2 * cos(angle), 2 + 2 * sin(angle)
            points.append(tuple(point))
        edges.extend(_ring(tuple(points)))
    return tuple(edges)


def _wave_edges(weave):
    edges = []
    offsets = (1, 3) if weave else (2,)
    for axis, cross in ((0, 1), (1, 0)):
        for offset, height in product(offsets, (1, 3)):
            points = []
            for step in range(17):
                point = [0.0, 0.0, height]
                point[axis], point[cross] = step / 4, offset
                direction = -1 if (offset == 3) != (axis == 1) else 1
                point[2] += direction * 0.65 * sin(step * pi / 8)
                points.append(tuple(point))
            edges.extend(zip(points, points[1:]))
            for step in (4, 12) if weave else (8,):
                node = points[step]
                edges.append((node, (*node[:2], 0 if height == 1 else 4)))
    # Join the crossovers so a one-cell selection produces a single network.
    for x, y in product(offsets, repeat=2):
        for height in (1, 3):
            wave_x = height + (-1 if y == 3 else 1) * 0.65 * sin(x * pi / 2)
            wave_y = height + (1 if x == 3 else -1) * 0.65 * sin(y * pi / 2)
            if abs(wave_x - wave_y) > 1e-8:
                edges.append(((x, y, wave_x), (x, y, wave_y)))
        edges.append(((x, y, 1 + (-1 if y == 3 else 1) * 0.65 * sin(x * pi / 2)),
                      (x, y, 3 + (-1 if y == 3 else 1) * 0.65 * sin(x * pi / 2))))
    return tuple(edges)


def _cross_edges(inset):
    face_nodes = sorted(set(permutations((0, 2, 2))) | set(permutations((4, 2, 2))))
    tips = [tuple(2 + (v - 2) * inset for v in point) for point in face_nodes]
    edges = list(zip(face_nodes, tips))
    edges.extend((a, b) for a, b in combinations(tips, 2) if sum(u != v for u, v in zip(a, b)) == 2)
    return tuple(edges)


def _twisted_edges(ratio, angle, stretch):
    outer = ((0, 0), (4, 0), (4, 4), (0, 4))
    radius = 2 / ratio
    inner = tuple((2 + radius * ((x - 2) * cos(angle) - (y - 2) * sin(angle)) / 2,
                   2 + radius * ((x - 2) * sin(angle) + (y - 2) * cos(angle)) / 2)
                  for x, y in outer)
    low = tuple((*point, 2 - 2 * stretch) for point in inner)
    high = tuple((*point, 2 + 2 * stretch) for point in inner)
    edges = list(_ring(low) + _ring(high) + tuple(zip(low, high)))
    for z, ring in ((0, low), (4, high)):
        for i, (x, y) in enumerate(outer):
            edges.extend((((x, y, z), ring[i]), ((x, y, z), ring[(i - 1) % 4])))
    return tuple(edges)


# A rectangular repeat with two staggered hexagons. The split tips land on
# repeat boundaries so every neighboring cell shares exactly the same nodes.
_HEX_OUTLINE = (
    ((0, 2), (2/3, 2)), ((2/3, 2), (4/3, 0)), ((4/3, 0), (8/3, 0)),
    ((8/3, 0), (10/3, 2)), ((10/3, 2), (4, 2)), ((2/3, 2), (4/3, 4)),
    ((4/3, 4), (8/3, 4)), ((8/3, 4), (10/3, 2)),
)
def _hex_edges(cell):
    edges = [((*a, z), (*b, z)) for z in (0, 4) for a, b in _HEX_OUTLINE]
    junctions = ((2/3, 2), (4/3, 0), (8/3, 0), (10/3, 2), (4/3, 4), (8/3, 4))
    if cell == "X_HEX":
        for a, b in _HEX_OUTLINE[1:-1]:
            midpoint = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 2)
            edges.extend(((*node, z), midpoint) for z in (0, 4) for node in (a, b))
    elif cell == "ROTATED_HEX":
        for i, (a, b) in enumerate(_HEX_OUTLINE[1:-1]):
            start, end = (a, b) if i % 2 == 0 else (b, a)
            edges.append(((*start, 0), (*end, 4)))
    else:
        for x, y in ((4/3, 2), (8/3, 2)):
            center = (x, y, 2)
            close = sorted(junctions, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[:3]
            edges.extend(((*point, z), center) for z in (0, 4) for point in close)
    return tuple(edges)


LIBRARY_BEAM_EDGES = {
    "FLUORITE": _FLUORITE,
    "CURVED_FLUORITE": _curve_edges(_FLUORITE, 0.15),
    "TORPEDO": _curve_edges(_FLUORITE, 0.15, torpedo=True),
    "DIAMOND": _DIAMOND,
    "CURVED_DIAMOND": _curve_edges(_DIAMOND, 0.13),
    "BUBBLE_BEAM": _bubble_edges(),
    "WEAVE": _wave_edges(True),
    "XYZ_CROSS": _cross_edges(0.34),
    "SINE_WAVE": _wave_edges(False),
    "TWISTED_SQUARE": _twisted_edges(2.0, 40 * pi / 180, 0.75),
    **{cell: _hex_edges(cell) for cell in ("X_HEX", "ROTATED_HEX", "TET_HEX")},
}


def beam_edges(cell, settings):
    if settings is not None:
        if cell == "XYZ_CROSS":
            return _cross_edges(settings.xyz_node_ratio)
        if cell == "TWISTED_SQUARE":
            return _twisted_edges(settings.twisted_square_ratio, settings.twisted_square_rotation,
                                  settings.twisted_square_stretch)
    return LIBRARY_BEAM_EDGES[cell]
