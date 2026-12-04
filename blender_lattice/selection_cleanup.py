"""Plan conservative cleanup of saved stock face and beam-edge marks."""

from collections import defaultdict
from heapq import heappop, heappush
from math import cos, isfinite, radians

import bmesh

from .edge_cleanup import plan_edge_cleanup


_SMOOTH_FACE = cos(radians(45))


def _components(members, links):
    remaining = set(members)
    while remaining:
        component = [remaining.pop()]
        for index in component:
            for neighbor in links[index]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
        yield component


def _face_neighbors(edit):
    neighbors = [{} for _ in edit.faces]
    hard = [[] for _ in edit.faces]
    for edge in edit.edges:
        faces = edge.link_faces
        if (not edge.is_manifold or not edge.is_contiguous or not edge.smooth
                or faces[0].normal.dot(faces[1].normal) < _SMOOTH_FACE):
            for face in faces:
                hard[face.index].append(edge)
            continue
        a, b = (face.index for face in faces)
        neighbors[a][b] = neighbors[b][a] = edge
    return neighbors, hard


def _small_patch(edit, indices, tolerance):
    start = edit.faces[indices[0]].verts[0].co
    low = list(start)
    high = list(start)
    limit = tolerance * tolerance
    for index in indices:
        for vertex in edit.faces[index].verts:
            point = vertex.co
            for axis in range(3):
                low[axis] = min(low[axis], point[axis])
                high[axis] = max(high[axis], point[axis])
        if sum((b - a) ** 2 for a, b in zip(low, high)) > limit:
            return False
    return True


def _edge_seed(point, edge):
    start, end = (vertex.co for vertex in edge.verts)
    line = end - start
    if line.length_squared == 0.0:
        return (point - start).length, start
    fraction = max(0.0, min(1.0, (point - start).dot(line) / line.length_squared))
    nearest = start + line * fraction
    return (point - nearest).length, nearest


def _across_edge(first, second, edge):
    """Distance between two face centers via their unfolded shared edge."""
    start, end = (vertex.co for vertex in edge.verts)
    length = (end - start).length
    if length == 0.0:
        return (first - start).length + (second - start).length
    axis = (end - start) / length
    a, b = first - start, second - start
    x, y = a.dot(axis), b.dot(axis)
    h, k = (a - axis * x).length, (b - axis * y).length
    fraction = (x * k + y * h) / (h + k) if h + k else 0.5 * (x + y)
    crossing = start + axis * max(0.0, min(length, fraction))
    return (first - crossing).length + (second - crossing).length


def _surface_distances(centers, links, seeds, cutoff, allowed, costs):
    """March a limited physical radius without crossing protected topology."""
    queue, nearest = [], {}
    for index, edge in seeds:
        distance, origin = _edge_seed(centers[index], edge)
        if distance <= cutoff and (index not in nearest or distance < nearest[index][0]):
            nearest[index] = distance, origin
            heappush(queue, (distance, index))
    while queue:
        distance, index = heappop(queue)
        if distance != nearest[index][0]:
            continue
        origin = nearest[index][1]
        for neighbor, edge in links[index].items():
            if neighbor not in allowed:
                continue
            step = costs.get(edge.index)
            if step is None:
                step = _across_edge(centers[index], centers[neighbor], edge)
                costs[edge.index] = step
            candidate = distance + step
            if candidate <= cutoff and (neighbor not in nearest or candidate < nearest[neighbor][0]):
                nearest[neighbor] = candidate, origin
                heappush(queue, (candidate, neighbor))
    return nearest


def _opposed_support(center, first, second, tolerance):
    distance_a, point_a = first
    distance_b, point_b = second
    return distance_a + distance_b <= tolerance and (
        (point_a - center).normalized().dot((point_b - center).normalized()) < -0.35
    )


def _has_other_bank(index, first, centers, links, borders, unmarked, costs, tolerance):
    """Find opposing marked support without aliasing a wide notch into one gap."""
    limit = tolerance - first[0]
    origin = centers[index]
    queue = [(0.0, index)]
    distances = {index: 0.0}
    while queue:
        distance, current = heappop(queue)
        if distance != distances[current]:
            continue
        for edge in borders.get(current, ()):
            step, point = _edge_seed(centers[current], edge)
            if _opposed_support(origin, first, (distance + step, point), tolerance):
                return True
        for neighbor, edge in links[current].items():
            if neighbor not in unmarked:
                continue
            step = costs.get(edge.index)
            if step is None:
                step = _across_edge(centers[current], centers[neighbor], edge)
                costs[edge.index] = step
            candidate = distance + step
            if candidate <= limit and candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                heappush(queue, (candidate, neighbor))
    return False


def _spans_marked_banks(index, first, centers, links, borders, unmarked, costs, tolerance):
    center = centers[index]
    direct = [_edge_seed(center, edge) for edge in borders.get(index, ())]
    if any(
        _opposed_support(center, a, b, tolerance)
        for i, a in enumerate(direct) for b in direct[i + 1:]
    ):
        return True
    return _has_other_bank(index, first, centers, links, borders, unmarked, costs, tolerance)


def _close_thin_face_gaps(edit, rounded, links, hard, rails, tolerance):
    unmarked = set(range(len(edit.faces))) - rounded
    if not unmarked:
        return set()

    centers = [face.calc_center_median() for face in edit.faces]
    border = [
        (neighbor, edge) for index in sorted(rounded)
        for neighbor, edge in links[index].items() if neighbor in unmarked
    ]
    if not border:
        return set()

    costs = {}
    radius = 0.5 * tolerance
    expanded = _surface_distances(centers, links, border, radius, unmarked, costs)
    dilation = rounded | expanded.keys()
    outside = [
        (index, edge) for index in sorted(dilation)
        for neighbor, edge in links[index].items() if neighbor not in dilation
    ]
    outside.extend((index, edge) for index in sorted(expanded) for edge in hard[index])
    erosion = _surface_distances(centers, links, outside, radius, dilation, costs)
    borders = defaultdict(list)
    for index, edge in border:
        borders[index].append(edge)
    # A two-bank test measures the physical width even if both face centers
    # of a wide notch were reached by the discrete dilation.
    closed = {
        index for index in expanded
        if not hard[index] and (index not in erosion or len(borders.get(index, ())) >= 2)
        and _spans_marked_banks(index, expanded[index], centers, links, borders, unmarked, costs, tolerance)
    }

    if rails:
        rail_border = [
            (face.index, edit.edges[index])
            for index in sorted(rails) for face in edit.edges[index].link_faces
            if face.index in unmarked
        ]
        rail_distance = _surface_distances(centers, links, rail_border, tolerance, unmarked, costs)
        mark_distance = _surface_distances(centers, links, border, tolerance, unmarked, costs)
        for index in rail_distance.keys() & mark_distance.keys():
            if _opposed_support(centers[index], rail_distance[index], mark_distance[index], tolerance):
                closed.add(index)
    return closed


def _fix_faces(edit, marks, tolerance, rails=()):
    if not marks:
        return marks

    links, hard = _face_neighbors(edit)
    all_faces = range(len(edit.faces))
    barriers = {index for index, edges in enumerate(hard) if edges}
    sheets = [0] * len(edit.faces)
    for sheet, members in enumerate(_components(all_faces, links)):
        for index in members:
            sheets[index] = sheet

    small = []
    established = set()
    for component in _components(marks, links):
        sheet = sheets[component[0]]
        if _small_patch(edit, component, tolerance):
            small.append((sheet, component))
        else:
            established.add(sheet)

    rounded = marks.copy()
    for sheet, component in small:
        if sheet in established and not any(index in barriers for index in component):
            rounded.difference_update(component)

    for hole in _components(set(all_faces) - rounded, links):
        if (not any(index in barriers for index in hole)
                and _small_patch(edit, hole, tolerance)
                and any(neighbor in rounded for index in hole for neighbor in links[index])):
            rounded.update(hole)

    spikes = set()
    for index in rounded - barriers:
        border = links[index]
        attachments = [neighbor for neighbor in border if neighbor in rounded]
        if len(border) < 3 or len(attachments) != 1:
            continue
        anchor = attachments[0]
        if sum(neighbor in rounded for neighbor in links[anchor]) < 3:
            continue
        exposed = sum(edge.calc_length() for neighbor, edge in border.items() if neighbor != anchor)
        if exposed > 2.25 * border[anchor].calc_length() and _small_patch(edit, [index], tolerance):
            spikes.add(index)
    rounded.difference_update(spikes)
    return rounded | _close_thin_face_gaps(edit, rounded, links, hard, rails, tolerance)


def plan_cleanup(mesh, face_ids, edge_ids, tolerance, transform=None, *,
                 support_edge_ids=None, protected_edge_ids=(), excluded_edge_ids=()):
    """Return revised face and edge marks in the source mesh's index space.

    Tolerance is a maximum gap width or short-feature length in transformed
    mesh units. Optional support edges guide face cleanup without being edited.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Cleanup distance must be zero or positive.")
    face_ids, edge_ids = set(face_ids), set(edge_ids)
    support = None if support_edge_ids is None else set(support_edge_ids)
    protected, excluded = set(protected_edge_ids), set(excluded_edge_ids)
    referenced_edges = edge_ids | protected | excluded | (support or set())
    if (any(index < 0 or index >= len(mesh.polygons) for index in face_ids)
            or any(index < 0 or index >= len(mesh.edges) for index in referenced_edges)):
        raise ValueError("A feature mark refers to topology outside the source mesh.")
    if tolerance == 0 or not (face_ids or edge_ids):
        return face_ids, edge_ids

    edit = bmesh.new()
    try:
        edit.from_mesh(mesh)
        if transform is not None:
            edit.transform(transform)
        edit.normal_update()
        for domain in (edit.verts, edit.edges, edit.faces):
            domain.index_update()
            domain.ensure_lookup_table()
        edges = plan_edge_cleanup(edit, edge_ids, tolerance, protected, excluded)
        faces = _fix_faces(edit, face_ids, tolerance, edges if support is None else support)
        return faces, edges
    finally:
        edit.free()
