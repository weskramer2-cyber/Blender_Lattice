"""Plan conservative cleanup of saved stock face and beam-edge marks."""

from collections import defaultdict
from heapq import heappop, heappush
from math import cos, isfinite, radians

import bmesh


_SMOOTH_FACE = cos(radians(45))
_ALIGNED = cos(radians(35))
_MAX_GAP_VISITS = 128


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
    barriers = set()
    for edge in edit.edges:
        faces = edge.link_faces
        if (not edge.is_manifold or not edge.is_contiguous
                or faces[0].normal.dot(faces[1].normal) < _SMOOTH_FACE):
            barriers.update(face.index for face in faces)
            continue
        a, b = (face.index for face in faces)
        length = edge.calc_length()
        neighbors[a][b] = length
        neighbors[b][a] = length
    return neighbors, barriers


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


def _fix_faces(edit, marks, tolerance):
    if not marks:
        return marks

    links, barriers = _face_neighbors(edit)
    all_faces = range(len(edit.faces))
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

    # Fill a small unmarked patch only if it has a marked border and does
    # not escape onto an open boundary or a geometric crease.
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
        exposed = sum(length for neighbor, length in border.items() if neighbor != anchor)
        if exposed > 2.25 * border[anchor] and _small_patch(edit, [index], tolerance):
            spikes.add(index)
    return rounded - spikes


def _selected_links(edit, marks):
    links = defaultdict(dict)
    for index in marks:
        a, b = (vertex.index for vertex in edit.edges[index].verts)
        links[a][b] = index
        links[b][a] = index
    return links


def _endpoint_directions(edit, links):
    directions = {}
    for index, neighbors in links.items():
        if len(neighbors) == 1:
            adjacent = next(iter(neighbors))
            directions[index] = (edit.verts[index].co - edit.verts[adjacent].co).normalized()
    return directions


def _gap_paths(edit, begin, selected, endpoints, tolerance):
    """Find short gently aligned paths to other endpoints over existing edges."""
    outward = endpoints[begin]
    queue = [(0.0, begin, begin, ())]
    distance = {(begin, begin): 0.0}
    visits = 0
    while queue and visits < _MAX_GAP_VISITS:
        walked, index, previous, path = heappop(queue)
        if walked != distance[(index, previous)]:
            continue
        visits += 1
        vertex = edit.verts[index]
        incoming = outward if index == begin else (vertex.co - edit.verts[previous].co).normalized()
        for edge in vertex.link_edges:
            neighbor = edge.other_vert(vertex)
            end = neighbor.index
            if end == previous:
                continue
            direction = neighbor.co - vertex.co
            step = direction.length
            length = walked + step
            if step <= 0.0 or length > tolerance:
                continue
            direction /= step
            if direction.dot(outward) < _ALIGNED or direction.dot(incoming) < _ALIGNED:
                continue
            extended = (*path, (edge.index, end))
            if end in selected:
                if end > begin and end in endpoints and direction.dot(endpoints[end]) <= -_ALIGNED:
                    yield length, begin, extended
                continue
            key = end, index
            if length < distance.get(key, float("inf")):
                distance[key] = length
                heappush(queue, (length, end, index, extended))


def _bridge_edges(edit, marks, tolerance):
    links = _selected_links(edit, marks)
    terminals = _endpoint_directions(edit, links)
    candidates = sorted(
        candidate
        for begin in terminals
        for candidate in _gap_paths(edit, begin, links, terminals, tolerance)
    )
    occupied = set()
    merged = marks.copy()
    for _, begin, path in candidates:
        visited = {begin, *(index for _, index in path)}
        if occupied.isdisjoint(visited):
            merged.update(edge for edge, _ in path)
            occupied.update(visited)
    return merged


def _is_straight_chain(edit, component, links):
    ends = 0
    for index in component:
        neighbors = links[index]
        if len(neighbors) == 1:
            ends += 1
        elif len(neighbors) == 2:
            a, b = (edit.verts[other].co - edit.verts[index].co for other in neighbors)
            if a.normalized().dot(b.normalized()) > -_ALIGNED:
                return False
        else:
            return False
    return ends == 2


def _trim_edge_specks(edit, marks, tolerance):
    links = _selected_links(edit, marks)
    specks = set()
    long_component = False
    for component in _components(links, links):
        edges = {edge for index in component for edge in links[index].values()}
        length = sum(edit.edges[index].calc_length() for index in edges)
        if length > tolerance:
            long_component = True
        elif _is_straight_chain(edit, component, links):
            specks.update(edges)
    return marks - specks if long_component else marks


def plan_cleanup(mesh, face_ids, edge_ids, tolerance, transform=None):
    """Return revised face and edge marks without writing to the source mesh.

    Tolerance is a maximum patch span or chain length in mesh units after the
    optional physical transform. Only existing mesh faces and edges are used.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Cleanup distance must be zero or positive.")
    face_ids, edge_ids = set(face_ids), set(edge_ids)
    if (any(index < 0 or index >= len(mesh.polygons) for index in face_ids)
            or any(index < 0 or index >= len(mesh.edges) for index in edge_ids)):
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
        faces = _fix_faces(edit, face_ids, tolerance)
        edges = _bridge_edges(edit, edge_ids, tolerance)
        edges = _trim_edge_specks(edit, edges, tolerance)
        return faces, edges
    finally:
        edit.free()
