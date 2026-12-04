"""Repair short breaks and competing traces in selected source-mesh edges."""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import combinations
from math import cos, radians


_ALIGNED = cos(radians(35))
_PARALLEL = cos(radians(25))
_MIN_BEND = radians(3)
_MAX_GAP_VISITS = 128


def _selected_links(edit, marks):
    links = defaultdict(dict)
    for index in marks:
        a, b = (vertex.index for vertex in edit.edges[index].verts)
        links[a][b] = index
        links[b][a] = index
    return links


def _competing_bends(first, second):
    left, right = (edge.calc_face_angle_signed(0.0) for edge in (first, second))
    return left * right > 0.0 and min(abs(left), abs(right)) >= _MIN_BEND


def _other_side(edge, vertex):
    return (edge.other_vert(vertex).co - vertex.co).normalized()


def _continuation(edge, vertex, cache):
    key = edge.index, vertex.index
    if key in cache:
        return cache[key]
    travel = -_other_side(edge, vertex)
    candidates = [(other, travel.dot(_other_side(other, vertex))) for other in vertex.link_edges if other != edge]
    best = max(candidates, key=lambda pair: pair[1], default=(None, 0.0))
    if len(vertex.link_edges) == 4 and all(len(face.edges) == 4 for face in vertex.link_faces):
        current_faces = set(edge.link_faces)
        opposite = [pair for pair in candidates if current_faces.isdisjoint(pair[0].link_faces)]
        if len(opposite) == 1 and opposite[0][1] >= _ALIGNED:
            best = opposite[0]
    cache[key] = best[0] if best[1] >= _ALIGNED else None
    return cache[key]


def _marked_rails(edit, marks):
    """Walk mutually straight continuations through the actual mesh topology."""
    cache = {}
    visited = set()
    for first in sorted(marks):
        if first in visited:
            continue
        edge = edit.edges[first]
        vertex = edge.verts[1]
        trail = []
        while edge.index not in visited:
            visited.add(edge.index)
            trail.append(edge.index)
            following = _continuation(edge, vertex, cache)
            if following is None or _continuation(following, vertex, cache) != edge:
                break
            if following.index == first:
                if len(trail) >= 4:
                    yield trail
                break
            edge, vertex = following, following.other_vert(vertex)


def _parallel_marks(edit, index, marks, tolerance):
    edge = edit.edges[index]
    a, b = edge.verts
    midpoint, tangent = (a.co + b.co) * 0.5, (b.co - a.co).normalized()
    for face in edge.link_faces:
        for other in face.edges:
            if other.index not in marks or other == edge or a in other.verts or b in other.verts:
                continue
            c, d = other.verts
            offset = (c.co + d.co) * 0.5 - midpoint
            if offset.length > tolerance * 0.5 or abs(tangent.dot((d.co - c.co).normalized())) < _PARALLEL:
                continue
            if _competing_bends(edge, other):
                yield other.index


def _max_unsupported_run(rail, unsupported, lengths):
    if not unsupported:
        return 0.0
    start = next((index for index, edge in enumerate(rail) if edge not in unsupported), None)
    if start is None:
        return sum(lengths[edge] for edge in rail)
    run = longest = 0.0
    for edge in rail[start:] + rail[:start]:
        run = run + lengths[edge] if edge in unsupported else 0.0
        longest = max(longest, run)
    return longest


def _repair_closed_rails(edit, marks, tolerance, protected, blocked):
    """Consolidate a dominant rail only across adjacent edges of its own convex strip."""
    rails = []
    established = set()
    for rail in _marked_rails(edit, marks):
        lengths = {index: edit.edges[index].calc_length() for index in rail}
        total = sum(lengths.values())
        if total < 6 * tolerance:
            continue
        supported = sum(length for index, length in lengths.items() if index in marks)
        support = supported / total
        if support >= 0.58:
            established.update(rail)
        if support >= 0.78 and blocked.isdisjoint(rail):
            rails.append((rail, lengths))

    retained = set()
    replaced = set()
    for rail, lengths in rails:
        alternatives = [
            set(_parallel_marks(edit, index, marks, tolerance)) - established - protected
            for index in rail
        ]
        unsupported = {index for index, rivals in zip(rail, alternatives) if index not in marks and not rivals}
        if _max_unsupported_run(rail, unsupported, lengths) > tolerance:
            continue
        retained.update(rail)
        replaced.update(index for rivals in alternatives for index in rivals)
    return (marks - replaced) | retained, retained


def _endpoint_directions(edit, links):
    directions = {}
    for index, neighbors in links.items():
        if len(neighbors) == 1:
            adjacent = next(iter(neighbors))
            directions[index] = (edit.verts[index].co - edit.verts[adjacent].co).normalized()
    return directions


def _gap_paths(edit, begin, selected, endpoints, tolerance, blocked):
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
            if edge.index in blocked:
                continue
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


def _side_steps(edit, begin, links, endpoints, tolerance, blocked):
    """Allow one short transverse move joining opposed ends on a common bend."""
    am = next(iter(links[begin].values()))
    origin = edit.verts[begin]
    for edge in origin.link_edges:
        end = edge.other_vert(origin).index
        if end <= begin or end not in endpoints or edge.index in blocked:
            continue
        length = edge.calc_length()
        if length > 0.45 * tolerance or endpoints[begin].dot(endpoints[end]) > -_PARALLEL:
            continue
        direction = _other_side(edge, origin)
        if abs(direction.dot(endpoints[begin])) > 0.8:
            continue
        bm = next(iter(links[end].values()))
        if am != bm and _competing_bends(edit.edges[am], edit.edges[bm]):
            yield length + 0.5 * tolerance, begin, ((edge.index, end),)


def _bridge_edges(edit, marks, tolerance, blocked):
    links = _selected_links(edit, marks)
    terminals = _endpoint_directions(edit, links)
    candidates = []
    for begin in terminals:
        candidates.extend(_gap_paths(edit, begin, links, terminals, tolerance, blocked))
        candidates.extend(_side_steps(edit, begin, links, terminals, tolerance, blocked))

    occupied = set()
    merged = marks.copy()
    for _, begin, path in sorted(candidates):
        visited = {begin, *(index for _, index in path)}
        if occupied.isdisjoint(visited):
            merged.update(edge for edge, _ in path)
            occupied.update(visited)
    return merged


def _trim_spurs(edit, marks, tolerance, protected, main_rails):
    """Remove a small leaf branch where a stronger path continues through the fork."""
    links = _selected_links(edit, marks)
    removed = set()
    for first in _endpoint_directions(edit, links):
        vertex, previous = first, None
        route = []
        length = 0.0
        while len(links[vertex]) <= 2:
            followers = [(neighbor, edge) for neighbor, edge in links[vertex].items() if neighbor != previous]
            if not followers:
                break
            neighbor, index = followers[0]
            length += edit.edges[index].calc_length()
            if length > tolerance or index in protected:
                break
            route.append(index)
            previous, vertex = vertex, neighbor
        else:
            if not route:
                continue
            fork = edit.verts[vertex].co
            spur = (edit.verts[previous].co - fork).normalized()
            others = [(edit.verts[index].co - fork).normalized() for index in links[vertex] if index != previous]
            if any(a.dot(b) <= -_ALIGNED and max(abs(a.dot(spur)), abs(b.dot(spur))) < _ALIGNED
                   for a, b in combinations(others, 2)):
                removed.update(route)
                continue
            # A shallow leaf can be almost tangent on a tightly folded panel.
            # Only prune it if a restored rail supplies both continuations.
            rail = main_rails.intersection(links[vertex].values())
            if len(rail) >= 2 and length <= 0.35 * tolerance:
                rail_bend = min(abs(edit.edges[index].calc_face_angle_signed(0.0)) for index in rail)
                branch_bend = max(abs(edit.edges[index].calc_face_angle_signed(0.0)) for index in route)
                if branch_bend < 0.75 * rail_bend:
                    removed.update(route)
    return marks - removed


def _vertex_components(links):
    remaining = set(links)
    while remaining:
        component = [remaining.pop()]
        for index in component:
            for neighbor in links[index]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
        yield component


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


def _trim_edge_specks(edit, marks, tolerance, protected):
    links = _selected_links(edit, marks)
    specks = set()
    long_component = False
    for component in _vertex_components(links):
        edges = {edge for index in component for edge in links[index].values()}
        length = sum(edit.edges[index].calc_length() for index in edges)
        if length > tolerance:
            long_component = True
        elif protected.isdisjoint(edges) and _is_straight_chain(edit, component, links):
            specks.update(edges)
    return marks - specks if long_component else marks


def plan_edge_cleanup(edit, marks, tolerance, protected_edge_ids=(), excluded_edge_ids=()):
    """Return cleaned edge indices from an indexed BMesh in physical coordinates."""
    marks = set(marks)
    if not marks or tolerance <= 0.0:
        return marks
    protected = marks.intersection(protected_edge_ids)
    blocked = set(excluded_edge_ids) - marks
    resolved, main_rails = _repair_closed_rails(edit, marks, tolerance, protected, blocked)
    protected.update(main_rails)
    bridged = _bridge_edges(edit, resolved, tolerance, blocked)
    trimmed = _trim_spurs(edit, bridged, tolerance, protected, main_rails)
    return _trim_edge_specks(edit, trimmed, tolerance, protected)
