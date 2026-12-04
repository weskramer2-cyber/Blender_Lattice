"""Store explicit beam edges and detect geometric edge candidates on stock meshes."""

from math import cos, isfinite, pi, radians

import bmesh


FEATURE_ATTRIBUTE = "lattice_beam_edge"
_MIN_ROUND_ANGLE = radians(0.75)
_MAX_TRACE_STEPS = 32
_RIDGE_ALIGNMENT = cos(radians(35))


def _edge_attribute(mesh):
    attribute = mesh.attributes.get(FEATURE_ATTRIBUTE)
    if attribute is not None and (attribute.domain != "EDGE" or attribute.data_type != "BOOLEAN"):
        raise ValueError(f"{FEATURE_ATTRIBUTE} must be a Boolean edge attribute.")
    return attribute


def marked_edge_indices(mesh):
    """Read saved edge marks in this mesh's index space, including evaluated meshes."""
    attribute = _edge_attribute(mesh)
    return {index for index, flag in enumerate(attribute.data) if flag.value} if attribute else set()


def marked_edge_vertices(mesh):
    """Return endpoint index pairs for saved marks on the supplied mesh."""
    return [tuple(mesh.edges[i].vertices) for i in sorted(marked_edge_indices(mesh))]


def set_edge_marks(mesh, edge_indices, marked=True):
    """Set or clear only the requested edges on an Object Mode mesh."""
    indices = set(edge_indices)
    if any(index < 0 or index >= len(mesh.edges) for index in indices):
        raise ValueError("Feature edge index is outside the source mesh.")
    if not indices:
        return 0
    attribute = _edge_attribute(mesh)
    if attribute is None:
        if not marked:
            return 0
        attribute = mesh.attributes.new(name=FEATURE_ATTRIBUTE, type="BOOLEAN", domain="EDGE")
    count = 0
    for index in indices:
        flag = attribute.data[index]
        if flag.value != marked:
            flag.value = marked
            count += 1
    if count:
        mesh.update()
    return count


def _trace_turn(origin, tangent, first_face, first_edge, distance, epsilon):
    """Unfold a cross-section across incident polygons to sample an outer normal."""
    face, entered = first_face, first_edge
    direction = face.normal.cross(tangent).normalized()
    if direction.dot(face.calc_center_median() - origin) < 0:
        direction.negate()

    crossed = []
    for _ in range(_MAX_TRACE_STEPS):
        across = face.normal.cross(direction)
        next_edge, intersection, travel = None, None, distance
        for edge in face.edges:
            if edge == entered:
                continue
            a, b = (vertex.co - origin for vertex in edge.verts)
            side_a, side_b = a.dot(across), b.dot(across)
            if ((side_a > epsilon and side_b > epsilon)
                    or (side_a < -epsilon and side_b < -epsilon)):
                continue
            delta = side_a - side_b
            if abs(delta) <= epsilon:
                continue
            fraction = max(0.0, min(1.0, side_a / delta))
            point = a.lerp(b, fraction)
            step = point.dot(direction)
            if epsilon < step < travel:
                next_edge, intersection, travel = edge, origin + point, step
        if next_edge is None or len(next_edge.link_faces) != 2:
            break
        next_face = next(candidate for candidate in next_edge.link_faces if candidate != face)
        crossed.append(next_edge.index)
        direction = face.normal.rotation_difference(next_face.normal) @ direction
        origin, face, entered = intersection, next_face, next_edge
        distance -= travel
    return face.normal, crossed


def _rounded_candidates(edit, tangents, sharp, angle, span):
    epsilon = max(span * 1e-6, 1e-9)
    bends = {}
    for edge in edit.edges:
        if edge.index in sharp or not edge.is_manifold or not edge.is_contiguous:
            continue
        first, second = edge.link_faces
        local = first.normal.angle(second.normal, 0.0)
        if local < _MIN_ROUND_ANGLE:
            continue
        tangent = tangents[edge.index]
        if tangent.length_squared == 0:
            continue
        midpoint = (edge.verts[0].co + edge.verts[1].co) * 0.5
        left, crossed_left = _trace_turn(midpoint, tangent, first, edge, span * 0.5, epsilon)
        right, crossed_right = _trace_turn(midpoint, tangent, second, edge, span * 0.5, epsilon)
        turn = left.angle(right, 0.0)
        if turn < angle:
            continue
        bend_axis = left.cross(right)
        if bend_axis.length_squared > 1e-8 and abs(bend_axis.normalized().dot(tangent)) < _RIDGE_ALIGNMENT:
            continue
        left_turn = left.angle(first.normal, 0.0)
        right_turn = right.angle(second.normal, 0.0)
        # Prefer the middle of a rounded transition while retaining sharper
        # normal changes when two neighboring cross-sections have equal turn.
        score = turn + 0.3 * local - 0.8 * abs(left_turn - right_turn)
        bends[edge.index] = (score, crossed_left + crossed_right)

    result = set()
    for index, (score, crossed) in bends.items():
        rival = False
        for other in crossed:
            if abs(tangents[index].dot(tangents[other])) < _RIDGE_ALIGNMENT:
                continue
            if other in sharp or (other in bends and (
                bends[other][0] > score + 1e-7
                or (abs(bends[other][0] - score) <= 1e-7 and other < index)
            )):
                rival = True
                break
        if not rival:
            result.add(index)
    return result


def detect_feature_edges(mesh, angle, fillet_span, transform=None):
    """Find mesh edges at crisp creases or concentrated, coherent rounded turns.

    Angle is the minimum normal turn in radians. A positive fillet_span tests
    that total width across rounded features, in mesh units after transform.
    This selects editable existing mesh edges, so rounded detection follows
    tessellation and may include more than one line around a complex fillet.
    """
    if not isfinite(angle) or not 0 < angle <= pi:
        raise ValueError("Feature angle must be greater than zero and at most 180 degrees.")
    if not isfinite(fillet_span) or fillet_span < 0:
        raise ValueError("Fillet search width must be zero or positive.")

    edit = bmesh.new()
    try:
        edit.from_mesh(mesh)
        if transform is not None:
            edit.transform(transform)
        edit.normal_update()
        edit.edges.index_update()
        sharp = {
            edge.index for edge in edit.edges
            if edge.is_manifold and edge.is_contiguous and edge.calc_face_angle(0.0) >= angle
        }
        if fillet_span > 0.0:
            tangents = [
                (edge.verts[1].co - edge.verts[0].co).normalized() for edge in edit.edges
            ]
            sharp.update(_rounded_candidates(edit, tangents, sharp, angle, fillet_span))
        return sharp
    finally:
        edit.free()
