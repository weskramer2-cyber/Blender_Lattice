"""Group connected stock faces with optional tolerance for noisy triangulation."""

from math import cos, pi, radians


def _manifold_neighbors(mesh, respect_sharp):
    loops = mesh.loops
    edge_faces = [[] for _ in mesh.edges]
    for face in mesh.polygons:
        for loop_index in face.loop_indices:
            edge_faces[loops[loop_index].edge_index].append(face.index)

    sharp = mesh.attributes.get("sharp_edge") if respect_sharp else None
    if sharp is not None and (sharp.domain != "EDGE" or sharp.data_type != "BOOLEAN"):
        sharp = None
    neighbors = [[] for _ in mesh.polygons]
    for edge, incident in enumerate(edge_faces):
        if len(incident) == 2 and (sharp is None or not sharp.data[edge].value):
            a, b = incident
            if a != b:
                neighbors[a].append(b)
                neighbors[b].append(a)
    return neighbors


def _face_geometry(mesh, normal_matrix, include_areas):
    normals = []
    areas = []
    for face in mesh.polygons:
        normal = face.normal.copy()
        if normal_matrix is not None:
            normal = normal_matrix @ normal
        if include_areas:
            # The omitted world determinant is constant across all faces.
            areas.append(face.area * normal.length)
        normals.append(normal.normalized())
    return normals, areas


def _surface_neighbors(neighbors, normals, areas, smoothing):
    """Keep hard transitions out of the local normal estimates."""
    support_cutoff = cos(min(0.25 * smoothing, radians(2))) - 1e-6
    bridge_cutoff = cos(min(pi, 2.5 * smoothing)) - 1e-6

    # True creases usually join two coherent neighborhoods. A pair of noisy
    # outlier triangles by itself cannot establish that separation.
    coherent = [
        areas[index] > 0.0 and any(
            areas[other] >= 0.15 * areas[index] and normals[index].dot(normals[other]) >= support_cutoff
            for other in linked
        )
        for index, linked in enumerate(neighbors)
    ]

    def keep(index, other):
        if areas[index] <= 0.0 or areas[other] <= 0.0:
            return False
        alignment = normals[index].dot(normals[other])
        return alignment >= bridge_cutoff and (
            alignment >= support_cutoff or not (coherent[index] and coherent[other])
        )

    return [
        [other for other in linked if keep(index, other)]
        for index, linked in enumerate(neighbors)
    ]


def _nearby_normal(index, neighbors, normals, areas):
    """Average a small manifold neighborhood without changing the source mesh."""
    combined = normals[index] * areas[index]
    visited = {index}
    frontier = [index]
    for weight in (0.85, 0.65, 0.45):
        next_frontier = []
        for current in frontier:
            for other in neighbors[current]:
                if other not in visited:
                    visited.add(other)
                    next_frontier.append(other)
                    combined += normals[other] * (areas[other] * weight)
        frontier = next_frontier
        if not frontier:
            break
    return combined.normalized() if combined.length_squared > 0.0 else normals[index]


def linked_surface_faces(mesh, seed_index, angle, normal_matrix=None, smoothing=0.0):
    """Return connected faces within the local and seed normal angle, in radians.

    Optional smoothing tolerates noisy facet normals before applying the same
    angle bounds. Sharp edge flags and coherent creases separate the estimates.
    """
    if not 0 <= seed_index < len(mesh.polygons):
        raise ValueError("The selected face is no longer part of the source mesh.")

    estimate = smoothing > 0.0
    neighbors = _manifold_neighbors(mesh, estimate)
    normals, areas = _face_geometry(mesh, normal_matrix, estimate)
    # The estimate is independent of the picker angle so raising it can only grow the region.
    averaging_links = _surface_neighbors(neighbors, normals, areas, smoothing) if estimate else neighbors

    smoothed = {}

    def normal_at(index):
        if not estimate:
            return normals[index]
        if index not in smoothed:
            smoothed[index] = _nearby_normal(index, averaging_links, normals, areas)
        return smoothed[index]

    seed = normal_at(seed_index)
    cutoff = cos(angle) - 1e-6
    found = {seed_index}
    pending = [seed_index]
    while pending:
        current = pending.pop()
        current_normal = normal_at(current)
        for other in neighbors[current]:
            if other in found:
                continue
            if (estimate and other not in averaging_links[current]
                    and normals[current].dot(normals[other]) < cutoff):
                continue
            neighbor_normal = normal_at(other)
            if neighbor_normal.length_squared > 0.0 and (
                seed.dot(neighbor_normal) >= cutoff and current_normal.dot(neighbor_normal) >= cutoff
            ):
                found.add(other)
                pending.append(other)
    return found
