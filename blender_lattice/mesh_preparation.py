"""Prepare a duplicate mesh for lattice face picking without remeshing its shell."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import cos, isfinite, radians

import bmesh
import bpy


_FACE_MARK = "lattice_preserve"
_EDGE_MARK = "lattice_beam_edge"
_MAX_REFINED_FACES = 500_000
_MAX_SPLIT_ROUNDS = 12
_CORE_ATTRIBUTES = {"position", "sharp_edge", "sharp_face", "material_index", "uv_seam", _FACE_MARK, _EDGE_MARK}


@dataclass(frozen=True)
class PreparationReport:
    input_faces: int
    output_faces: int
    welded_vertices: int
    planar_merged: int
    planar_patches: int
    refined_edges: int
    attribute_note: str


def _protected_attributes(mesh, bm):
    weights = bm.verts.layers.deform.active
    custom = [item.name for item in mesh.attributes
              if not item.name.startswith(".") and item.name not in _CORE_ATTRIBUTES]
    if mesh.shape_keys:
        return "Shape keys"
    if mesh.has_custom_normals:
        return "Custom normals"
    if mesh.uv_layers:
        return "UV layers"
    if weights and any(len(vert[weights]) for vert in bm.verts):
        return "Vertex group weights"
    if custom:
        return f"Custom attribute {custom[0]}"
    return ""


def _validate_shell(bm):
    if not bm.faces:
        raise ValueError("The working mesh needs faces that enclose a solid.")
    if any(not edge.is_manifold for edge in bm.edges):
        raise ValueError("The working mesh still has open or non-manifold edges. Repair holes or adjust the weld tolerance.")
    if any(not edge.is_contiguous for edge in bm.edges):
        raise ValueError("The working mesh has inconsistent face normals. Recalculate normals before preparing it.")
    if any(not vertex.is_manifold for vertex in bm.verts):
        raise ValueError("The working mesh has a loose or non-manifold vertex.")
    if abs(bm.calc_volume(signed=True)) < 1e-8:
        raise ValueError("The working mesh does not enclose a measurable volume.")


def _weld_boundaries(bm, distance, feature_layer):
    if distance <= 0:
        return 0
    boundary = [vertex for vertex in bm.verts if vertex.is_boundary]
    if not boundary:
        return 0
    target = bmesh.ops.find_doubles(bm, verts=boundary, dist=distance)["targetmap"]
    if not target:
        return 0
    if any((vertex.co - survivor.co).length > distance * (1.0 + 1e-6)
           for vertex, survivor in target.items()):
        raise ValueError("The seam weld would move a vertex beyond the requested tolerance.")
    features = []
    if feature_layer:
        for edge in bm.edges:
            if edge[feature_layer]:
                a, b = (target.get(vertex, vertex) for vertex in edge.verts)
                if a == b:
                    raise ValueError("The weld tolerance would collapse a marked beam edge.")
                features.append((a, b))
    count = len(bm.verts)
    bmesh.ops.weld_verts(bm, targetmap=target)
    for pair in features:
        edge = bm.edges.get(pair)
        if edge is None:
            raise ValueError("A marked beam edge could not be retained during seam welding.")
        edge[feature_layer] = True
    return count - len(bm.verts)


def _barrier(edge, feature_layer):
    return edge.seam or not edge.smooth or (feature_layer is not None and edge[feature_layer])


def _orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _separated(a, b, c, d):
    x, y = _orientation(a, b, c), _orientation(a, b, d)
    tolerance = 1e-8
    return min(x, y) > tolerance or max(x, y) < -tolerance


def _simple_outline(outline, normal):
    # Project along the dominant normal component and check candidate intersections.
    depth_axis = max(range(3), key=lambda axis: abs(normal[axis]))
    u, v = (axis for axis in range(3) if axis != depth_axis)
    points = [(vertex.co[u], vertex.co[v]) for vertex in outline]
    count = len(points)
    boxes = []
    for i, a in enumerate(points):
        b = points[(i + 1) % count]
        c = points[(i + 2) % count]
        if a == b:
            return False
        if abs(_orientation(a, b, c)) <= 1e-8 and sum(
            (middle - start) * (end - middle) for start, middle, end in zip(a, b, c)
        ) < 0:
            return False
        boxes.append((min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]), i))
    sweep = []
    for low, high, bottom, top, i in sorted(boxes):
        sweep = [box for box in sweep if box[0] >= low]
        a, b = points[i], points[(i + 1) % count]
        for _, other_bottom, other_top, j in sweep:
            if (i - j) % count in {1, count - 1} or top < other_bottom or other_top < bottom:
                continue
            c, d = points[j], points[(j + 1) % count]
            if not (_separated(a, b, c, d) or _separated(c, d, a, b)):
                return False
        sweep.append((high, bottom, top, i))
    return True


def _disk_patch(faces, normal, feature_layer):
    counts = Counter(edge for face in faces for edge in face.edges)
    if any(num == 2 and _barrier(edge, feature_layer) for edge, num in counts.items()):
        return False
    vertices = {vertex for edge in counts for vertex in edge.verts}
    if len(vertices) - len(counts) + len(faces) != 1:
        return False
    adjacency = defaultdict(list)
    for edge, num in counts.items():
        if num == 1:
            a, b = edge.verts
            adjacency[a].append(b)
            adjacency[b].append(a)
    if len(adjacency) < 3 or any(len(links) != 2 for links in adjacency.values()):
        return False
    start = next(iter(adjacency))
    previous, current = start, adjacency[start][0]
    outline = [start]
    while current != start:
        outline.append(current)
        a, b = adjacency[current]
        previous, current = current, a if b == previous else b
    return len(outline) == len(adjacency) and _simple_outline(outline, normal)


def _planar_groups(bm, plane_mm, plane_angle, face_layer, feature_layer):
    cosine = cos(plane_angle)
    visited = set()
    for seed in bm.faces:
        if seed in visited:
            continue
        normal = seed.normal.copy()
        origin = seed.verts[0].co
        mark = bool(seed[face_layer]) if face_layer else False
        region = [seed]
        visited.add(seed)
        for face in region:
            for edge in face.edges:
                if _barrier(edge, feature_layer):
                    continue
                a, b = edge.link_faces
                neighbor = b if a == face else a
                if (neighbor in visited or neighbor.material_index != seed.material_index
                        or neighbor.smooth != seed.smooth or neighbor.normal.dot(normal) < cosine
                        or (face_layer and bool(neighbor[face_layer]) != mark)):
                    continue
                if all(abs((vertex.co - origin).dot(normal)) <= plane_mm for vertex in neighbor.verts):
                    visited.add(neighbor)
                    region.append(neighbor)
        if len(region) > 1 and _disk_patch(region, normal, feature_layer):
            yield region, mark


def _consolidate(bm, plane_mm, plane_angle, face_layer, feature_layer):
    # Dissolve vertex-disjoint patches together to avoid a full-mesh operator setup per patch.
    batches = []
    vertex_batches = defaultdict(int)
    for region, mark in _planar_groups(bm, plane_mm, plane_angle, face_layer, feature_layer):
        vertices = {vertex for face in region for vertex in face.verts}
        occupied = 0
        for vertex in vertices:
            occupied |= vertex_batches[vertex]
        available = ~occupied & (occupied + 1)
        batch_index = available.bit_length() - 1
        if batch_index == len(batches):
            batches.append([])
        batches[batch_index].append((region, mark))
        for vertex in vertices:
            vertex_batches[vertex] |= available

    removed = patches = 0
    for batch in batches:
        all_faces = []
        boundaries = []
        for region, mark in batch:
            members = set(region)
            edge, outside = next(
                (edge, neighbor) for face in region for edge in face.edges
                for neighbor in edge.link_faces if neighbor not in members
            )
            boundaries.append((edge, outside, region[0].material_index, region[0].smooth, mark))
            all_faces.extend(region)
        merged = bmesh.ops.dissolve_faces(bm, faces=all_faces, use_verts=False)["region"]
        if len(merged) != len(batch):
            raise ValueError("Some planar patches could not be merged safely.")
        for edge, outside, material, smooth, mark in boundaries:
            face = next(face for face in edge.link_faces if face != outside)
            face.material_index, face.smooth = material, smooth
            if face_layer:
                face[face_layer] = mark
        removed += len(all_faces) - len(batch)
        patches += len(batch)
    return removed, patches


def _triangulate(bm):
    polygons = [face for face in bm.faces if len(face.verts) != 3]
    if polygons:
        bmesh.ops.triangulate(bm, faces=polygons, quad_method="BEAUTY", ngon_method="BEAUTY")


def _validate_feature_refinement(bm, feature_layer, lineage, segments):
    intervals = defaultdict(list)
    for edge in bm.edges:
        identifier = edge[lineage]
        edge[feature_layer] = False
        if not identifier:
            continue
        a, direction = segments[identifier - 1]
        length_squared = direction.length_squared
        t1, t2 = sorted((vertex.co - a).dot(direction) / length_squared for vertex in edge.verts)
        tol = 2e-4
        if t1 < -tol or t2 > 1.0 + tol:
            continue
        if max((vertex.co - a).cross(direction).length_squared
               for vertex in edge.verts) > tol * tol * length_squared:
            continue
        edge[feature_layer] = True
        intervals[identifier].append((t1, t2))
    for identifier in range(1, len(segments) + 1):
        coverage = 0.0
        for start, end in sorted(intervals[identifier]):
            if start > coverage + 2e-4:
                break
            coverage = max(coverage, end)
        if coverage < 1.0 - 2e-4:
            raise ValueError("A marked beam edge could not be retained during refinement.")
    bm.edges.layers.int.remove(lineage)


def _refine(bm, triangulate, max_edge_mm, face_layer, feature_layer):
    if not triangulate and max_edge_mm <= 0:
        return 0
    face_area = sum(face.calc_area() for face in bm.faces if face[face_layer]) if face_layer else 0.0
    segments = []
    if feature_layer:
        lineage = bm.edges.layers.int.new("_lattice_edge_lineage")
        for edge in bm.edges:
            if edge[feature_layer]:
                a, b = (vertex.co.copy() for vertex in edge.verts)
                if (b - a).length_squared <= 0:
                    raise ValueError("A marked beam edge has no measurable length.")
                segments.append((a, b - a))
                edge[lineage] = len(segments)
    if max_edge_mm > 0 and sum(len(face.verts) - 2 for face in bm.faces) > _MAX_REFINED_FACES:
        raise ValueError("The working mesh already exceeds the 500,000-triangle refinement budget.")
    _triangulate(bm)
    refined = 0
    if max_edge_mm > 0:
        for _ in range(_MAX_SPLIT_ROUNDS):
            long_edges = [edge for edge in bm.edges if edge.calc_length() > max_edge_mm * (1.0 + 1e-6)]
            if not long_edges:
                break
            if len(bm.faces) + 2 * len(long_edges) > _MAX_REFINED_FACES:
                raise ValueError("Refinement would exceed 500,000 triangles. Increase the maximum edge length.")
            bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
            _triangulate(bm)
            if len(bm.faces) > _MAX_REFINED_FACES:
                raise ValueError("Refinement would exceed 500,000 triangles. Increase the maximum edge length.")
            refined += len(long_edges)
        if any(edge.calc_length() > max_edge_mm * (1.0 + 1e-6) for edge in bm.edges):
            raise ValueError("Refinement could not reach the requested edge length. Increase the maximum edge length.")
    if feature_layer:
        _validate_feature_refinement(bm, feature_layer, lineage, segments)
    if face_layer:
        current = sum(face.calc_area() for face in bm.faces if face[face_layer])
        if abs(current - face_area) > max(1e-4, face_area * 1e-5):
            raise ValueError("The marked face area could not be retained during refinement.")
    return refined


def prepare_mesh(source_mesh, local_to_mm, *, weld_mm=0.001, retessellate=True,
                 planar_mm=0.002, planar_angle=radians(1.0), triangulate=False, max_edge_mm=0.0):
    """Return a working mesh and report, using millimeters for all geometric tolerances."""
    parameters = (weld_mm, planar_mm, planar_angle, max_edge_mm)
    if not all(isfinite(value) and value >= 0 for value in parameters) or planar_angle > radians(15):
        raise ValueError("Mesh preparation needs finite nonnegative tolerances and a planar angle at most 15 degrees.")
    matrix = local_to_mm.to_3x3()
    if not all(isfinite(value) for row in matrix for value in row):
        raise ValueError("The working mesh has a nonfinite transform.")
    try:
        inverse = matrix.inverted()
    except ValueError as exc:
        raise ValueError("The working mesh has a singular transform. Apply a nonzero scale first.") from exc
    bm = bmesh.new()
    output = None
    try:
        bm.from_mesh(source_mesh)
        originals = {vertex: vertex.co.copy() for vertex in bm.verts}
        for vertex in bm.verts:
            vertex.co = matrix @ vertex.co
        face_layer = bm.faces.layers.bool.get(_FACE_MARK)
        feature_layer = bm.edges.layers.bool.get(_EDGE_MARK)
        protected = _protected_attributes(source_mesh, bm)
        if protected:
            _validate_shell(bm)
            output = source_mesh.copy()
            note = f"{protected} retained. Topology was kept because those data are tied to the source tessellation."
            count = len(source_mesh.polygons)
            return output, PreparationReport(count, count, 0, 0, 0, 0, note)

        welded = _weld_boundaries(bm, weld_mm, feature_layer)
        bm.normal_update()
        _validate_shell(bm)
        merged, patches = _consolidate(bm, planar_mm, planar_angle, face_layer, feature_layer) if retessellate else (0, 0)
        refined = _refine(bm, triangulate, max_edge_mm, face_layer, feature_layer)
        _validate_shell(bm)
        for vertex in bm.verts:
            original = originals.get(vertex)
            vertex.co = original if original is not None else inverse @ vertex.co

        output = source_mesh.copy()
        bm.to_mesh(output)
        output.update()
        return output, PreparationReport(
            len(source_mesh.polygons), len(output.polygons), welded, merged, patches, refined,
            "Face and beam-edge marks retained." if face_layer or feature_layer else "No preparation marks on source.",
        )
    except Exception:
        if output is not None:
            bpy.data.meshes.remove(output)
        raise
    finally:
        bm.free()
