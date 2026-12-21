"""Read independently imported surface sheets in the solid's millimeter frame."""

from dataclasses import dataclass
from math import isclose, isfinite

import bmesh


MILLIMETER_UNIT_SCALE = 0.001
_WELD_DISTANCE_MM = 0.0001


@dataclass(frozen=True)
class SurfacePatch:
    vertices: tuple
    faces: tuple
    triangles: tuple
    max_gap_mm: float


def _orient_components(mesh):
    """Make component face windings consistent and verify that each has a rim."""
    pending = set(mesh.faces)
    while pending:
        seed = pending.pop()
        flips = {seed: False}
        todo = [seed]
        has_boundary = False
        while todo:
            face = todo.pop()
            for loop in face.loops:
                if loop.edge.is_boundary:
                    has_boundary = True
                    continue
                for neighbor in loop.edge.link_loops:
                    other = neighbor.face
                    if other == face:
                        continue
                    flip = flips[face] ^ (loop.vert == neighbor.vert)
                    if other in flips:
                        if flips[other] != flip:
                            raise ValueError("The imported surfaces contain a non-orientable sheet.")
                        continue
                    pending.remove(other)
                    flips[other] = flip
                    todo.append(other)
        if not has_boundary:
            raise ValueError("The imported surface mesh must contain open sheets. A component is closed.")
        for face, flip in flips.items():
            if flip:
                face.normal_flip()
        yield tuple(flips)


def _alignment_tolerance(diagonal_mm):
    return min(0.35, max(0.05, 0.002 * diagonal_mm))


def read_surface_patch(context, stock, patch_object):
    """Read a separate surface mesh and orient its patches against the solid.

    Imported vertices and boundaries remain in place. Validation samples use
    nearest points only to measure fit and orient each independent component.
    """
    if patch_object.type != "MESH":
        raise ValueError("Choose a separate mesh object for the imported solid surfaces.")
    patch = patch_object.evaluated_get(context.evaluated_depsgraph_get())
    transform = stock.to_world.inverted() @ patch.matrix_world
    diagonal = stock.size.length
    tolerance = _alignment_tolerance(diagonal)
    mm_per_unit = context.scene.unit_settings.scale_length / MILLIMETER_UNIT_SCALE
    alternate_tolerance = tolerance
    if mm_per_unit > 1.0 and not isclose(mm_per_unit, 1.0, rel_tol=1e-6):
        # Compare the millimeter-import interpretation in the existing BVH frame.
        alternate_tolerance = _alignment_tolerance(diagonal / mm_per_unit) * mm_per_unit

    mesh = bmesh.new()
    try:
        mesh.from_mesh(patch.data)
        mesh.transform(transform)
        if not mesh.faces:
            raise ValueError("The imported surface mesh has no faces.")
        if any(not all(isfinite(value) for value in vertex.co) for vertex in mesh.verts):
            raise ValueError("The imported surface mesh has invalid coordinates.")
        # Separately tessellated exports can contain coincident triangle seams.
        bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=_WELD_DISTANCE_MM)
        if (not mesh.faces or any(not 1 <= len(edge.link_faces) <= 2 for edge in mesh.edges)
                or any(not vertex.link_faces or not vertex.is_manifold for vertex in mesh.verts)):
            raise ValueError("The imported surfaces have loose or non-manifold geometry.")

        components = tuple(_orient_components(mesh))
        component_ids = {face: index for index, component in enumerate(components) for face in component}
        scores = [0.0] * len(components)
        areas = [0.0] * len(components)
        max_gap = 0.0

        def stock_normal(point):
            nonlocal max_gap
            _, normal, _, distance = stock.tree.find_nearest(point, tolerance)
            if normal is None and alternate_tolerance > tolerance:
                _, normal, _, distance = stock.tree.find_nearest(point, alternate_tolerance)
            if normal is None:
                raise ValueError(
                    f"The imported surfaces must align with the solid within {tolerance:.2f} mm."
                    " Check their placement, orientation, and scale."
                )
            max_gap = max(max_gap, distance)
            return normal

        for vertex in mesh.verts:
            stock_normal(vertex.co)
        for edge in mesh.edges:
            stock_normal((edge.verts[0].co + edge.verts[1].co) * 0.5)
        for triangle in mesh.calc_loop_triangles():
            a, b, c = (loop.vert.co for loop in triangle)
            area_normal = (b - a).cross(c - a)
            area = area_normal.length
            if area <= 1e-10:
                raise ValueError("The imported surfaces contain degenerate faces.")
            normal = stock_normal((a + b + c) / 3.0)
            component_id = component_ids[triangle[0].face]
            scores[component_id] += area_normal.dot(normal)
            areas[component_id] += area

        for component, score, area in zip(components, scores, areas):
            if abs(score) < 0.25 * area:
                raise ValueError("An imported sheet does not follow the direction of the corresponding solid surface.")
            if score < 0.0:
                for face in component:
                    face.normal_flip()

        if max_gap > tolerance:
            raise ValueError(
                f"The surfaces fit within {max_gap / mm_per_unit:.3g} mm at 1 Blender unit per mm. "
                "For millimeter imports, click Use Millimeter Coordinates under Preview and Generate."
            )

        mesh.verts.index_update()
        return SurfacePatch(
            vertices=tuple(vertex.co.copy() for vertex in mesh.verts),
            faces=tuple(tuple(vertex.index for vertex in face.verts) for face in mesh.faces),
            triangles=tuple(tuple(loop.vert.index for loop in face) for face in mesh.calc_loop_triangles()),
            max_gap_mm=max_gap,
        )
    finally:
        mesh.free()
