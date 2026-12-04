"""Find solid-face marks from a stock mesh's imported materials or colors."""

import numpy as np


_COLOR_TYPES = {"BYTE_COLOR", "FLOAT_COLOR"}
_COLOR_DOMAINS = {"POINT", "CORNER", "FACE"}
# Blender's float sRGB conversion rounds by less than a fraction of a byte.
_COLOR_EPSILON = 1e-4


def material_face_indices(mesh, source, name):
    """Return polygons using the named material, including object-level overrides."""
    if not name:
        raise ValueError("Choose an imported material.")

    slots = [
        index for index, slot in enumerate(source.material_slots)
        if slot.material is not None and slot.material.name == name
    ]
    if not slots:
        raise ValueError(f"The stock has no material named {name!r}.")

    indices = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", indices)
    return set(map(int, np.flatnonzero(np.isin(indices, slots))))


def color_face_indices(mesh, attribute_name, target_color, tolerance):
    """Match every paint sample on a polygon by display sRGB, ignoring alpha."""
    if not attribute_name:
        raise ValueError("Choose an imported color attribute.")

    attribute = mesh.attributes.get(attribute_name)
    if attribute is None:
        raise ValueError(f"The stock has no color attribute named {attribute_name!r}.")
    if attribute.data_type not in _COLOR_TYPES or attribute.domain not in _COLOR_DOMAINS:
        raise ValueError("Choose an RGB color attribute on vertices, corners, or faces.")

    target = np.asarray(target_color, dtype=np.float32)
    if target.shape != (3,) or not np.isfinite(target).all() or ((target < 0) | (target > 1)).any():
        raise ValueError("Enter an sRGB color with three channels between 0 and 1.")
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("Enter a color tolerance between 0 and 1.")

    if not len(mesh.polygons):
        return set()

    colors = np.empty(4 * len(attribute.data), dtype=np.float32)
    attribute.data.foreach_get("color_srgb", colors)
    difference = np.abs(colors.reshape(-1, 4)[:, :3] - target)
    matches = (difference <= tolerance + _COLOR_EPSILON).all(axis=1)
    if attribute.domain != "FACE":
        if attribute.domain == "POINT":
            vertex_indices = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", vertex_indices)
            matches = matches[vertex_indices]
        starts = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        matches = np.logical_and.reduceat(matches, starts)

    return set(map(int, np.flatnonzero(matches)))
