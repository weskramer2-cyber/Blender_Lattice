"""Pick and mark solid patches or stock edges directly in the 3D View."""

from contextlib import suppress
from math import cos

import bpy
from bpy.props import EnumProperty
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import preview
from .feature_edges import set_edge_marks
from .solid_faces import PRESERVE_ATTRIBUTE


def linked_face_indices(mesh, seed_index, angle, normal_matrix=None):
    """Find edge-connected faces within the angle of their neighbors and the seed."""
    if not 0 <= seed_index < len(mesh.polygons):
        raise ValueError("The selected face is no longer part of the source mesh.")

    loops = mesh.loops
    faces = mesh.polygons
    edge_faces = [[] for _ in mesh.edges]
    for face in faces:
        for loop_index in face.loop_indices:
            edge_faces[loops[loop_index].edge_index].append(face.index)

    normals = [face.normal.copy() for face in faces]
    if normal_matrix is not None:
        normals = [(normal_matrix @ normal).normalized() for normal in normals]
    seed = normals[seed_index]
    cutoff = cos(angle) - 1e-6
    linked = {seed_index}
    pending = [seed_index]
    while pending:
        index = pending.pop()
        for loop_index in faces[index].loop_indices:
            neighbors = edge_faces[loops[loop_index].edge_index]
            if len(neighbors) != 2:
                continue
            adjacent = neighbors[0] if neighbors[1] == index else neighbors[1]
            if adjacent not in linked and normals[adjacent].length_squared > 0.0 and (
                seed.dot(normals[adjacent]) >= cutoff
                and normals[index].dot(normals[adjacent]) >= cutoff
            ):
                linked.add(adjacent)
                pending.append(adjacent)
    return linked


def set_face_marks(mesh, face_indices, marked=True):
    """Change explicit FACE flags and return the number that changed."""
    indices = set(face_indices)
    if not indices:
        return 0
    if min(indices) < 0 or max(indices) >= len(mesh.polygons):
        raise ValueError("One or more selected faces are no longer part of the source mesh.")

    mask = mesh.attributes.get(PRESERVE_ATTRIBUTE)
    if mask is None:
        if not marked:
            return 0
        mask = mesh.attributes.new(PRESERVE_ATTRIBUTE, "BOOLEAN", "FACE")
    elif mask.domain != "FACE" or mask.data_type != "BOOLEAN":
        raise ValueError(f"Rename the existing {PRESERVE_ATTRIBUTE} attribute before marking faces.")

    count = 0
    for index in indices:
        flag = mask.data[index]
        if flag.value != marked:
            flag.value = marked
            count += 1
    if count:
        mesh.update()
    return count


def _contains(region, x, y):
    return (
        region.width > 1 and region.height > 1
        and region.x <= x < region.x + region.width
        and region.y <= y < region.y + region.height
    )


def _area_is_open(window, area):
    return window.screen is not None and any(candidate == area for candidate in window.screen.areas)


def _view_at(area, event):
    """Find the 3D window under the cursor, given the operator began in its sidebar."""
    x, y = event.mouse_x, event.mouse_y
    space = area.spaces.active
    for region in area.regions:
        if region.type == "UI" and space.show_region_ui and _contains(region, x, y):
            return None
        if region.type == "TOOLS" and space.show_region_toolbar and _contains(region, x, y):
            return None
    for region in area.regions:
        if region.type == "WINDOW" and _contains(region, x, y):
            view = getattr(region, "data", None) or space.region_3d
            return region, view, Vector((x - region.x, y - region.y))
    return None


def _ray_face(tree, region, view, mouse, inverse, clamp):
    origin = view3d_utils.region_2d_to_origin_3d(region, view, mouse, clamp=clamp)
    direction = view3d_utils.region_2d_to_vector_3d(region, view, mouse)
    local_direction = (inverse.to_3x3() @ direction).normalized()
    _, _, index, _ = tree.ray_cast(inverse @ origin, local_direction)
    return index


def _distance_squared(point, start, end):
    delta = end - start
    if delta.length_squared == 0.0:
        return (point - start).length_squared
    factor = max(0.0, min(1.0, (point - start).dot(delta) / delta.length_squared))
    return (point - start - factor * delta).length_squared


def _closest_edge(mesh, matrix, region, view, mouse, pixel_limit, faces):
    edge_indices = {
        mesh.loops[loop_index].edge_index
        for index in faces
        for loop_index in mesh.polygons[index].loop_indices
    }
    closest = None
    distance_limit = pixel_limit ** 2
    for index in sorted(edge_indices):
        a, b = mesh.edges[index].vertices
        start, end = (
            view3d_utils.location_3d_to_region_2d(region, view, matrix @ mesh.vertices[vertex].co)
            for vertex in (a, b)
        )
        if start is not None and end is not None:
            distance = _distance_squared(mouse, start, end)
            if distance < distance_limit:
                distance_limit, closest = distance, index
    return closest


def _pick(source, target, region, view, mouse, pixel_limit):
    mesh = source.data
    polygons = [tuple(face.vertices) for face in mesh.polygons]
    vertices = [vertex.co.copy() for vertex in mesh.vertices]
    tree = BVHTree.FromPolygons(vertices, polygons)
    matrix = source.matrix_world
    inverse = matrix.inverted_safe()
    clamp = max(
        1.0, source.dimensions.length + (matrix.translation - view.view_location).length + view.view_distance
    )

    index = _ray_face(tree, region, view, mouse, inverse, clamp)
    if target == "FACE":
        return index

    # Pixels on either side of a silhouette can still be close enough to pick its edge.
    faces = {index} if index is not None else set()
    offset = pixel_limit * 0.45
    for dx, dy in ((-offset, 0), (offset, 0), (0, -offset), (0, offset)):
        nearby = _ray_face(tree, region, view, mouse + Vector((dx, dy)), inverse, clamp)
        if nearby is not None:
            faces.add(nearby)
    return _closest_edge(mesh, matrix, region, view, mouse, pixel_limit, faces)


class LATTICE_OT_pick_solid_region(bpy.types.Operator):
    bl_idname = "lattice.pick_solid_region"
    bl_label = "Pick on Solid"
    bl_description = "Click the source to mark a region, Shift-click to reverse the action, Esc to finish"
    bl_options = {"REGISTER", "UNDO"}

    target: EnumProperty(
        items=(("FACE", "Face", "Choose an angle-linked face region"),
               ("EDGE", "Edge", "Choose a mesh edge to keep as a beam")),
        default="FACE",
    )
    action: EnumProperty(
        items=(("ADD", "Add", "Mark the clicked face region or edge"),
               ("REMOVE", "Remove", "Clear the explicit mark at the clicked face region or edge")),
        default="ADD",
    )

    @classmethod
    def poll(cls, context):
        source = context.active_object
        return (
            context.window is not None
            and context.mode == "OBJECT"
            and context.area is not None
            and context.area.type == "VIEW_3D"
            and source is not None
            and source.type == "MESH"
            and source.is_editable
            and source.data.is_editable
            and not isinstance(source.get("lattice_source_object"), bpy.types.Object)
            and bool(source.data.polygons)
            and not any(operator.bl_idname in {cls.bl_idname, cls.__name__}
                        for operator in context.window.modal_operators)
        )

    def invoke(self, context, event):
        self._source = context.active_object
        self._area = context.area
        self._window = context.window
        self._workspace = context.workspace
        self._changed = False
        noun = "a face region" if self.target == "FACE" else "an edge"
        click_action, shift_action = ("mark", "clear") if self.action == "ADD" else ("clear", "mark")
        try:
            self._workspace.status_text_set(
                f"Click {noun} to {click_action} · Shift-click to {shift_action} · Esc or right-click to finish"
            )
            self._window.cursor_modal_set("CROSSHAIR")
            if context.window_manager.modal_handler_add(self):
                self._area.tag_redraw()
                return {"RUNNING_MODAL"}
        except (ReferenceError, RuntimeError, TypeError) as error:
            self.report({"WARNING"}, f"Could not start picking. {error}")
        return self._finish()

    def _finish(self):
        self.cancel(None)
        return {"FINISHED"} if self._changed else {"CANCELLED"}

    def cancel(self, context):
        window, self._window = getattr(self, "_window", None), None
        if window is None:
            return
        with suppress(ReferenceError, RuntimeError):
            window.cursor_modal_restore()
        with suppress(ReferenceError, RuntimeError):
            self._workspace.status_text_set(None)
        with suppress(ReferenceError, RuntimeError):
            if _area_is_open(window, self._area):
                self._area.tag_redraw()

    def modal(self, context, event):
        try:
            return self._handle_event(context, event)
        except (AttributeError, ReferenceError, RuntimeError, TypeError) as error:
            result = self._finish()
            self.report({"WARNING"}, f"Picking ended. {error}")
            return result

    def _handle_event(self, context, event):
        if self._window is None:
            return {"CANCELLED"}
        source = self._source
        if (
            context.mode != "OBJECT" or context.active_object != source or source.hide_get()
            or not _area_is_open(self._window, self._area)
        ):
            return self._finish()
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER"}:
            return self._finish()
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}

        location = _view_at(self._area, event)
        if location is None:
            return {"PASS_THROUGH"}
        region, view, mouse = location
        try:
            pixel_limit = 12.0 * max(0.75, context.preferences.system.ui_scale)
            index = _pick(source, self.target, region, view, mouse, pixel_limit)
            if index is None:
                self.report({"INFO"}, "Click a visible source face." if self.target == "FACE" else "Click closer to a source mesh edge.")
                return {"RUNNING_MODAL"}

            marked = (self.action == "ADD") != event.shift
            if self.target == "FACE":
                normal_matrix = source.matrix_world.to_3x3().inverted_safe().transposed()
                angle = context.scene.lattice_settings.prepare_face_angle
                indices = linked_face_indices(source.data, index, angle, normal_matrix)
                count = set_face_marks(source.data, indices, marked)
            else:
                count = set_edge_marks(source.data, {index}, marked)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"RUNNING_MODAL"}

        if count:
            self._changed = True
            preview.invalidate(context)
            self._area.tag_redraw()
            noun = "face" if self.target == "FACE" else "edge"
            plural = "faces" if self.target == "FACE" else "edges"
            action = "Marked" if marked else "Cleared"
            self.report({"INFO"}, f"{action} {count:,} {noun if count == 1 else plural}.")
        return {"RUNNING_MODAL"}
