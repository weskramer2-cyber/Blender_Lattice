"""Check spherical projection, openings, preview, and bake on a dome shell."""

from math import cos, radians, sin, tau
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blender_lattice
from blender_lattice import preview
from blender_lattice.engine import prepare_lattice


_CENTER = Vector((13, -22, 9))
_RADII = (35.0, 42.0)
_RINGS = 18
_SLICES = 64
_RIM = radians(108)


def make_dome(context):
    vertices, faces, indices, boundary = [], [], {}, {}

    def vertex(ring, segment, side):
        key = ring, segment % _SLICES if ring else 0, side
        if key not in indices:
            polar, azimuth = _RIM * ring / _RINGS, tau * segment / _SLICES
            direction = Vector((sin(polar) * cos(azimuth), sin(polar) * sin(azimuth), cos(polar)))
            indices[key] = len(vertices)
            vertices.append((_CENTER + direction * _RADII[side]) / 1000.0)
        return indices[key]

    for ring in range(_RINGS):
        for segment in range(_SLICES):
            if 5 <= ring < 8 and 3 <= segment < 8:
                continue
            corners = [(ring, segment), (ring + 1, segment), (ring + 1, segment + 1)]
            if ring:
                corners.append((ring, segment + 1))
            outer = tuple(vertex(*corner, 1) for corner in corners)
            inner = tuple(vertex(*corner, 0) for corner in corners)
            faces.extend((outer, inner[::-1]))
            for i, a in enumerate(outer):
                j = (i + 1) % len(outer)
                b = outer[j]
                if boundary.pop((b, a), None) is None:
                    boundary[a, b] = (b, a, inner[i], inner[j])
    faces.extend(boundary.values())
    mesh = bpy.data.meshes.new("Perforated dome")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    source = bpy.data.objects.new("Perforated dome", mesh)
    context.collection.objects.link(source)
    source.location = (0.032, 0.025, -0.012)
    source.rotation_euler = (0.34, -0.28, 0.16)
    bpy.ops.object.select_all(action="DESELECT")
    source.select_set(True)
    context.view_layer.objects.active = source
    context.view_layer.update()
    return source


def check_grid(context, source, settings):
    plan = prepare_lattice(context, source, settings)
    grid = plan.grid
    assert (grid.center - _CENTER).length < 2.0, grid.center
    assert grid.pole.z > 0.98
    assert grid.ray_projected and grid.labels == ("R", "U", "V")
    assert plan.net_segments
    tested = 0
    for i in range(grid.counts[1] + 1):
        for j in range(grid.counts[2] + 1):
            start = grid.map((0, i, j))
            end = grid.map((grid.counts[0], i, j))
            if start is None:
                assert end is None
                continue
            assert ((start - grid.center).normalized() - (end - grid.center).normalized()).length < 1e-5
            assert (end - grid.center).length > (start - grid.center).length
            tested += 1
    assert tested > 20, tested

    inner = grid.map((0, *(-start / step for start, step in zip(grid.start, grid.angle_step))))
    assert inner is not None and (inner - grid.center).normalized().dot(grid.pole) > 0.999
    polar, azimuth = _RIM * 6.5 / _RINGS, tau * 5.5 / _SLICES
    hole = Vector((sin(polar) * cos(azimuth), sin(polar) * sin(azimuth), cos(polar))) * 38 + _CENTER
    direction = (hole - grid.center).normalized()
    angle = direction.angle(grid.pole)
    in_plane = (direction - direction.dot(grid.pole) * grid.pole).normalized()
    assert grid.column(angle * in_plane.dot(grid.u), angle * in_plane.dot(grid.v)) is None

    settings.spherical_pole = "-Z"
    try:
        prepare_lattice(context, source, settings)
    except ValueError as error:
        assert "wraps behind the projection" in str(error), error
    else:
        raise AssertionError("A projection pointed into the opening must detect the antipode.")
    settings.spherical_pole = "AUTO"
    settings.spherical_offset_mm = (1.0, -2.0, 0.5)
    shifted = prepare_lattice(context, source, settings).grid
    assert (shifted.center - grid.center - Vector(settings.spherical_offset_mm)).length < 1e-5
    settings.spherical_offset_mm = (0.0, 0.0, 0.0)
    print(f"PASS fitted dome center, {tested} radial columns, crown without a seam, and open perforation", flush=True)


def check_preview_and_bake(context, source, settings):
    settings.preview_mode = "GRID"
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview.preview_state(context, source)
    assert not stale and state.spherical_center is not None
    assert state.geometries["grid"].size and state.geometries["depth"].size

    settings.grid_spin = radians(18)
    assert preview.preview_state(context, source)[1]
    settings.preview_mode = "BEAMS"
    assert bpy.ops.lattice.preview() == {"FINISHED"}
    state, stale = preview.preview_state(context, source)
    assert not stale and state.geometries["beams"].size and state.geometries["net"].size

    assert bpy.ops.lattice.generate() == {"FINISHED"}
    result = context.active_object
    assert result.get("lattice_source_object") == source
    mesh = bmesh.new()
    try:
        mesh.from_mesh(result.data)
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert all(vertex.is_manifold for vertex in mesh.verts)
        assert mesh.calc_volume(signed=True) > 0
    finally:
        mesh.free()
    print(f"PASS grid and beam previews plus {len(result.data.polygons):,}-face closed bake", flush=True)


def main():
    blender_lattice.register()
    try:
        context = bpy.context
        context.scene.unit_settings.system = "METRIC"
        context.scene.unit_settings.scale_length = 1.0
        source = make_dome(context)
        settings = context.scene.lattice_settings
        settings.workflow_step = "LATTICE"
        settings.auto_preview = False
        settings.mapping = "SPHERICAL"
        settings.cell = "BCC"
        settings.cell_size_mm = 14.0
        settings.diameter_mm = 2.8
        settings.net_diameter_mm = 2.4
        settings.mesh_method = "DENSE"
        settings.preserve_depth_mm = 0.0
        check_grid(context, source, settings)
        check_preview_and_bake(context, source, settings)
    finally:
        blender_lattice.unregister()


if __name__ == "__main__":
    main()
