"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/test_surface_regions.py."""

from math import cos, radians, sin, tan
from pathlib import Path
from random import Random
import sys

import bpy


script = Path(__file__).resolve()
if script.with_name("surface_regions.py").is_file():
    sys.path.insert(0, str(script.parent))
    from surface_regions import linked_surface_faces
else:
    sys.path.insert(0, str(script.parents[1]))
    from blender_lattice.surface_regions import linked_surface_faces


def make_mesh(name, points, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    return mesh


def two_planes(crease_degrees, noise):
    """Make a shared-edge crease with irregular triangles and localized height noise."""
    rows, columns, crease_column = 9, 13, 8
    rand = Random(42)
    points = []
    for row in range(rows):
        for column in range(columns):
            x, y = float(column), float(row)
            if 0 < column < crease_column and 0 < row < rows - 1:
                x += rand.uniform(-0.19, 0.19)
                y += rand.uniform(-0.19, 0.19)
            if column < crease_column:
                z = rand.uniform(-noise, noise)
            else:
                z = tan(radians(crease_degrees)) * (x - crease_column)
            points.append((x, y, z))

    faces, near = [], set()
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            b, c, d = a + 1, a + columns + 1, a + columns
            if column < crease_column:
                near.update((len(faces), len(faces) + 1))
            if (row + column) % 2:
                faces.extend(((a, b, d), (b, c, d)))
            else:
                faces.extend(((a, b, c), (a, c, d)))
    return make_mesh("Tessellated planes", points, faces), near


def check_noisy_surface():
    mesh, near = two_planes(45.0, 0.08)
    seed = 2 * (2 * 12 + 3)
    strict = linked_surface_faces(mesh, seed, radians(4))
    smooth = linked_surface_faces(mesh, seed, radians(4), smoothing=radians(12))
    print(f"Noisy region: {len(strict)} faces raw, {len(smooth)} smoothed, {len(near)} expected")
    assert len(strict) < len(near) * 0.7, "Fixture should include obstructive normal noise"
    assert len(smooth) >= len(near) * 0.95
    assert smooth <= near, "Smoothing crossed the hard adjoining plane"
    for start in near:
        narrow = linked_surface_faces(mesh, start, radians(4), smoothing=radians(12))
        wider = linked_surface_faces(mesh, start, radians(6), smoothing=radians(12))
        assert narrow <= wider <= near, "Relaxing the angle split or leaked a region"


def check_coherent_shallow_crease():
    mesh, near = two_planes(8.0, 0.0)
    seed = 2 * (2 * 12 + 3)
    assert linked_surface_faces(mesh, seed, radians(3.5), smoothing=radians(12)) == near
    assert linked_surface_faces(mesh, seed, radians(10), smoothing=radians(12)) == set(range(len(mesh.polygons)))
    print("PASS: coherent 8-degree crease separates at low angle and joins at a higher angle")


def check_barriers():
    mesh = make_mesh(
        "Three faces on one edge",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0)],
        [(0, 1, 2), (1, 0, 3), (0, 1, 4)],
    )
    assert linked_surface_faces(mesh, 0, radians(15), smoothing=radians(12)) == {0}

    mesh = make_mesh(
        "Two faces and sharp edge",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 1, 2), (0, 2, 3)],
    )
    shared = next(edge.index for edge in mesh.edges if set(edge.vertices) == {0, 2})
    sharp = mesh.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    sharp.data[shared].value = True
    assert linked_surface_faces(mesh, 0, radians(15)) == {0, 1}
    assert linked_surface_faces(mesh, 0, radians(15), smoothing=radians(12)) == {0}
    print("PASS: imported-mode sharp edges and non-manifold barriers")


def check_cumulative_bend():
    points = [
        (cos(radians(deg)), y, sin(radians(deg)))
        for deg in range(0, 100, 20) for y in (0.0, 1.0)
    ]
    faces = []
    for i in range(0, 8, 2):
        faces.extend(((i, i + 2, i + 3), (i, i + 3, i + 1)))
    mesh = make_mesh("Faceted 80-degree bend", points, faces)
    assert linked_surface_faces(mesh, 0, radians(25)) == {0, 1, 2, 3}
    assert linked_surface_faces(mesh, 0, radians(25), smoothing=radians(12)) < set(range(8))
    print("PASS: cumulative bend remains bounded relative to seed")


if __name__ == "__main__":
    check_noisy_surface()
    check_coherent_shallow_crease()
    check_barriers()
    check_cumulative_bend()
