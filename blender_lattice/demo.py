"""Generate the curved padding blank used by the lattice demo."""

from math import ceil, cos, exp, hypot, pi, sin

import bpy


# From the collar center down the right edge to the lower center, in millimeters.
_RIGHT_OUTLINE = (
    (0, 114), (32, 116), (57, 140), (92, 153), (132, 150),
    (162, 137), (178, 114), (174, 89), (155, 67), (147, 46),
    (155, 12), (154, -29), (145, -77), (130, -120), (110, -148),
    (78, -157), (42, -156), (0, -151),
)
_FACE_RINGS = 17
_EDGE_STEPS = 12
_EDGE_ROLL_MM = 4.5
_PRESERVE_ATTRIBUTE = "lattice_preserve"


def _catmull_rom(a, b, c, d, t):
    return 0.5 * (
        2 * b + (-a + c) * t
        + (2 * a - 5 * b + 4 * c - d) * t**2
        + (-a + 3 * b - 3 * c + d) * t**3
    )


def _outline_points():
    """Sample the symmetrical outline counterclockwise as seen from the front."""
    left = [(-x, z) for x, z in _RIGHT_OUTLINE[1:-1]]
    controls = [_RIGHT_OUTLINE[0], *left, _RIGHT_OUTLINE[-1], *_RIGHT_OUTLINE[-2:0:-1]]
    points = []
    for index, start in enumerate(controls):
        previous = controls[index - 1]
        end = controls[(index + 1) % len(controls)]
        following = controls[(index + 2) % len(controls)]
        steps = max(2, ceil(hypot(end[0] - start[0], end[1] - start[1]) / 7))
        for step in range(steps):
            t = step / steps
            points.append(tuple(
                _catmull_rom(a, b, c, d, t)
                for a, b, c, d in zip(previous, start, end, following)
            ))
    return points


def _depth_profile(x, z):
    """Return mid-surface depth and front-to-back thickness in millimeters."""
    width = x / 180
    height = z / 160
    sternum = exp(-((x / 47)**2 + ((z - 32) / 106)**2))
    chest = exp(-((x / 95)**2 + ((z - 45) / 90)**2))
    lower_lip = exp(-((z + 134) / 24)**2)
    midpoint = 50 * width**2 + 16 * width**4 + 10 * height**2 - 7 * sternum
    thickness = 36 + 6 * chest - 5 * width**2 - 3 * height**2 + 3 * lower_lip
    return midpoint, thickness


def _breastplate_mesh():
    outline = _outline_points()
    radii = [hypot(x, z) for x, z in outline]
    ring_size = len(outline)
    positions = []
    faces = []
    preserve = []

    def append_face(vertices, exterior):
        faces.append(vertices)
        if exterior:
            count = len(vertices)
            x = sum(positions[index][0] for index in vertices) / count
            z = sum(positions[index][2] for index in vertices) / count
            preserve.append(z < -125 + 12 * (x / 120)**2)
        else:
            preserve.append(False)

    def append_ring(fraction, inset, depth):
        start = len(positions)
        for (outline_x, outline_z), radius in zip(outline, radii):
            scale = fraction * (1 - inset / radius)
            x, z = outline_x * scale, outline_z * scale
            midpoint, thickness = _depth_profile(x, z)
            positions.append((x, midpoint + depth * thickness / 2, z))
        return start

    midpoint, thickness = _depth_profile(0, 0)
    positions.append((0, midpoint - thickness / 2, 0))
    front = [(i / _FACE_RINGS, _EDGE_ROLL_MM, -1)
             for i in range(1, _FACE_RINGS + 1)]
    edge = []
    for i in range(1, _EDGE_STEPS):
        angle = pi * i / _EDGE_STEPS
        edge.append((1, _EDGE_ROLL_MM * (1 - sin(angle)), -cos(angle)))
    back = [(fraction, inset, 1) for fraction, inset, _ in reversed(front)]
    rings = front + edge + back

    previous = None
    previous_depth = -1
    for fraction, inset, depth in rings:
        current = append_ring(fraction, inset, depth)
        exterior = (previous_depth + depth) < 0
        for i in range(ring_size):
            following = (i + 1) % ring_size
            if previous is None:
                append_face((0, current + i, current + following), exterior)
            else:
                append_face((previous + i, current + i, current + following,
                             previous + following), exterior)
        previous, previous_depth = current, depth

    rear_center = len(positions)
    positions.append((0, midpoint + thickness / 2, 0))
    for i in range(ring_size):
        following = (i + 1) % ring_size
        append_face((previous + i, rear_center, previous + following), False)

    return positions, faces, preserve


def create_breastplate(collection, units_per_mm=0.001):
    """Add a closed breastplate blank to collection and return the Blender mesh object."""
    if units_per_mm <= 0:
        raise ValueError("Units per millimeter must be positive.")
    positions, faces, preserve = _breastplate_mesh()
    positions = [tuple(value * units_per_mm for value in vertex) for vertex in positions]
    mesh = bpy.data.meshes.new("Breastplate padding volume")
    mesh.from_pydata(positions, [], faces)
    mesh.update()
    mask = mesh.attributes.new(name=_PRESERVE_ATTRIBUTE, type="BOOLEAN", domain="FACE")
    mask.data.foreach_set("value", preserve)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    obj = bpy.data.objects.new("Humanoid Breastplate - Padding Blank", mesh)
    obj.color = (0.19, 0.32, 0.38, 1.0)
    collection.objects.link(obj)
    return obj
