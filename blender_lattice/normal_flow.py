"""Curved depth columns between a projected pair of solid surface hits."""

from math import atan2, sqrt

from mathutils import Vector
from mathutils.geometry import barycentric_transform


_CORNER_BLEND_DOT = 0.65
_MIN_DEPTH_COMPONENT = 1e-4
_SURFACE_TOLERANCE_MM = 2e-4
_INSIDE_SAMPLES = (0.04, 0.12, 0.25, 0.5, 0.75, 0.88, 0.96)
_BARYCENTRIC_AXES = tuple(Vector(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))


class NormalColumn:
    """A cubic column whose projected depth increases from front to back."""

    def __init__(self, front, back, direction, front_handle, back_handle, limited=False):
        self.front = front
        self.back = back
        self.direction = direction
        self.delta = back - front
        self.span = self.delta.dot(direction)
        self.front_handle = front_handle
        self.back_handle = back_handle
        self.limited = limited
        self._inset_mm = 0.0
        self._limits = (0.0, 1.0)

    def _point(self, t):
        if t <= 0.0:
            return self.front.copy()
        if t >= 1.0:
            return self.back.copy()
        rest = 1.0 - t
        return (
            self.front + self.front_handle * (3.0 * rest * rest * t)
            + (self.delta - self.back_handle) * (3.0 * rest * t * t)
            + self.delta * (t * t * t)
        )

    def _depth_parameter(self, depth):
        low, high = 0.0, 1.0
        for _ in range(14):
            mid = (low + high) * 0.5
            if (self._point(mid) - self.front).dot(self.direction) < depth:
                low = mid
            else:
                high = mid
        return (low + high) * 0.5

    def map(self, fraction, inset_mm=0.0):
        """Map a normalized depth, optionally insetting both net anchor planes."""
        inset = min(max(inset_mm, 0.0), 0.22 * self.span)
        if inset != self._inset_mm:
            self._limits = (
                (self._depth_parameter(inset), self._depth_parameter(self.span - inset))
                if inset else (0.0, 1.0)
            )
            self._inset_mm = inset
        low, high = self._limits
        return self._point(low + (high - low) * fraction)


class NormalFlow:
    """Smooth geometric normals within a surface and preserve sharp ridges."""

    def __init__(self, stock, direction):
        self.stock = stock
        self.direction = direction.normalized()
        self._corners = {}
        self._adjacent = [[] for _ in stock.vertices]
        self._face_normals = []
        for triangle in stock.triangles:
            a, b, c = (stock.vertices[index] for index in triangle)
            normal = (b - a).cross(c - a).normalized()
            self._face_normals.append(normal)
            for index, u, v in zip(triangle, (b - a, c - b, a - c), (c - a, a - b, b - c)):
                angle = atan2(u.cross(v).length, u.dot(v))
                self._adjacent[index].append((normal, angle))

    def _corner_normals(self, index):
        if index not in self._corners:
            face = self._face_normals[index]
            corners = []
            for vertex in self.stock.triangles[index]:
                blended = Vector((0.0, 0.0, 0.0))
                for normal, angle in self._adjacent[vertex]:
                    if normal.dot(face) >= _CORNER_BLEND_DOT:
                        blended += angle * normal
                corners.append(blended.normalized() if blended.length_squared else face)
            self._corners[index] = corners
        return self._corners[index]

    def _forward_normal(self, hit):
        point, face, triangle = hit[:3]
        corners = self._corner_normals(triangle)
        positions = (self.stock.vertices[index] for index in self.stock.triangles[triangle])
        weights = barycentric_transform(point, *positions, *_BARYCENTRIC_AXES)
        smooth = (corners[0] * weights.x + corners[1] * weights.y + corners[2] * weights.z).normalized()
        direction = self.direction
        sign = 1.0 if face.dot(direction) > 0 else -1.0
        forward = smooth * sign
        if forward.dot(direction) <= _MIN_DEPTH_COMPONENT or forward.dot(face * sign) <= 0:
            forward = face * sign
            return (forward if forward.dot(direction) > 0 else direction), True
        return forward, False

    def _handle(self, tangent, span, lateral_limit):
        depth = max(0.0, min(1.0, tangent.dot(self.direction)))
        lateral = sqrt(1.0 - depth * depth)
        natural_length = span * 0.20
        length = min(natural_length, lateral_limit / lateral) if lateral else natural_length
        return tangent * length, length < natural_length

    def _inside(self, column, winding):
        for t in _INSIDE_SAMPLES:
            point = column._point(t)
            near, normal, _, _ = self.stock.tree.find_nearest(point)
            if near is None or winding * (point - near).dot(normal) > _SURFACE_TOLERANCE_MM:
                return False
        return True

    def column(self, front_hit, back_hit, profile, lateral_limit_mm=float("inf")):
        """Create Front, Back, or Both normal alignment for one projected ray pair."""
        if profile not in {"FRONT", "BACK", "BOTH", "AXIAL"}:
            raise ValueError(f"Unknown depth profile: {profile}")
        front, back = front_hit[0], back_hit[0]
        direction = self.direction
        span = (back - front).dot(direction)
        if span <= 0:
            raise ValueError("A contour column needs positive depth.")
        if lateral_limit_mm <= 0:
            raise ValueError("A contour column needs a positive lateral limit.")

        straight = direction * (span / 3.0)
        if profile == 'AXIAL':
            return NormalColumn(front, back, direction, straight, straight)

        f, f_limited = self._forward_normal(front_hit) if profile in {"FRONT", "BOTH"} else (direction, False)
        b, b_limited = self._forward_normal(back_hit) if profile in {"BACK", "BOTH"} else (direction, False)
        h1, h1_limited = self._handle(f, span, lateral_limit_mm)
        h2, h2_limited = self._handle(b, span, lateral_limit_mm)
        # Steep rim columns change normal quickly over a small footprint.
        # Taper handle length continuously there to keep neighboring layers ordered.
        incidence = min(f.dot(direction), b.dot(direction))
        blend = max(0.0, min(1.0, (incidence - 0.63) / 0.32))
        rim_scale = 0.035 + 0.965 * blend * blend * (3.0 - 2.0 * blend)
        h1 *= rim_scale
        h2 *= rim_scale
        limited = f_limited or b_limited or h1_limited or h2_limited or rim_scale < 1.0

        # A strongly curved rim can bring a bent path outside neighboring
        # surfaces. Shorten the normal handles first, keeping their directions.
        winding = -1.0 if front_hit[1].dot(direction) > 0 else 1.0
        for scale in (1.0, 0.5, 0.25, 0.125):
            column = NormalColumn(front, back, direction, h1 * scale, h2 * scale,
                                  limited or scale < 1.0)
            if self._inside(column, winding):
                return column
        return NormalColumn(front, back, direction, straight, straight, limited=True)
