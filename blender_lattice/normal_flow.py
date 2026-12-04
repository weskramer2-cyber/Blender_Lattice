"""Trace normal surface correspondence and create curved depth columns."""

from math import atan2, ceil

from mathutils import Vector
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree


_CORNER_BLEND_DOT = 0.65
_MIN_DEPTH_COMPONENT = 1e-4
_SURFACE_TOLERANCE_MM = 2e-4
_TRACE_EPSILON_MM = 5e-4
_MIN_EXIT_INCIDENCE = 0.1
_MAX_FOOTPRINT_FRACTION = 0.65
_SILHOUETTE_SAMPLE_MM = 1.0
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
        facing = {}
        for triangle in stock.triangles:
            a, b, c = (stock.vertices[index] for index in triangle)
            normal = (b - a).cross(c - a).normalized()
            self._face_normals.append(normal)
            side = normal.dot(self.direction)
            flag = 1 if side > 1e-6 else 2 if side < -1e-6 else 3
            for i, a_id in enumerate(triangle):
                pair = tuple(sorted((a_id, triangle[i - 1])))
                facing[pair] = facing.get(pair, 0) | flag
            for index, u, v in zip(triangle, (b - a, c - b, a - c), (c - a, a - b, b - c)):
                angle = atan2(u.cross(v).length, u.dot(v))
                self._adjacent[index].append((normal, angle))
        self._silhouette = self._projected_silhouette(facing)

    def _project(self, point):
        return point - self.direction * point.dot(self.direction)

    def _projected_silhouette(self, facing):
        points = []
        for (first, second), flag in facing.items():
            if flag != 3:
                continue
            a = self._project(self.stock.vertices[first])
            b = self._project(self.stock.vertices[second])
            count = max(1, ceil((b - a).length / _SILHOUETTE_SAMPLE_MM))
            points.extend(a.lerp(b, i / count) for i in range(count + 1))
        if not points:
            return None
        tree = KDTree(len(points))
        for index, point in enumerate(points):
            tree.insert(point, index)
        tree.balance()
        return tree

    def _clearance(self, point):
        if self._silhouette is None:
            return 0.0
        distance = self._silhouette.find(self._project(point))[2]
        return max(0.0, distance - 0.5 * _SILHOUETTE_SAMPLE_MM)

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

    def _cast_partner(self, seed, direction, scale, sign, winding, projected_span, drift_limit):
        forward = self.direction
        normal_depth = direction.dot(forward)
        slope = direction - normal_depth * forward
        ray = (normal_depth * forward + scale * slope).normalized() * sign
        origin = seed + ray * _TRACE_EPSILON_MM
        opposite = self.stock.tree.ray_cast(origin, ray)
        if opposite[0] is None:
            return None
        point, normal = opposite[:2]
        span = (point - seed).dot(forward) * sign
        if (span < 0.1 * projected_span or winding * normal.dot(ray) <= 0
                or sign * winding * normal.dot(forward) < _MIN_EXIT_INCIDENCE):
            return None

        if self._project(point - seed).length > drift_limit + 1e-5:
            return None
        return opposite

    def _partner(self, seed, original, direction, sign, winding):
        forward = self.direction
        incidence = direction.dot(forward)
        projected_span = abs((original[0] - seed[0]).dot(forward))
        footprint_fraction = _MAX_FOOTPRINT_FRACTION if sign > 0 else 0.55
        drift_limit = footprint_fraction * self._clearance(seed[0])
        blend = max(0.0, min(1.0, (incidence - 0.38) / 0.34))
        limit = blend * blend * (3.0 - 2.0 * blend)
        if limit <= 1e-5 or drift_limit <= 1e-4:
            return original, True
        shifted = self._cast_partner(seed[0], direction, limit, sign, winding, projected_span, drift_limit)
        if shifted is not None:
            return shifted, limit < 1.0

        # Solve for the largest permitted lean rather than stepping entire
        # neighboring columns instantly from full lean to the axial fallback.
        low, high = 0.0, limit
        best = original
        for _ in range(10):
            mid = (low + high) * 0.5
            shifted = self._cast_partner(seed[0], direction, mid, sign, winding, projected_span, drift_limit)
            if shifted is None:
                high = mid
            else:
                low, best = mid, shifted
        return best, True

    def _handle(self, tangent, delta, clearance):
        span = delta.dot(self.direction)
        axial = tangent.dot(self.direction)
        length = min(delta.length / 3.0, span / (3.0 * axial))
        chord = delta.normalized()
        difference = (tangent - chord * tangent.dot(chord)).length
        if difference > 1e-5:
            length = min(length, max(0.003 * span, 0.36 * clearance / difference))
        return tangent * length

    def _inside(self, column, winding):
        for t in _INSIDE_SAMPLES:
            point = column._point(t)
            near, normal, _, _ = self.stock.tree.find_nearest(point)
            if near is None or winding * (point - near).dot(normal) > _SURFACE_TOLERANCE_MM:
                return False
        return True

    def column(self, front_hit, back_hit, profile):
        """Associate opposite surfaces through a selected normal ray."""
        if profile not in {"FRONT", "BACK", "BOTH", "AXIAL"}:
            raise ValueError(f"Unknown depth profile: {profile}")
        direction = self.direction
        front, back = front_hit[0], back_hit[0]
        if (back - front).dot(direction) <= 0:
            raise ValueError("A contour column needs positive depth.")
        if profile == "AXIAL":
            straight = (back - front) / 3.0
            return NormalColumn(front, back, direction, straight, straight)

        winding = -1.0 if front_hit[1].dot(direction) > 0 else 1.0
        if profile == "BACK":
            b, limited = self._forward_normal(back_hit)
            front_hit, partner_limited = self._partner(back_hit, front_hit, b, -1, winding)
            front = front_hit[0]
        else:
            f, limited = self._forward_normal(front_hit)
            back_hit, partner_limited = self._partner(front_hit, back_hit, f, 1, winding)
            back = back_hit[0]
        delta = back - front
        chord = delta.normalized()
        if profile == "BACK":
            f = chord
        elif profile == "FRONT":
            b = chord
        else:
            b, back_limited = self._forward_normal(back_hit)
            limited |= back_limited

        # The non-driving end follows the chord unless Both is selected.
        # Limit the two control points to ordered depths even at a steep rim.
        clearance = min(self._clearance(front), self._clearance(back))
        h1, h2 = self._handle(f, delta, clearance), self._handle(b, delta, clearance)
        for scale in (1.0, 0.5, 0.25, 0.125):
            column = NormalColumn(front, back, direction, h1 * scale, h2 * scale,
                                  limited or partner_limited or scale < 1.0)
            if self._inside(column, winding):
                return column
        straight = delta / 3.0
        return NormalColumn(front, back, direction, straight, straight, limited=True)
