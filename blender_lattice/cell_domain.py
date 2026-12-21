"""Cell-local rotations and crops, shared by the editors and generators."""

from itertools import permutations, product
from math import ceil, isclose


FIT, FIXED_PITCH, FIXED_COUNT = range(3)
MODE_PROPERTIES = ("repeat_mode_x", "repeat_mode_y", "repeat_mode_z")
MODE_NAMES = ("FIT", "PITCH", "COUNT")
FULL_CROP = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
IDENTITY = (1, 2, 3)
_EPSILON = 1e-7


def _orientations():
    yield IDENTITY
    for order in permutations((1, 2, 3)):
        inversions = sum(a > b for i, a in enumerate(order) for b in order[i + 1:])
        for signs in product((1, -1), repeat=3):
            if (-1) ** inversions * signs[0] * signs[1] * signs[2] == 1:
                values = tuple(a * b for a, b in zip(order, signs))
                if values != IDENTITY:
                    yield values


ORIENTATIONS = tuple(_orientations())


def orientation(settings):
    """For each grid axis, give the signed, one-based cell axis."""
    return ORIENTATIONS[getattr(settings, "cell_orientation", 0)]


def quarter_turn(index, axis, direction):
    values = list(ORIENTATIONS[index])
    a, b = (axis + 1) % 3, (axis + 2) % 3
    values[a], values[b] = -direction * values[b], direction * values[a]
    return ORIENTATIONS.index(tuple(values))


def orient(point, axes, size=1.0):
    return tuple(point[axis - 1] if axis > 0 else size - point[-axis - 1] for axis in axes)


def crop_box(settings):
    lower = tuple(getattr(settings, "cell_crop_min", FULL_CROP[0]))
    upper = tuple(getattr(settings, "cell_crop_max", FULL_CROP[1]))
    if any(b - a < 0.000099 for a, b in zip(lower, upper)):
        raise ValueError("Each cell crop needs a nonzero interval between its minimum and maximum.")
    return lower, upper


def fitted_crop_axes(settings, box):
    """Identify local axes with a retained interval that fills its repeat."""
    flags = getattr(settings, "cell_crop_fit", (False, False, False))
    return tuple(enabled and (low > 0.0 or high < 1.0)
                 for enabled, low, high in zip(flags, *box))


def fit_cropped_point(point, box, axes):
    # Clamp numerical overshoot at clipped endpoints to the shared repeat boundaries.
    return tuple(min(1.0, max(0.0, (value - low) / (high - low))) if fit else value
                 for value, low, high, fit in zip(point, *box, axes))


def clip_segment(start, end, box):
    enter, leave = 0.0, 1.0
    delta = tuple(b - a for a, b in zip(start, end))
    for a, d, low, high in zip(start, delta, *box):
        if abs(d) < _EPSILON:
            if a < low - _EPSILON or a > high + _EPSILON:
                return None
            continue
        t1, t2 = sorted(((low - a) / d, (high - a) / d))
        enter, leave = max(enter, t1), min(leave, t2)
        if leave - enter < _EPSILON:
            return None
    return tuple(tuple(a + d * t for a, d in zip(start, delta)) for t in (enter, leave))


def placement_settings(settings):
    modes = tuple(MODE_NAMES.index(getattr(settings, key, "FIT")) for key in MODE_PROPERTIES)
    return modes, tuple(getattr(settings, "axis_repeat_count", (1,) * 3))


def resolve_axis(span, requested, mode, count, *, closed=False, legacy_min=1, fitted=True):
    """Return the number of tiles and the pitch in a chart's reference units."""
    if mode == FIXED_COUNT:
        return count, span / count
    ratio = span / requested
    # Exact multiples can land a few floating-point bits beyond the integer.
    nearest = max(1, round(ratio))
    tiles = max(1, nearest if isclose(ratio, nearest, rel_tol=1e-9, abs_tol=1e-9) else ceil(ratio))
    if mode == FIXED_PITCH or not fitted:
        if closed:
            closing_pitch = span / nearest
            if not isclose(requested, closing_pitch, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Arc pitch {requested:.6g} mm will leave a gap or overlap at the seam. "
                    f"Use Fixed Count {nearest} for a seamless {closing_pitch:.6g} mm pitch."
                )
            return nearest, closing_pitch
        return tiles, requested
    tiles = max(legacy_min, tiles)
    return tiles, span / tiles


def resolve_grid(spans, pitches, settings, *, closed_axis=None, fitted=True):
    modes, counts = placement_settings(settings)
    return tuple(zip(*(resolve_axis(span, pitch, modes[i], counts[i],
                                    closed=i == closed_axis, legacy_min=4 if i == closed_axis else 1,
                                    fitted=fitted)
                       for i, (span, pitch) in enumerate(zip(spans, pitches)))))
