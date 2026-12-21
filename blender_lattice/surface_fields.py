"""Periodic center-sheet fields evaluated in normalized cell coordinates."""

from math import hypot, pi, sqrt

import numpy as np


_TAU = 2.0 * pi
_GYROID_PHASE = (0.173, 0.113, 0.237)
# A shifted sample origin keeps grid samples away from exact singularities.
_PHASE = (0.137, 0.193, 0.271)
_DERIVATIVE_STEP = 1e-4  # Radians.


def repeat_factors(cell):
    if cell == "HOLEY_DM3":
        return (2.0, 2.0, 1.0)
    if cell == "HONEYCOMB":
        return (1.0, sqrt(3.0) / 3.0, 1.0)
    return (1.0, 1.0, 1.0)


def cell_coordinates(plan, coordinates):
    """Convert stock-space positions to normalized repeats along the cell axes."""
    local = [None] * 3
    for axis, (values, origin, pitch) in enumerate(zip(coordinates, plan.stock.low, plan.pitch)):
        direction = plan.axes[axis]
        position = (values - origin) / pitch
        local[abs(direction) - 1] = position if direction > 0 else 1.0 - position
    return local


def cell_angles(plan, local):
    phase = _GYROID_PHASE if plan.cell == "GYROID" else _PHASE
    retained = tuple(low + (value % 1.0) * (high - low) if fit else value
                     for value, low, high, fit in zip(local, *plan.crop, plan.fitted_crop))
    return tuple((value * repeats + shift) * _TAU
                 for value, repeats, shift in zip(retained, repeat_factors(plan.cell), phase))


def angles(plan, coordinates):
    return cell_angles(plan, cell_coordinates(plan, coordinates))


def _local_period_scale(plan, axis):
    return plan.crop[1][axis] - plan.crop[0][axis] if plan.fitted_crop[axis] else 1.0


def physical_gradient(plan, phases):
    local = gradient(plan, phases)
    return tuple(local[abs(axis) - 1] * (_TAU / plan.axis_periods[i])
                 * _local_period_scale(plan, abs(axis) - 1) * (1 if axis > 0 else -1)
                 for i, axis in enumerate(plan.axes))


def crop_field(plan, coordinates):
    """Signed distance to the retained part of a repeating cell."""
    distance = -np.inf
    lower, upper = plan.crop
    for grid_axis, axis in enumerate(plan.axes):
        local_axis = abs(axis) - 1
        low, high = lower[local_axis], upper[local_axis]
        if plan.fitted_crop[local_axis] or (low == 0.0 and high == 1.0):
            continue
        value = coordinates[local_axis]
        cyclic = abs((value - 0.5 * (low + high) + 0.5) % 1.0 - 0.5)
        distance = np.maximum(distance, (cyclic - 0.5 * (high - low)) * plan.pitch[grid_axis])
    return distance


def broadcast_axes(coordinates):
    return tuple(values.reshape(tuple(-1 if i == axis else 1 for i in range(3)))
                 for axis, values in enumerate(coordinates))


def _diamond(sx, sy, sz, cx, cy, cz):
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


def center_value(plan, x, y, z):
    cell = plan.cell
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    if cell == "SCHWARTZ":
        a, b = plan.schwartz_weights
        return a * cx + b * cy + cz
    if cell == "IWP":
        return cx * cy + cy * cz + cz * cx - cx * cy * cz
    if cell == "NEOVIUS":
        return 3 * (cx + cy + cz) + 4 * cx * cy * cz

    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    if cell == "GYROID":
        return sx * cy + sy * cz + sz * cx
    if cell in {"TPMS_DIAMOND", "REINFORCED_DMND"}:
        return _diamond(sx, sy, sz, cx, cy, cz)
    if cell in {"DM3", "HOLEY_DM3"}:
        dm3 = _diamond(np.abs(sx), np.abs(sy), np.abs(sz), cx, cy, cz)
        if cell == "DM3":
            return dm3
        # The half-frequency mask repeats after two full cells in X and Y.
        blend = np.maximum(0, np.cos(0.5 * x) * np.cos(0.5 * y)) ** 15
        return dm3 + blend * (cx + cy + cz - dm3)

    cx2, cy2, cz2 = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
    if cell == "FISCHER_KS":
        return cx2 * sy * cz + cy2 * sz * cx + cz2 * sx * cy
    if cell == "LIDINOID":
        return (np.sin(2 * x) * cy * sz + np.sin(2 * y) * cz * sx + np.sin(2 * z) * cx * sy
                - cx2 * cy2 - cy2 * cz2 - cz2 * cx2)
    raise ValueError(f"Unknown surface unit cell: {cell}")


def gradient(plan, coordinates):
    """Gradient in angular coordinates. Preserve the original analytic gyroid."""
    if plan.cell == "GYROID":
        x, y, z = coordinates
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return cx * cy - sx * sz, cy * cz - sx * sy, cz * cx - sy * sz

    derivatives = []
    for axis in range(3):
        plus, minus = list(coordinates), list(coordinates)
        plus[axis] = plus[axis] + _DERIVATIVE_STEP
        minus[axis] = minus[axis] - _DERIVATIVE_STEP
        derivatives.append((center_value(plan, *plus) - center_value(plan, *minus))
                           / (2.0 * _DERIVATIVE_STEP))
    return tuple(derivatives)


def half_wall(plan, coordinates):
    half = 0.5 * plan.wall
    if plan.cell != "REINFORCED_DMND":
        return half
    x, y, _ = coordinates
    # The asset places repeating reinforcement cylinders at the quarter-cell
    # positions in XY, with a source cylinder diameter of one fifth of a cell.
    u = (x / _TAU) % 0.5 - 0.25
    v = (y / _TAU) % 0.5 - 0.25
    weight = np.clip(1.0 - (u * u + v * v) / 0.01, 0.0, 1.0)
    return half * (1.0 + weight * weight)


def honeycomb_distance(plan, x, y, z, *, preview=False):
    # Two staggered rows form a rectangular repeat. The positive distance is
    # the distance inside the nearest channel, measured from its six faces.
    u = 3.0 * x / _TAU
    v = 3.0 * y / _TAU
    root3 = sqrt(3.0)
    apothem = root3 / 2.0
    local_pitch = {abs(axis) - 1: period / _local_period_scale(plan, abs(axis) - 1)
                   for axis, period in zip(plan.axes, plan.axis_periods)}
    scale_u, scale_v = local_pitch[0] / 3.0, local_pitch[1] / 3.0
    diagonal = hypot(apothem / scale_u, 0.5 / scale_v)
    distances = []
    for horizontal, vertical in ((0.0, 0.0), (1.5, apothem)):
        dx = abs((u - horizontal + 1.5) % 3.0 - 1.5)
        dy = abs((v - vertical + apothem) % root3 - apothem)
        distances.append(np.minimum((apothem - dy) * scale_v,
                                    (apothem - apothem * dx - 0.5 * dy) / diagonal))
    half = max(0.5 * plan.wall, plan.period / 36.0) if preview else 0.5 * plan.wall
    distance = np.maximum(*distances) - half
    return np.broadcast_to(distance, np.broadcast_shapes(x.shape, y.shape, z.shape))
