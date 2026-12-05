"""Frozen scalar Go2 PRE correction, in radians; requires a separately available sensor trajectory."""
from math import expm1, isfinite

GAIN = 0.6738457800014362
TAU_S = 0.010
DELAY_S = 0.0
NODE_OFFSETS_S = (-0.010, -0.005, 0.0, 0.005, 0.010)


def yaw_correction(center_s, cutoff_s, measured_yaw_rad_s, receipt_s, start_s, end_s, target_yaw_rad_s):
    """Return relative yaw corrections at five nodes of the tested 20 ms centered shutter."""
    inputs = (center_s, cutoff_s, measured_yaw_rad_s, receipt_s, start_s, end_s, target_yaw_rad_s)
    if not all(isfinite(value) for value in inputs) or end_s < start_s:
        raise ValueError("Expected finite times and rates, with start_s <= end_s")
    if receipt_s > cutoff_s + 1e-12 or center_s + NODE_OFFSETS_S[-1] <= cutoff_s + 1e-12:
        return (0.0,) * len(NODE_OFFSETS_S)

    def integral(time_s, event_s):
        elapsed = max(0.0, time_s - max(cutoff_s, event_s + DELAY_S))
        return elapsed + TAU_S * expm1(-elapsed / TAU_S)

    def response(time_s):
        return integral(time_s, start_s) - integral(time_s, end_s)

    scale = GAIN * (target_yaw_rad_s - measured_yaw_rad_s)
    center = response(center_s)
    return tuple(scale * (response(center_s + dt) - center) for dt in NODE_OFFSETS_S)
