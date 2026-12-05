"""Causal combination of a bounded gyro prefix and a previously measured image velocity."""
import numpy as np


def fuse_recent_flow(motion, current_xy, previous_center, current_center, target_center,
                     past_velocity_px_s, gain=1.0):
    """Add past nonrotational flow to a transported ray. All optical inputs are historical.

    past_velocity_px_s is measured in the current working pixel coordinates. The caller
    divides the previous displacement by its actual, row-specific observation interval.
    For unavailable tracks, supply a velocity from a historical global camera fit or zero.
    """
    p=np.asarray(current_xy,dtype=float).reshape(-1,2)
    velocity=np.asarray(past_velocity_px_s,dtype=float).reshape(-1,2)
    if velocity.shape!=p.shape or not np.isfinite(velocity).all():
        raise ValueError("Pass one finite historical image velocity per point")
    if not previous_center<current_center<target_center:
        raise ValueError("Expected strictly increasing frame centers")
    pure=motion.transport(p,current_center,target_center)
    rotated_previous=motion.transport(p,current_center,previous_center)
    row_seconds=motion.row_seconds
    past_dt=current_center-previous_center+(p[:,1]-rotated_previous[:,1])*row_seconds
    if np.any(past_dt<=0):
        raise ValueError("Overlapping historical observation times")
    rotational=(p-rotated_previous)/past_dt[:,None]
    residual=float(gain)*(velocity-rotational)
    denom=1-residual[:,1]*row_seconds
    if np.any(denom<=0):
        raise ValueError("Transported feature crosses readout faster than the shutter")
    delta=(target_center-current_center+(pure[:,1]-p[:,1])*row_seconds)/denom
    return pure+delta[:,None]*residual
