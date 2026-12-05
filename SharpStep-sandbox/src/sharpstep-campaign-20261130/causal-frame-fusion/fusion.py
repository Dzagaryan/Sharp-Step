"""A causal second image, warped into the coordinates of the most recent short exposure."""
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

F = np.array([[191.5, -276., 0.], [107.5, 0., -276.], [1., 0., 0.]])
FI = np.linalg.inv(F)
Y, X = np.indices((216, 384), dtype=np.float32)
GRID = np.dstack((X, Y))
RAYS = np.dstack((X, Y, np.ones_like(X)))@FI.T


def project(xyz):
    img = xyz @ F.T
    return np.asarray(img[..., :2]/img[..., 2:], dtype="f4")


def rotation_map(matrix):
    return project(RAYS@matrix.T)


def measured_rotation(clock, gyro, start, end, cutoff, packet=None):
    idx = np.flatnonzero(clock <= cutoff+1e-12)
    if not len(idx) or clock[idx[0]] > start:
        raise ValueError("No eligible sample at the previous image")
    t = clock[idx]
    w = gyro[idx]
    # Continue the most recent sample after cutoff, with the frozen first-order
    # yaw policy applied only for a packet already received by cutoff.
    points = np.unique(np.r_[start, t[(t>start)&(t<end)], np.arange(cutoff+.001, end, .001), end])
    points = points[(points >= start) & (points <= end)]
    rates = w[np.searchsorted(t, points[:-1], side="right")-1].astype(float)
    if packet is not None and packet["sim_s"] <= cutoff+1e-12:
        from yaw_preview import GAIN, TAU_S, DELAY_S
        msg = packet["packet"]
        mid = (points[:-1]+points[1:])*.5
        t0 = np.maximum(0., mid-max(cutoff, msg["apply_sim_s"]+DELAY_S))
        t1 = np.maximum(0., mid-max(cutoff, msg["end_sim_s"]+DELAY_S))
        response = np.exp(-t1/TAU_S)-np.exp(-t0/TAU_S)
        rates[:, 2] += GAIN*(msg["yaw_rad_s"]-w[-1, 2])*response
    matrix = np.eye(3)
    for m in Rotation.from_rotvec(rates*np.diff(points)[:, None]).as_matrix():
        matrix = matrix @ m
    return matrix


def sample(img, coords):
    return cv2.remap(img, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def maps(previous, current, measured, early, preview, wrong, oracle):
    cv2.setNumThreads(1)
    past = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    def dense(base):
        aligned = past if base is None else sample(past, base)
        update = flow.calc(gray, aligned, None)
        return GRID+update if base is None else GRID+update+sample(base-GRID, GRID+update)
    def phase():
        shift, _ = cv2.phaseCorrelate(gray.astype("f4"), past.astype("f4"))
        return GRID+np.asarray(shift, dtype="f4")
    mapping = dict(identity=lambda: GRID, phase=phase, dense=lambda: dense(None),
                   gyro=lambda: rotation_map(measured), gyro_dense=lambda: dense(rotation_map(measured)),
                   pre=lambda: rotation_map(early), plan=lambda: rotation_map(preview),
                   wrong=lambda: rotation_map(wrong), oracle=lambda: oracle)
    for method, f in mapping.items():
        t = time.perf_counter_ns()
        coords = f()
        yield method, coords, (time.perf_counter_ns()-t)/1e6


def merge(prior, current, coords, gate=False):
    warped = sample(prior, coords)
    valid = (coords[..., 0]>=0)&(coords[..., 0]<=383)&(coords[..., 1]>=0)&(coords[..., 1]<=215)
    weight = .5*valid.astype("f4")
    if gate:
        residual = np.abs(warped.astype("f4")-current.astype("f4")).mean(2)
        weight *= np.minimum(1., 8./np.maximum(cv2.blur(residual, (5, 5)), 1.))**2
    return np.rint(current+weight[..., None]*(warped.astype("f4")-current)).astype("u1")
