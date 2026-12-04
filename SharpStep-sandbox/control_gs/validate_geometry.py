"""Independent pinhole geometry for exported FLU poses and axial optical depth.

This consumer intentionally imports neither the producer's geometry nor its renderer.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def rotations(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[..., [1, 2, 3, 0]])


def sample_pose(times, positions, orientations, timestamp):
    position = np.array([np.interp(timestamp, times, axis) for axis in positions.T])
    rotation = Slerp(times, rotations(orientations))([timestamp]).as_matrix()[0]
    return position, rotation


def unproject(col, row, k):
    return np.column_stack([np.ones(col.size), (k[0, 2] - col) / k[0, 0],
                            (k[1, 2] - row) / k[1, 1]])


def project(points, k):
    z = points[:, 0]
    return np.column_stack([k[0, 2] - k[0, 0] * points[:, 1] / z,
                            k[1, 2] - k[1, 1] * points[:, 2] / z])


def ray_box(origin, direction, lower, upper):
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    nonparallel = np.abs(direction) > 1e-11
    divisor = np.where(nonparallel, direction, 1.)
    t1 = (lower - origin) / divisor
    t2 = (upper - origin) / divisor
    enter = np.max(np.where(nonparallel, np.minimum(t1, t2), -np.inf), axis=1)
    leave = np.min(np.where(nonparallel, np.maximum(t1, t2), np.inf), axis=1)
    outside = np.any((~nonparallel) & ((origin < lower) | (origin > upper)), axis=1)
    hit = np.where(enter > 0, enter, leave)
    return np.where((~outside) & (leave >= enter) & (hit > 0), hit, np.inf)


def analytic_depth_ids(scene, camera_pose, k, col, row):
    """Nearest positive hit in exported room, including three foreground objects."""
    position, orient = camera_pose
    world_from_scene = np.asarray(scene["scene_to_world_R"])
    origin = (position - scene["world_origin_m"]) @ world_from_scene
    rays = unproject(col, row, k) @ orient.T @ world_from_scene
    lo = np.asarray(scene["bounds_min_m"])
    hi = np.asarray(scene["bounds_max_m"])
    boundary = np.where(rays > 0, hi, lo) - origin
    hit = np.divide(boundary, rays, out=np.full_like(rays, np.inf),
                    where=np.abs(rays) > 1e-11)
    hit[hit <= 0] = np.inf
    plane = np.argmin(hit, axis=1)
    depth = np.min(hit, axis=1)
    labels = np.full(len(row), 6, dtype=np.uint8)
    labels[(plane == 2) & (rays[:, 2] < 0)] = 1
    labels[(plane == 0) & (rays[:, 0] > 0)] = 2
    for obstacle in scene["objects"]:
        near = ray_box(origin, rays, obstacle["min_m"], obstacle["max_m"])
        ahead = near < depth
        labels[ahead] = obstacle["id"]
        depth = np.minimum(depth, near)
    return depth, labels


def reprojection(z_source, z_dest, id_source, id_dest, k, source_pose, dest_pose):
    """Compare projected depth on visible matching surfaces in two frames."""
    height, width = z_source.shape
    row, col = np.mgrid[4:height-4:4, 4:width-4:4].reshape(2, -1)
    xyz = unproject(col, row, k) * z_source[row, col, None]
    source_position, source_rot = source_pose
    dest_position, dest_rot = dest_pose
    world = xyz @ source_rot.T + source_position
    dest = (world - dest_position) @ dest_rot
    pixel = project(dest, k)
    in_bounds = (np.isfinite(pixel).all(axis=1) & (dest[:, 0] > 0) &
                 (pixel[:, 0] > 1) & (pixel[:, 0] < width-2) &
                 (pixel[:, 1] > 1) & (pixel[:, 1] < height-2))
    p = np.rint(pixel[in_bounds]).astype(int)
    expected_id = id_source[row[in_bounds], col[in_bounds]]
    depth_expected = dest[in_bounds, 0]
    y, x = p[:, 1], p[:, 0]
    match = np.ones(len(p), bool)
    for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        match &= id_dest[y+dy, x+dx] == expected_id
    error = np.abs(z_dest[y, x] - depth_expected)[match]
    limit = np.maximum(.020, .025 * depth_expected[match])
    return len(error), int(np.count_nonzero(error <= limit))


def motion_metrics(pose, ref):
    """Calculate independent physical quantities, in metres, seconds and degrees."""
    time = pose["time_s"]
    pos = pose["camera_position_m"]
    quat = pose["camera_orientation_wxyz"]
    rot = rotations(quat)
    use = (time >= ref[0]-.011) & (time <= ref[-1]+.011)
    rot0 = rot[np.flatnonzero(use)[0]]
    pos0 = pos[use][0]
    local_pose = (pos[use] - pos0) @ rot0.as_matrix()
    residual_deg = (rot0.inv() * rot[use]).magnitude() * (180/np.pi)
    duration = ref[-1]-ref[0]+1/30
    start = ref[0] - 1/60
    end = start + duration

    def interp(t):
        return np.array([np.interp(t, time, axis) for axis in pos.T])

    def speed_between(t1, t2):
        return float(np.linalg.norm((interp(t2)-interp(t1))[:2]) / (t2-t1))

    heading = np.unwrap(np.arctan2(rot.as_matrix()[:, 1, 0], rot.as_matrix()[:, 0, 0]))
    sample_heading = np.interp([start, end], time, heading)
    dt = np.arange(start, end-.300001, .1)
    result = {
        "support_s": [float(time[0]), float(time[-1])],
        "quaternion_norm_max_error": float(np.max(np.abs(np.linalg.norm(quat, axis=1)-1))),
        "horizontal_net_speed_m_s": speed_between(start, end),
        "horizontal_first_last_0.3_s_speed_m_s": [speed_between(start, start+.3), speed_between(end-.3, end)],
        "peak_horizontal_0.3_s_speed_m_s": max(speed_between(t, t+.3) for t in dt),
        "heading_change_deg": float(np.rad2deg(np.diff(sample_heading)[0])),
        "max_origin_drift_m": float(np.linalg.norm(pos[use]-pos0, axis=1).max()),
        "max_axis_excursion_m": float(np.abs(local_pose).max()),
        "max_relative_angle_deg": float(residual_deg.max()),
    }
    return result
