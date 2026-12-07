"""Causal GS specialization of the archived SharpStep restorer and body-only baseline."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "restoration"), str(ROOT)]
from hybrid_restoration import DeblurNet
from model import row_batch

RUN = ROOT / "runs/go2-gs-restoration-v1"
CORPUS = ROOT / "runs/go2-gs-corpus-v1"
PREDICTIONS = ROOT / "runs/north-star-motion-dev-v1/gs-predictions"
ARCHIVE = ROOT / "runs/go2-restoration-highres-dev.cw6LpTto/models/guided_kinematic_sensor_residual.pt"
PUBLISHED = ROOT / "runs/go2-published-baselines.uqFOEQkd"
WIDTH, HEIGHT, FOCAL = 384, 216, 276.0
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
KNOTS = np.linspace(-.010, .010, 5)
LAGS = np.array([0., .02, .04, .08, .12, .20, .30])


def trajectory(z):
    t = z["time_s"]
    xyz = z["camera_position_m"]
    rotation = Slerp(t, Rotation.from_quat(z["camera_orientation_wxyz"][:, [1, 2, 3, 0]]))

    def query(times):
        times = np.asarray(times)
        position = np.column_stack([np.interp(times, t, xyz[:, k]) for k in range(3)])
        return position, rotation(times)

    return query


def true_poses(z):
    centers = z["reference_s"]
    query = trajectory(z)
    origin, rotation = query(centers)
    pieces = []
    for dt in KNOTS:
        xyz, orient = query(centers + dt)
        translation = rotation.inv().apply(xyz - origin)
        pieces.append(np.column_stack((translation, (rotation.inv() * orient).as_rotvec())))
    poses = np.stack(pieces, axis=1).astype(np.float32)
    poses[:, 2] = 0
    return poses, origin, rotation.as_matrix()


def body_features(z):
    centers = z["reference_s"]
    available = z["body_command_available_s"]
    values = z["body_command_m_s_rad_s"]
    # Prediction is ready at exposure opening, regardless of future command changes.
    indices = np.searchsorted(available, centers[:, None] - .010 - LAGS, side="right") - 1
    valid = indices.min(1) >= 0
    history = values[indices.clip(min=0)]
    x, y, yaw = history[:, 0].T
    matrix = np.column_stack((history.reshape(len(centers), -1), np.diff(history, axis=1).reshape(len(centers), -1),
                              x*x, y*y, yaw*yaw, x*y, x*yaw, y*yaw))
    return matrix.astype(np.float64), valid


def fit_body(clips):
    matrices, targets = [], []
    for clip in clips:
        with np.load(CORPUS / "motion" / f"{clip}.npz") as z:
            x, valid = body_features(z)
            truth = true_poses(z)[0].reshape(len(x), -1)
        matrices.append(x[valid])
        targets.append(truth[valid])
    x, y = np.vstack(matrices), np.vstack(targets)
    mean, scale, intercept = x.mean(0), np.maximum(x.std(0), 1e-6), y.mean(0)
    x = (x - mean) / scale
    weights = np.linalg.solve(x.T @ x + len(x)*.01*np.eye(x.shape[1]), x.T @ (y-intercept))
    np.savez(RUN / "body_ridge.npz", mean=mean, scale=scale, intercept=intercept, weights=weights)


def body_predict(z, model):
    matrix, valid = body_features(z)
    poses = np.zeros((len(matrix), 5, 6), np.float32)
    poses[valid] = (model["intercept"] + ((matrix[valid] - model["mean"])/model["scale"]) @ model["weights"]).reshape(-1, 5, 6)
    return poses


def load_poses(clip, include_truth):
    with np.load(PREDICTIONS / f"{clip}.npz") as p, np.load(CORPUS / "motion" / f"{clip}.npz") as z:
        assert np.allclose(p["ref_s"], z["reference_s"]) and np.allclose(p["relative_time_s"], KNOTS)
        poses = {key:p[key] for key in ("gyro", "S_joint", "C_joint")}
        with np.load(RUN / "body_ridge.npz") as model:
            poses["body"] = body_predict(z, model)
        origin, orientation = None, None
        if include_truth:
            poses["oracle"], origin, orientation = true_poses(z)
    return poses, origin, orientation


def rays(y=0, x=0, height=HEIGHT, width=WIDTH):
    v, u = np.mgrid[y:y+height,x:x+width].astype(np.float32)
    return np.stack((np.ones_like(v), (CX-u)/FOCAL, (CY-v)/FOCAL), axis=-1)


def gs_fields(pose, rays_flu, depth=1.5):
    """Seven native guided-network channels for zero readout and zero central pose.

    The reference grid maps exactly to itself. Only channels 2 and 3 survive.
    Endpoints are exact perspective projections, including the translational part.
    """
    height, width = rays_flu.shape[:2]
    result = np.zeros((7, height, width), dtype=np.float32)
    if pose is None:
        return result
    if np.any(pose[2]):
        raise ValueError("GS guidance expects a center-relative trajectory")
    if np.ndim(depth):
        depth = np.asarray(depth, dtype=np.float32)[...,None]
    points = rays_flu * depth
    uv = []
    for endpoint in (pose[0], pose[-1]):
        matrix = Rotation.from_rotvec(endpoint[3:]).as_matrix().astype(np.float32)
        p = (points - endpoint[:3]) @ matrix
        uv.append(-FOCAL * p[...,1:] / p[...,:1].clip(min=.1))
    result[2:4] = (uv[1] - uv[0]).transpose(2,0,1)
    return result


def load_network(path):
    net = DeblurNet(motion_channels=7).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return net.eval()


def rgb_history(raw, index, y=0, x=0, h=HEIGHT, w=WIDTH):
    rgb = raw[np.maximum(index - np.arange(3), 0),y:y+h,x:x+w]
    return rgb.transpose(0,3,1,2).reshape(9,h,w)


@torch.inference_mode()
def restore_frame(raw, index, pose, camera_rays, net, depth=1.5):
    history = torch.from_numpy(rgb_history(raw, index)).float().div_(255).unsqueeze(0).contiguous(memory_format=torch.channels_last)
    fields = torch.from_numpy(gs_fields(pose, camera_rays, depth)).unsqueeze(0)
    row = row_batch([0], HEIGHT, HEIGHT, "cpu")
    out = net(history, fields, row)[0].clamp_(0,1).mul_(255).round_().to(torch.uint8)
    return out.permute(1,2,0).contiguous().numpy()


def verify_fields():
    from hybrid_restoration import MotionFields, current_guidance
    physical = MotionFields(HEIGHT,WIDTH,.020,0)
    with np.load(PREDICTIONS / "01.npz") as z:
        pose = z["C_joint"][30]
    frame = torch.linspace(0,1,3*HEIGHT*WIDTH).reshape(1,3,HEIGHT,WIDTH)
    _, old = current_guidance(frame,torch.from_numpy(pose[None]),physical,"guided_kinematic_sensor_residual")
    greatest = np.abs(gs_fields(pose,rays()) - old.detach().numpy()[0]).max(axis=(1,2))
    if np.any(greatest > 2e-4):
        raise RuntimeError(f"GS specialization deviates from native MotionFields: {greatest}")
    return greatest.tolist()
