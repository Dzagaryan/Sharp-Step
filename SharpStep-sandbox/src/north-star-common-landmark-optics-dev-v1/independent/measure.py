"""Audit a plane using inverse homographies and sibling PSF shape using optimal assignment."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
BOARD = HERE.parent
RUNS = BOARD.parent
PHYS = RUNS / "north-star-fast-turn-preview-physics-dev-v1/physical"
NAT = RUNS / "north-star-fast-turn-preview-optics-dev-v1/images"
BRANCHES = ("keep", "zero", "reverse")
MODES = ("sensors", "sensors_and_issued_joints")
K = np.array([[191.5, -276, 0], [107.5, 0, -276], [1, 0, 0]])
RX, RY = np.meshgrid(np.arange(384), np.arange(216))
PIXELS = np.stack([RX, RY, np.ones_like(RX)]).reshape(3, -1)


def read(path):
    return json.loads(path.read_text())


def orientations(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


def homography(board, position, rotation):
    basis = np.array([board["right"], board["up"], board["center"] - position]).T
    return K @ rotation.T @ basis


def load_route(name):
    path = PHYS / name
    with np.load(path / "shutter-poses.npz") as z:
        poses = dict(z)
    with np.load(path / "physics/trajectory.npz") as z:
        channels = {}
        for key, stride, lag in [("imu", 20, .020), ("joints", 4, .020), ("contacts_n", 2, .005)]:
            channels[key] = (z["time_s"][::stride] + lag, z[key][0, ::stride])
        channels["target"] = z["joint_target_available_s"], z["joint_target_issued_rad"][0]
    return dict(name=name, poses=poses, channels=channels, frames=read(path / "frames.json")["frames"],
                observer=next(e for e in read(path / "wire.json")["events"] if e["kind"] == "observer"),
                depth=np.load(NAT / name / "depth.npy", mmap_mode="r"))


def verify_centers(board, routes, check_render):
    coords = np.array(list(itertools.product(np.linspace(-.12, .12, 13), np.linspace(-.08, .08, 9))))
    homog = np.column_stack((coords, np.ones(len(coords)))).T
    common = np.ones(len(coords), bool)
    report = {}
    for route in routes:
        count = []
        max_depth = 0.
        if check_render:
            directory = BOARD / "images" / route["name"]
            ids = np.load(directory / "id.npy", mmap_mode="r")
            depths = np.load(directory / "depth.npy", mmap_mode="r")
            assert len(ids) == len(depths) == 12
        for j, f in enumerate(range(48, 60)):
            p = route["poses"]
            h = homography(board, p["center_position"][f], orientations(p["center_orientation"][f]))
            sx, sy, z = h @ homog
            x, y = np.rint(sx / z).astype(int), np.rint(sy / z).astype(int)
            assert np.all((x >= 0) & (x < 384) & (y >= 0) & (y < 216))
            background = route["depth"][f]
            common &= (z > 0.) & (z < background[y, x])
            if check_render:
                a, b, w = np.linalg.solve(h, PIXELS).reshape(3, 216, 384)
                plane_z = 1. / w
                inside = (np.abs(a / w) <= .12) & (np.abs(b / w) <= .08) & (plane_z > 0.)
                front = inside & (plane_z < background)
                np.testing.assert_array_equal(front, ids[j] == 7)
                np.testing.assert_array_equal(background[~front], depths[j][~front])
                error = np.max(np.abs(plane_z[front] - depths[j][front]), initial=0.)
                assert error < 2e-7
                max_depth = max(max_depth, error)
                count.append(int(front.sum()))
        if check_render:
            report[route["name"]] = dict(board_pixel_count=count, max_board_depth_error_m=float(max_depth))
    assert int(common.sum()) == board["all36_visible"]
    xyz = board["center"] + coords[common, :1] * np.array(board["right"]) + coords[common, 1:] * np.array(board["up"])
    return xyz, report


def prefixes(route, lock, joints):
    sums = []
    def append(a):
        sums.append(hashlib.sha256(np.ascontiguousarray(a)).digest())
    for key, (t, values) in route["channels"].items():
        if key != "target" or joints:
            visible = t <= lock + 1e-10
            append(t[visible])
            append(values[visible])
    # Supply the exact previous camera motion for every already closed shutter as additional information.
    z = route["poses"]
    for ms in (2, 8, 10, 20):
        past = z[f"end_ms{ms}"] <= lock + 1e-10
        for k in ("position", "orientation"):
            append(z[f"{k}_ms{ms}"][past])
    return tuple(sums)


def traces(route, frame, ms, xyz):
    p = route["poses"]
    np.testing.assert_array_equal(p[f"weights_ms{ms}"], np.full(48, 1/48))
    ab = []
    for pos, q in zip(p[f"position_ms{ms}"][frame], p[f"orientation_ms{ms}"][frame], strict=True):
        u, v, d = K @ orientations(q).T @ (xyz - pos).T
        ab.append(np.column_stack((u/d, v/d, d)))
    xy = np.stack(ab).transpose(1, 0, 2)
    inside = (xy[:, :, 2] > 0) & np.all(xy[:, :, :2] >= 0, axis=-1) & np.all(xy[:, :, :2] <= [383, 215], axis=-1)
    return .5*(xy[:, :, :2] - xy[:, :, :2].mean(axis=1, keepdims=True)), inside.all(axis=1)


def w2(a, b):
    if np.array_equal(a, b):
        return 0.
    cost = cdist(a, b, metric="sqeuclidean")
    i, j = linear_sum_assignment(cost)
    return float(np.sqrt(cost[i, j].mean()))


def measure(board, family, check_render):
    routes = [load_route(f"{family}-{k}") for k in BRANCHES]
    xyz, report = verify_centers(board, routes, check_render)
    if check_render:
        return dict(common_points=len(xyz), render=report)
    rows = []
    for f in range(47, 52):
        lock = routes[0]["frames"][f]["lock_s"]
        groups = {}
        for mode in MODES:
            sets = {}
            for i, route in enumerate(routes):
                assert route["frames"][f]["lock_s"] == lock
                sets.setdefault(prefixes(route, lock, mode == MODES[1]), []).append(i)
            groups[mode] = list(sets.values())
        seen = [r["observer"]["packet"]["yaw_rad_s"] if r["observer"]["sim_s"] <= lock else None for r in routes]
        for ms in (2, 8, 10, 20):
            items = [traces(r, f, ms, xyz) for r in routes]
            mask = np.logical_and.reduce([keep for _, keep in items])
            paths = [path[mask] for path, _ in items]
            assert mask.any()
            pairs = {}
            for i, j in itertools.combinations(range(3), 2):
                pairs[i,j] = np.array([w2(a, b) for a, b in zip(paths[i], paths[j], strict=True)])
            out = {}
            for mode, sets in groups.items():
                bound = np.zeros(mask.sum())
                for group in sets:
                    if len(group) > 1:
                        bound += sum(pairs[i,j] for i,j in itertools.combinations(group, 2)) / (3*(len(group)-1))
                out[mode] = dict(groups=[[BRANCHES[i] for i in g] for g in sets],
                                 mean_lower_bound_px192=float(bound.mean()), max_lower_bound_px192=float(bound.max()))
            rows.append(dict(frame=f, ms=ms, lock_s=lock, shared_points=int(mask.sum()), received_yaw=seen,
                             mean_W2_px192={f"{BRANCHES[i]}:{BRANCHES[j]}":float(a.mean()) for (i,j),a in pairs.items()},
                             observers=out))
    return dict(common_points=len(xyz), rows=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {k:measure(v["chosen"], k, args.render) for k,v in sorted(read(BOARD / "placements.json").items())}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
