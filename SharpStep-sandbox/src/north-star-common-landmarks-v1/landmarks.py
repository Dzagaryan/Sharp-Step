"""Compare exposure phases on the same tracked 3D landmarks and two reference clocks."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "north-star-phase-edge-transfer-v1"
sys.path.insert(0, str(ROOT.parent / "north-star-window-command-live-v1"))
import input_audit as original
from evaluate_feature_tracks import follow_tracks, grayscale
from exposure_scene import FOCAL_PX, WIDTH
from optical import LampWorld, to_uint8

FRAMES = np.arange(36, 48)
ARMS = ("S0", "E6")
cv2.setNumThreads(1)


def read(path):
    return json.loads(path.read_text())


def load_inputs(case, spec, score_directory=None):
    identity = read(case / "identity.json")
    if score_directory is None:
        score_directory = ARCHIVE / "scores-live"
    record = read(score_directory / f"{case.name}.json")
    rows = read(case / "vision/camera.json")["frames"]
    centers = np.asarray([rows[i]["center_s"] for i in FRAMES])
    assert rows[47]["close_s"] < spec["signal_s"]
    assert record["brake"] is None or record["brake"]["frame"] > FRAMES[-1]
    prefix = {}
    with np.load(case / "physics/trajectory.npz") as z:
        times = z["time_s"]
        xyz = z["camera_position_m"][0]
        quat = z["camera_orientation_wxyz"][0]
        pos = np.stack([np.interp(centers, times, x) for x in xyz.T], axis=1)
        rot = Slerp(times, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(centers).as_matrix()
        keep = times <= spec["signal_s"]
        for key, values in (("pose", xyz), ("orientation", quat)):
            prefix[key] = original.fp(values[keep])
    with np.load(case / "actual-actions.npz") as a:
        keep = a["applied_s"] <= spec["signal_s"]
        for key in ("raw_actor_12", "processed_joint_targets_12", "command_body_3"):
            prefix[key] = original.fp(a[key][keep])
    with np.load(case / "vision/centers.npz") as a:
        np.testing.assert_allclose(pos, a["position_m"][FRAMES], rtol=0, atol=2e-7)
        np.testing.assert_allclose(rot, a["rotation"][FRAMES], rtol=0, atol=2e-7)
    with np.load(case / "vision/camera.npz") as a:
        raw = a["raw_rgb"][FRAMES]
    with np.load(case / "vision/motor-rgb.npz") as a:
        ids = a["frame_id"]
        take = np.searchsorted(ids, FRAMES)
        np.testing.assert_array_equal(ids[take], FRAMES)
        enhanced = a["enhanced_rgb"][take]
    for idx, num in enumerate(FRAMES):
        assert original.fp(enhanced[idx]) == rows[num]["consumer_rgb_sha256"]
        assert original.fp(raw[idx]) == rows[num]["raw_sha"]
    world = LampWorld(spec["scene_seed"], "stop", spec["signal_s"])
    world.view.atlas = world.atlas["go"]
    sharp, depth = [], []
    for point, rotation in zip(pos, rot, strict=True):
        world.view.paint(point, rotation)
        sharp.append(to_uint8(world.view.linear))
        depth.append(world.view.depth.copy())
    sharp, depth = np.stack(sharp), np.stack(depth)
    assert original.fp(sharp) == record["quality"]["reference_sha"]
    images = {"sharp": grayscale(sharp), "raw": grayscale(raw), "available": grayscale(enhanced)}
    return dict(pos=pos, rot=rot, centers=centers, rgb=enhanced, sharp=sharp, depth=depth,
                images=images, expected=record["quality"], prefix=prefix, identity=identity)


def intrinsics(data):
    height, width = data["depth"].shape[1:]
    return height, width, np.array([(width - 1) / 2, (height - 1) / 2]), FOCAL_PX * width / WIDTH


def landmarks(data):
    height, width, center, focal = intrinsics(data)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[9:-9, 9:-9] = 255
    mask[data["depth"][0] > 1.] = 0
    corners = cv2.goodFeaturesToTrack(data["images"]["sharp"][0], maxCorners=96,
                                      qualityLevel=.02, minDistance=6, mask=mask)
    xy = corners[:, 0] if corners is not None else np.empty((0, 2), np.float32)
    x, y = xy.round().astype(int).T
    z = data["depth"][0, y, x]
    eye = np.column_stack((np.ones(len(xy)), (center - xy) / focal)) * z[:, None]
    return data["pos"][0] + eye @ data["rot"][0].T


def projection(world, data):
    height, width, center, focal = intrinsics(data)
    local = np.einsum("tnp,tpk->tnk", world[None] - data["pos"][:, None], data["rot"])
    xy = center - focal * local[..., 1:] / local[..., :1].clip(min=.1)
    x, y = np.moveaxis(xy.round().astype(int), -1, 0)
    inside = (x >= 8) & (x < width-8) & (y >= 8) & (y < height-8) & (local[..., 0] > .1)
    sample = data["depth"][np.arange(len(x))[:, None], y.clip(0, height-1), x.clip(0, width-1)]
    consistent = abs(sample - local[..., 0]) <= .035 + .03 * local[..., 0]
    return xy.astype(np.float32), (inside & consistent).all(axis=0)


def endpoint(frames, known, eligible):
    if not np.any(eligible):
        return dict(epe=None, retention=None)
    alive, errors = follow_tracks(frames, known, tolerance_scale=2.)
    # Exactly the repository's capped endpoint loss, reported in px at width 192.
    end = np.clip(np.nan_to_num(errors[-1, eligible] / 2, nan=2.), 0, 2.)
    return dict(epe=float(end.mean()), retention=float(alive[-1, eligible].mean()))


def score_anchor(data, anchor, arms=ARMS):
    points = landmarks(data[anchor])
    assert len(points) == data[anchor]["expected"]["detected"]
    proj, visible = {}, {}
    for arm in arms:
        proj[arm], visible[arm] = projection(points, data[arm])
    own = proj[anchor][:, visible[anchor]]
    own_mask = follow_tracks(data[anchor]["images"]["sharp"], own, 2.)[0][-1] if own.shape[1] else np.zeros(0, bool)
    assert own_mask.sum() == data[anchor]["expected"]["eligible"]
    for mode in ("raw", "available"):
        observed = endpoint(data[anchor]["images"][mode], own, own_mask)
        expected = data[anchor]["expected"]["scores"][mode]
        for name, value in observed.items():
            if value is None:
                assert expected[name] is None
            else:
                np.testing.assert_allclose(value, expected[name], atol=2e-7, rtol=0)
    first, second = arms
    common = visible[first] & visible[second]
    path = {arm: proj[arm][:, common] for arm in arms}
    eligible = np.ones(int(common.sum()), bool)
    if eligible.size:
        for arm in arms:
            eligible &= follow_tracks(data[arm]["images"]["sharp"], path[arm], 2.)[0][-1]
    outcome = dict(detected=len(points), same_visible=int(common.sum()), same_sharp_trackable=int(eligible.sum()), arms={})
    for arm in arms:
        clocks = {"own": path[arm], "nominal": path[first].copy()}
        clocks["nominal"][0] = path[arm][0]  # A detector in the delivered first frame receives its own location.
        outcome["arms"][arm] = {
            clock: {mode: endpoint(data[arm]["images"][mode], truth, eligible) for mode in ("raw", "available")}
            for clock, truth in clocks.items()
        }
    outcome["true_endpoint_time_shift_px192"] = (
        float(np.mean(np.linalg.norm(path[second][-1, eligible] - path[first][-1, eligible], axis=1)) / 2)
        if eligible.any() else None
    )
    return outcome


def summarise(values):
    a = np.array(values, dtype=float)
    n = len(a)
    if not n:
        return dict(n=0, mean=None, ci95=None)
    mean = float(a.mean())
    margin = float(student_t.ppf(.975, n-1) * a.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return dict(n=n, mean=mean, ci95=[mean-margin, mean+margin] if margin is not None else None)


def psnr(image, sharp):
    d = (image.astype("f4") - sharp)**2
    def db(arr):
        return float(np.mean(10 * np.log10(255**2 / arr.mean(axis=(1, 2, 3), dtype=np.float64))))
    return dict(full_db=db(d), crop_db=db(d[:, 8:-8, 8:-8]))


def main():
    design = read(ARCHIVE / "design.json")
    routes = {}
    for spec in design["clips"]:
        route = spec["clip_id"]
        data = {}
        for arm in ARMS:
            case, = (ARCHIVE / "cases").glob(f"{route}-*-{arm}-stop")
            data[arm] = load_inputs(case, spec)
        np.testing.assert_allclose(data["E6"]["centers"] - data["S0"]["centers"], .006, atol=1e-10, rtol=0)
        assert data["S0"]["prefix"] == data["E6"]["prefix"]
        photometry = {arm: {clock: psnr(data[arm]["rgb"], data[ref]["sharp"]) for clock, ref
                            in (("own", arm), ("nominal", "S0"))} for arm in ARMS}
        for arm in ARMS:
            for k, v in photometry[arm]["own"].items():
                np.testing.assert_allclose(v, data[arm]["expected"]["scores"]["available"][k], atol=1e-7, rtol=0)
        routes[route] = dict(photometry=photometry, anchors={arm: score_anchor(data, arm) for arm in ARMS})
    assert len(routes) == 12
    out = dict(routes=routes, anchors={}, photometry={})
    for anchor in ARMS:
        rows = [r["anchors"][anchor] for r in routes.values()]
        supported = [r for r in rows if r["same_sharp_trackable"]]
        agg = dict(supported=len(supported), points=sum(r["same_sharp_trackable"] for r in rows),
                   endpoint_time_shift=summarise([r["true_endpoint_time_shift_px192"] for r in supported]), comparisons={})
        for clock in ("own", "nominal"):
            for mode in ("raw", "available"):
                comp = {}
                for metric, sign in (("epe", 1), ("retention", -1)):
                    first = [r["arms"]["S0"][clock][mode][metric] for r in supported]
                    second = [r["arms"]["E6"][clock][mode][metric] for r in supported]
                    comp[metric] = {k: summarise(v) for k, v in (("S0", first), ("E6", second),
                                     ("gain", sign*(np.array(first)-second)))}
                agg["comparisons"][f"{clock}-{mode}"] = comp
        out["anchors"][anchor] = agg
    for clock in ("own", "nominal"):
        out["photometry"][clock] = {}
        for m in ("full_db", "crop_db"):
            rows = [r["photometry"] for r in routes.values()]
            out["photometry"][clock][m] = summarise([r["E6"][clock][m] - r["S0"][clock][m] for r in rows])
    (ROOT / "result.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
