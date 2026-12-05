"""Diagnose a closed missed event by projecting the fixed physical panel on an unlimited image plane."""

from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())
D = read(ROOT / "design.json")
scene = read(ROOT.parent / "north-star-collider-scene-dev-v1/design.json")["scene"]
panel, *rails = scene["objects"]
corners = np.array(list(product(*zip(panel["min_m"], panel["max_m"]))))
cxy = np.array([191.5, 107.5])
focal = 276.0
FRACTIONS = (np.arange(24) + 0.5) / 24 - 0.5


def distances(p, rays, obj):
    with np.errstate(divide="ignore", invalid="ignore"):
        aa = (np.array(obj["min_m"]) - p) / rays
        bb = (np.array(obj["max_m"]) - p) / rays
    enter = np.min(np.stack((aa, bb)), axis=0).max(axis=1)
    exit = np.max(np.stack((aa, bb)), axis=0).min(axis=1)
    good = (exit >= enter) & (enter > 0)
    return np.where(good, enter, np.inf)


def sample(p, R):
    local = (corners - p) @ R
    assert local[:, 0].min() > 0.05
    uv = cxy - focal * local[:, 1:] / local[:, :1]
    lo = np.floor(uv.min(axis=0)).astype(int)
    hi = np.ceil(uv.max(axis=0)).astype(int)
    x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    x, y = x.ravel(), y.ravel()
    ray = (
        np.stack((np.ones(len(x)), (cxy[0] - x) / focal, (cxy[1] - y) / focal), axis=1)
        @ R.T
    )
    distance = distances(p, ray, panel)
    hit = np.isfinite(distance)
    in_image = (x >= 0) & (x < 384) & (y >= 0) & (y < 216)
    reached = hit & in_image
    rail_counts = []
    for rail in rails:
        tr = distances(p, ray[reached], rail)
        rail_counts.append(int((tr < distance[reached]).sum()))
    assert (
        min(np.array(scene["bounds_max_m"]) - p) > 0
        and min(p - np.array(scene["bounds_min_m"])) > 0
    )
    # The static room is convex: an inside-to-inside segment cannot leave and reenter it.
    nearest = np.maximum(
        np.array(panel["min_m"]), np.minimum(np.array(panel["max_m"]), p)
    )
    return dict(
        all_target_px=int(hit.sum()),
        in_frame_unoccluded_px=int(reached.sum()),
        rail_occluded_px=rail_counts,
        visible_px=int(reached.sum()) - sum(rail_counts),
        outside_left_px=int((hit & (x < 0)).sum()),
        outside_top_px=int((hit & (y < 0)).sum()),
        corner_min_xy=uv.min(axis=0).tolist(),
        corner_max_xy=uv.max(axis=0).tolist(),
        closest_range=float(np.linalg.norm(nearest - p)),
    )


def forward(d, signal):
    with np.load(d / "body-truth.npz") as z:
        t = z["time_s"]
        x = z["root_pos_w"][:, 0]
        g = np.r_[signal, t[(t > signal) & (t < signal + 1.4)], signal + 1.4]
        return float(np.max(np.interp(g, t, x) - np.interp(signal, t, x)))


def main():
    spec = D["clips"][1]
    route = spec["clip_id"]
    assert route == "window-02"
    group = sorted((ROOT / "cases").glob(route + "-right-*-stop"))
    assert len(group) == 6
    result = {}
    all_t = all_p = all_q = None
    for case in group:
        cam = read(case / "vision/camera.json")
        with np.load(case / "physics/trajectory.npz") as z:
            t, p, q = (
                z["time_s"],
                z["camera_position_m"][0],
                z["camera_orientation_wxyz"][0],
            )
        if all_t is None:
            all_t, all_p, all_q = t, p, q
        else:
            assert all(
                np.array_equal(a, b) for a, b in ((all_t, t), (all_p, p), (all_q, q))
            )
        rs = cam["frames"]
        result[cam["arm"]] = dict(
            red_px_f55=rs[55]["red_component_px"],
            max_red_px_f55_on=max(r["red_component_px"] for r in rs[55:]),
            max_associated_f55_on=max(r["associated_panel_px"] for r in rs[55:]),
        )
    rot = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))

    def at(times):
        xyz = np.stack([np.interp(times, t, v) for v in p.T], axis=1)
        return [sample(o, r) for o, r in zip(xyz, rot(times).as_matrix(), strict=True)]

    centers = (np.arange(102) + 0.5) / 30
    cs = at(centers)
    by_ms = {}
    for ms in (2, 8):
        # Test every actual post-signal exposure; f53..54 show the last green acquisition context.
        times = centers[53:, None] + FRACTIONS[None] * (ms / 1000)
        samples = at(times.ravel())
        rows = []
        for j, ts in enumerate(times):
            ss = samples[j * 24 : (j + 1) * 24]
            area = np.array([s["visible_px"] for s in ss])
            total = np.array([s["all_target_px"] for s in ss])
            red = ts >= spec["signal_s"]
            rows.append(
                dict(
                    frame=j + 53,
                    visible_min=int(area.min()),
                    visible_max=int(area.max()),
                    visible_mean=float(area.mean()),
                    unbounded_mean=float(total.mean()),
                    fraction_in_capture=float(area.sum() / total.sum()),
                    red_pixel_time=float((area * red).mean()),
                    min_red_sample_area=int(area[red].min()) if red.any() else None,
                    max_red_sample_area=int(area[red].max()) if red.any() else None,
                    max_rail_occlusion=max(sum(s["rail_occluded_px"]) for s in ss),
                    red_samples=int(red.sum()),
                )
            )
        by_ms[str(ms)] = rows
        for key in ("R" + str(ms), "F" + str(ms)):
            ref = read(ROOT / "independent-optics-102.json")[
                f"{route}-right-{key}-stop"
            ]["probes"]["55"]
            assert (
                ref["min_panel_pixels"] == rows[2]["visible_min"]
                and ref["n_stop_samples"] == rows[2]["red_samples"]
            )
    left = D["clips"][0]
    signal = left["signal_s"]
    xi = forward(ROOT / "clock/window-01-left-0", signal)
    xo = forward(ROOT / "clock/window-01-left-omit", signal)
    actual = {
        d.name: read(d / "controller.json")["actual_stop_write"]["frame_id"]
        for d in (ROOT / "cases").glob("window-01-left-*-stop")
    }
    assert len(actual) == 6 and 0 < xo - xi < 0.05
    doc = dict(
        shared_all_six_paths=True,
        panel=panel,
        rails=rails,
        centers=cs,
        subframe_summary=by_ms,
        actual_color_components=result,
        unconstrained_left_slow_control=dict(
            actual_first_stop_id=actual,
            immediate_forward_m=xi,
            omit_forward_m=xo,
            omit_minus_immediate_m=xo - xi,
            strictly_exceeds_5cm=(xo - xi) > 0.05,
        ),
    )
    (ROOT / "failure-geometry.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
