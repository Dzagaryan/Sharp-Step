"""Full 384x216 pixel-center ray visibility on the measured 200 Hz pose grid."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import verify_edge as v


def main():
    data = v.read(v.ROOT / "independent-complete-cases.json")
    limits = v.read(v.ROOT / "identical-misses.json")
    out = {}
    for route, lim in limits.items():
        branch = lim["branch"]
        spec = next(r for r in v.D["clips"] if r["clip_id"] == route)
        signal = spec["signal_s"]
        deadline = lim["deadline_native_s"]
        folder = v.ROOT / "cases" / f"{route}-{branch}-S-stop"
        with np.load(folder / "physics/trajectory.npz") as z:
            t, zpos, q = (
                z["time_s"],
                z["camera_position_m"][0],
                z["camera_orientation_wxyz"][0],
            )
        rs = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        view = v.a.LampWorld(spec["scene_seed"], "stop", signal).view
        areas = []
        for origin, R in zip(zpos, rs.as_matrix(), strict=True):
            view.paint(origin, R)
            areas.append(int(np.count_nonzero(view.ids == 3)))
        areas = np.asarray(areas)
        interp = Slerp(t, rs)
        sc = np.array([np.interp(signal, t, p) for p in zpos.T])
        view.paint(sc, interp(signal).as_matrix())
        cue_area = int(np.count_nonzero(view.ids == 3))

        def last(required):
            eligible = np.flatnonzero((t < signal - 1e-10) & (areas >= required))
            if not len(eligible):
                return None
            k = eligible[-1]
            return dict(
                native_s=float(t[k]),
                pixels=int(areas[k]),
                ms_before_signal=float(1000 * (signal - t[k])),
            )

        sampled = (
            (t >= signal - 1e-10) & (t <= deadline + 1e-10)
            if deadline is not None
            else np.zeros(len(t), bool)
        )
        full = t >= signal - 1e-10
        group = next(g for g in data["routes"] if g["route"] == route)
        exp = group["outcomes"]["S/stop"]["probes"]
        count = 0
        positive = 0
        max_seen = 0
        for stri, probe in exp.items():
            i = int(stri)
            times = (i + 0.5) / 30 + v.F * probe["ms"] / 1000
            mask = (
                (times >= signal) & (times <= deadline + 1e-10)
                if deadline is not None
                else np.zeros(24, bool)
            )
            pix = np.asarray(probe["area_by_sample"])[mask]
            count += len(pix)
            positive += np.count_nonzero(pix)
            max_seen = max(max_seen, max(pix, default=0))
        out[route] = dict(
            branch=branch,
            signal_s=signal,
            deadline_s=deadline,
            last_pre_signal_any_pixel=last(1),
            last_pre_signal_64_pixels=last(64),
            at_exact_signal_pixels=cue_area,
            native_ticks_signal_to_deadline=int(sampled.sum()),
            nonempty_native_ticks_signal_to_deadline=int(
                np.count_nonzero(areas[sampled])
            ),
            max_area_native_signal_to_deadline=int(np.max(areas[sampled], initial=0)),
            native_ticks_after_cue_total=int(full.sum()),
            any_after_cue_full=int(np.count_nonzero(areas[full])),
            actual_exposure_subframes_signal_to_deadline=count,
            visible_actual_subframes=positive,
            max_actual_subframe_area=int(max_seen),
            native_time_s=t.tolist(),
            panel_center_ray_pixel_counts=areas.tolist(),
        )
    v.a.write(v.ROOT / "last-visibility.json", out)


if __name__ == "__main__":
    main()
