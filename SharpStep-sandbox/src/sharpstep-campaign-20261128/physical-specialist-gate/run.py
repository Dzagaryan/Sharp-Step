"""Measure the frozen motion gate's opportunity under explicit real-exposure assumptions."""
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "physical-pose"))
from data import calibration, load
sys.path.insert(0, str(here.parent / "student-restoration/heavy-specialist/portable"))
from deepgyro_ref import computeBlurfield, computeRotations
from adapter import CUTOFF, strength

h, w = 216, 384
yy, xx = np.indices((h, w), dtype="f8")


def field(rot, k, inv, check):
    transform = k @ rot @ inv
    def row(index):
        return transform[index, 0] * xx + transform[index, 1] * yy + transform[index, 2]
    z = row(2)
    bx = np.rint(row(0) / z - xx)
    by = np.rint(row(1) / z - yy)
    sign = np.where(by > 0., -1., 1.)
    result = np.stack((128. + sign * bx, 128. + sign * by)).astype("u1")
    if check:
        pair = np.concatenate([np.repeat(np.eye(3)[:, :, None], h, 2), np.repeat(rot[:, :, None], h, 2)], axis=2)
        ref = np.stack(computeBlurfield(pair, k, h, h, w))
        np.testing.assert_array_equal(result, ref)
    return result


def collect(ride):
    data, _, _ = load(ride)
    rig = calibration(data, ride)
    scale = w / rig["size"][0]
    vertical_margin = (scale * rig["size"][1] - h) / 2.
    transform = np.array([[scale, 0., (scale-1)/2], [0., scale, (scale-1)/2-vertical_margin], [0., 0., 1.]])
    k = transform @ rig["K"][0]
    inv = np.linalg.inv(k)
    measured = data["imu_t"][::2]
    omega = data["gyro"][::2] @ rig["axes"][0].T
    rows = []
    for block in range(6):
        with np.load(here.parent / "physical-pose/frames" / f"{ride}-left-{block}.npz") as stream:
            times, ids = stream["time_s"], stream["frame_id"]
        assert len(ids) == len(times) == 72
        for j, (stamp, fid) in enumerate(zip(times, ids)):
            row = dict(block=block, frame=int(fid), time=float(stamp), strength={})
            for duration_ms in (2, 5, 10):
                duration = duration_ms / 1000.
                for anchor in ("close", "middle"):
                    close = stamp if anchor == "close" else stamp + duration / 2
                    grid = np.linspace(close-duration, close, h+1)
                    lower = np.searchsorted(measured, grid[0], side="left") - 1
                    end = np.searchsorted(measured, close, side="right")
                    assert lower >= 0 and end > lower and measured[end-1] <= close
                    # Causal hold of the right endpoint if the next sensor sample is still in the future.
                    rates = np.stack([np.interp(grid, measured[lower:end], v) for v in omega[lower:end].T], axis=1)
                    rot = computeRotations(rates, grid)[:, :, -1]
                    guide = field(rot, k, inv, j == 0)
                    row["strength"][f"{duration_ms}ms_{anchor}"] = strength(guide)
            rows.append(row)
    assert len({r["frame"] for r in rows}) == 432
    summaries = {}
    for setting in rows[0]["strength"]:
        a = np.array([r["strength"][setting] for r in rows])
        live = a >= CUTOFF
        summaries[setting] = dict(n=len(a), active=int(live.sum()), fraction=float(live.mean()),
                                  q50_q90_q95_q99=np.quantile(a,[.5,.9,.95,.99]).tolist(),
                                  by_block=[int(v.sum()) for v in live.reshape(6,72)])
    return dict(rectified_size=rig["size"], scale_to_384=scale, top_crop=vertical_margin,
                K=k.tolist(), median_gyro_hz=1./np.median(np.diff(measured)),
                checked_bytewise=36, summary=summaries, frames=rows)


if __name__ == "__main__":
    result = {ride: collect(ride) for ride in ("calibration", "holdout")}
    (here / "results.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
