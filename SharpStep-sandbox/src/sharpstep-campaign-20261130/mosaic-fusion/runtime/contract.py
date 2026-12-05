"""Sensor protocol tests and known-camera numerical invariances, restricted to old VAL."""

import json, time
import cv2, numpy as np, torch
from camera import HERE, Camera, SETTINGS, unpack, W, H
from oldval import get_input, encode


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    raw, ts, gt, sens = get_input("0031", 38, 1000, 8)
    cam = Camera()
    out = {}
    checks = {}

    def rec(trial):
        cam.reset()
        obs = []
        c, a, w = sens
        for r, t in zip(raw[:2], ts[:2]):
            pass
        for stamp, arrival, omega in zip(c, a, w):
            if arrival <= ts[1] + 0.004:
                cam.push_imu(float(stamp), float(arrival), omega)
        if trial == "late_one":
            cam.push_imu(float(ts[0]), float(ts[1] + 0.005), [1e4, -1e3, 1e2])
        for i in range(2):
            fmt = "csi2" if trial == "packed" else "u16le"
            cam.process(
                encode(raw[i], fmt),
                i,
                float(ts[i]),
                1000,
                8,
                lambda f, k, im: obs.append(im.copy()),
                fmt,
            )
        return obs

    normal = rec("normal")
    checks["future_delayed_packet_identical"] = all(
        np.array_equal(a, b) for a, b in zip(normal, rec("late_one"))
    )
    checks["packed_unpacked_identical"] = all(
        np.array_equal(a, b) for a, b in zip(normal, rec("packed"))
    )
    examples = np.full((H, W), 123, "<u2")
    examples.ravel()[:4096] = np.arange(4096, dtype="u2")
    q = examples.ravel().reshape(-1, 2)
    b = np.empty((len(q), 3), "u1")
    b[:, 0] = q[:, 0] >> 4
    b[:, 1] = q[:, 1] >> 4
    b[:, 2] = (q[:, 0] & 15) | ((q[:, 1] & 15) << 4)
    want = (
        np.rint((examples.astype("f4") - 128) * np.float32(255 / 3840))
        .clip(0, 255)
        .astype("u1")
    )
    checks["all_4096_raw12_codes"] = np.array_equal(
        want, unpack(examples.tobytes(), "u16le", 128, 3968)
    ) and np.array_equal(want, unpack(b.tobytes(), "csi2", 128, 3968))
    _, _, _, (c, a, w) = get_input("0031", 38, 1000, 8)
    for name, args in dict(
        duplicate=(encode(raw[0], "u16le"), 1, float(ts[1]), 1000, 8),
        out_of_order=(encode(raw[0], "u16le"), 0, float(ts[0]), 1000, 8),
        raw_size=(b"123", 2, float(ts[2]), 1000, 8),
        wrong_gain=(encode(raw[0], "u16le"), 2, float(ts[2]), 300, 12),
        code_overflow=(
            np.full((H, W), 4096, "<u2").tobytes(),
            2,
            float(ts[2]),
            1000,
            8,
        ),
    ).items():
        try:
            cam.process(*args, lambda *unused: None)
        except ValueError:
            checks[name] = True
        else:
            checks[name] = False
    cam.reset()
    rs = []
    for i in [0, 1, 3]:
        rr = cam.process(
            encode(raw[i], "u16le"), i, float(ts[i]), 1000, 8, lambda *unused: None
        )
        rs.append(rr)
    checks["missing_imu_and_id_gap_start_clean"] = all(r["n_past"] == 0 for r in rs)
    cam.close()
    assert all(checks.values()), checks
    (HERE / "contract.json").write_text(json.dumps(checks, indent=1) + "\n")


if __name__ == "__main__":
    run()
