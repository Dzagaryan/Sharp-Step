"""Compare two causal decoders on the same recorded camera inputs from a 30-second run."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from photon_servo import PhotonServo
from render import write_json
from score_sustained import quality


def score(case):
    vision = case / "vision"
    log = json.loads((vision / "controller.json").read_text())
    stage = json.loads((vision / "photon-stages.json").read_text())
    assert (stage["capture"], stage["restoration"]) == ("motion_c", "photon_c")
    shutters = [row["exposure_ms"] for row in log["rows"]]
    with np.load(vision / "photon-rgb.npz") as stored:
        raw = stored["noisy_rgb"]
        original = stored["enhanced_rgb"]
    n = len(raw)
    assert n == len(shutters) == len(original) == 900
    with np.load(vision / "frames.npz") as frames:
        origins = frames["origin"]
        rotations = frames["rotation"]
    predictions = {}
    with np.load(case / "physics/trajectory.npz") as z:
        action_times = z["body_command_policy_use_s"]
        command = {round(t * 200): i for i, t in enumerate(action_times) if t >= -1e-9}
        ticks = z["time_s"]
        imu, states, forces = z["imu"][0], z["joints"][0], z["contacts_n"][0]
        feet, body = z["foot_position_b_m"][0], z["body_command_m_s_rad_s"][0]
        joint = z["joint_target_issued_rad"][0]
    for mode in ["photon_c", "photon_s"]:
        with tempfile.TemporaryDirectory(prefix="sharpstep-sustained-replay-") as tmp:
            decoder = PhotonServo(tmp, log["seed"], "sensor", n, capture="fixed8", restoration=mode, light=1000)
            # The experimentally observed exposure is a shared intervention for the two postprocessors.
            decoder.choose = lambda lock: (shutters[len(decoder.plan)], "fixed")
            output = np.empty_like(original) if mode == "photon_s" else original
            for j, t in enumerate(ticks):
                decoder.telemetry(t, imu[j, :3], imu[j, 3:], states[j, :12], states[j, 12:], forces[j])
                decoder.stance(t, feet[j], forces[j])
                first = len(decoder.plan)
                decoder.prepare_exposures(t)
                for i in range(first, len(decoder.plan)):
                    assert decoder.exposure_ms(i) == shutters[i]
                    frame = decoder.restored_image({"index": i, "raw": raw[i]}, None)
                    if mode == "photon_c":
                        assert hashlib.sha256(frame).hexdigest() == stage["frames"][i]["enhanced_rgb_sha256"], (case, i)
                    else:
                        output[i] = frame
                if j in command:
                    k = command[j]
                    decoder.issued(t, body[k], joint[k])
            assert len(decoder.plan) == n
            predictions[mode] = output
    metric = quality(origins, rotations, log["scene"], log["seed"], predictions)["methods"]
    return dict(scene_seed=log["seed"], identical_candidate_frame_hashes=n, scored=metric,
                endpoint_gain_px=metric["photon_s"]["endpoint_px192"]-metric["photon_c"]["endpoint_px192"],
                psnr_gain_db=metric["photon_c"]["psnr_db"]-metric["photon_s"]["psnr_db"])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parents[1] / "runs/north-star-sustained-live-v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    args = parser.parse_args()
    case = root / "cases" / f"{args.clip}-motion_c-photon_c"
    write_json(root / f"{args.clip}-common-pixels.json", score(case))
