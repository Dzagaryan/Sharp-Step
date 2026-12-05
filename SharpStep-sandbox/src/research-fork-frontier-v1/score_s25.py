"""Supplement the locked scorer with two archived S25 observers on the identical paired images."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent / "research-scope-v1"
sys.path.insert(0, str(SCOPE))
import fork_quality as fq


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimates(record, unused):
    stream = fq.SensorCondition(10, 20).stream(record["time"], record["imu"], np.load(fq.LIB / "imu_scale.npy"),
                                               np.random.default_rng(0))
    poses = {}
    with np.load(fq.LIB / "10Hz_20ms-wait25.npz") as weights:
        for stance, mode in (("nominal", fq.BASELINE), ("absent", "imu")):
            view = fq.with_stance_stream(record, {"rate_hz": 100, "delay_ms": 5}) if stance == "nominal" else record
            inputs = fq.control_inputs(view, stream, fq.SPAN, 25, only_mode=mode)
            params = [weights[f"{mode}_{k}"] for k in ("mean", "scale", "intercept", "weights")]
            poses[f"S25_{stance}"] = fq.predict_control(mode, inputs, params).astype(np.float32)
    return poses


ORIGINAL_SCORER = fq.score_images


def score_images(raw, sharp, depth, track, centers, poses, model, physical, indices):
    # The frozen scorer uses B only as a shape template when it inserts the zero-guidance A arm.
    # Reuse the B slot for S25_nominal to avoid spending compute on arms scored by the primary run.
    selected = {"B": poses["S25_nominal"], "S25_absent": poses["S25_absent"]}
    count, scores = ORIGINAL_SCORER(raw, sharp, depth, track, centers, selected, model, physical, indices)
    scores["S25_nominal"] = scores.pop("B")
    return count, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=SCOPE / "fork_confirmation_recordings")
    parser.add_argument("--design", type=Path, default=SCOPE / "fork_confirmation_design.json")
    parser.add_argument("--output", type=Path, default=HERE / "per_seed")
    parser.add_argument("--seeds", type=int, nargs="*")
    args = parser.parse_args()
    fq.cv2.setNumThreads(1)
    fq.torch.set_num_threads(3)
    fq.torch.set_num_interop_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    model = fq.load_models([fq.CHECKPOINT], fq.TRAIN / "models", "cpu")[0][fq.CHECKPOINT]
    physical = fq.MotionFields(fq.HEIGHT, fq.WIDTH, fq.EXPOSURE_S, fq.READOUT_S)
    sources = [HERE/"registration.json", args.design, Path(__file__), Path(fq.__file__), fq.LIB/"10Hz_20ms-wait25.npz",
               fq.LIB/"imu_scale.npy", fq.TRAIN/"models"/f"{fq.CHECKPOINT}.pt"]
    signature = {str(p.resolve()): digest(p) for p in sources}
    plan = fq.read(args.design)
    with patch.object(fq, "estimates", estimates), patch.object(fq, "score_images", score_images), fq.torch.inference_mode():
        for pair in plan["pairs"]:
            seed = pair["seed"]
            if args.seeds is not None and seed not in args.seeds:
                continue
            files = list(args.recordings.glob(f"exposure-restoration-state-*-{seed}/data/metadata.json"))
            if not files or not (files[0].parent/"trajectories.npz").exists():
                print(f"pair {seed} has no complete recording", flush=True)
                continue
            if len(files) != 1:
                raise ValueError(f"Non-unique input for {seed}")
            folder = files[0].parent
            inputs = {**signature, "raw_motion": digest(folder/"trajectories.npz"), "metadata": digest(files[0])}
            target = args.output/f"{seed}.json"
            if target.exists():
                if fq.read(target)["inputs_sha256"] != inputs:
                    raise ValueError(f"stale scoring inputs for {seed}")
                continue
            temporary = target.with_suffix(".tmp")
            fq.evaluate_pair(folder, pair["onset_s"], temporary, model, physical, None)
            record = fq.read(temporary)
            record["inputs_sha256"] = inputs
            temporary.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
            temporary.replace(target)
            print(f"scored supplemental pair {seed}", flush=True)


if __name__ == "__main__":
    main()
