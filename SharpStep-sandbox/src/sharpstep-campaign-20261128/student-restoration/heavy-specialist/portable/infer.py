"""Run the frozen GS20 specialist using only its two compact checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from adapter import CUTOFF, Specialist, enhance, strength
from reference import Student, as_rgb_array, as_rgb_tensor, causal_fields, filter_rgb

HERE = Path(__file__).resolve().parent


class FrameRestorer:
    """Full 384x216 RGB at the calibrated GS20 profile, with gyro in body FLU rad/s."""
    def __init__(self, threads=3):
        torch.set_num_threads(threads)
        frozen = json.loads((HERE / "FROZEN.json").read_text())
        layers = {}
        for name, network in (("inverse", Student()), ("correct", Specialist())):
            weight = HERE / (name + ".pt")
            with weight.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != frozen["weight_sha256"][name]:
                    raise ValueError(f"Unexpected weights in {weight.name}")
            network = network.to(memory_format=torch.channels_last)
            network.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
            layers[name] = network.eval()
        self.inverse = layers["inverse"]
        self.specialist = layers["correct"]

    @torch.inference_mode()
    def apply(self, image, guide):
        if image.shape != (216, 384, 3) or image.dtype != np.uint8:
            raise ValueError("Expected 216×384 RGB uint8")
        if guide.shape != (2, 216, 384) or guide.dtype != np.uint8:
            raise ValueError("Expected two calibrated uint8 displacement planes")
        photon = filter_rgb(image, 1000, 20)
        g = torch.from_numpy(np.ascontiguousarray(guide)).float().unsqueeze(0)
        g = ((g - 128) / 8).clamp(-4, 4).contiguous(memory_format=torch.channels_last)
        base = as_rgb_array(self.inverse(as_rgb_tensor(image), as_rgb_tensor(photon), g))
        strong = strength(guide) >= CUTOFF
        final = enhance(self.specialist, image, base, guide, gate=False) if strong else base
        return final, strong


def replay(obs_path, motion_path, output, delivery_path, threads):
    with np.load(obs_path, allow_pickle=False) as source:
        frames, images = source["frame_id"], source["noisy"]
    with np.load(motion_path, allow_pickle=False) as motion:
        t = motion["time_s"].reshape(-1)
        gyro = np.asarray(motion["imu"])
        if gyro.ndim == 3 and gyro.shape[0] == 1:
            gyro = gyro[0]
        all_centers = motion["reference_s"].reshape(-1)
    if frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer) or len(frames) != len(images):
        raise ValueError("Frame IDs must index the observed RGB array")
    if images.shape[1:] != (216, 384, 3) or images.dtype != np.uint8 or (frames < 0).any() or (np.diff(frames) <= 0).any():
        raise ValueError("Expected chronological full native GS20 RGB frames")
    if len(frames) and frames[-1] >= len(all_centers):
        raise ValueError("Camera timestamps do not cover the requested frame IDs")
    if gyro.ndim != 2 or gyro.shape[0] != len(t) or gyro.shape[1] < 3 or not np.isfinite(gyro[:, :3]).all():
        raise ValueError("Expected a timestamp and three measured gyro axes per packet")
    delivery = t if delivery_path is None else np.load(delivery_path, allow_pickle=False)
    if delivery.shape != t.shape or not np.isfinite(delivery).all() or not np.isfinite(t).all():
        raise ValueError("Measurement and delivery timestamps must be finite and in the same clock")
    if (delivery < t - 1e-10).any() or (np.diff(t) <= 0.).any():
        raise ValueError("Invalid ordering of measured timestamps or receipt before measurement")
    model = FrameRestorer(threads)
    rendered, active, guided, available = [], [], [], []
    for rgb, center in zip(images, all_centers[frames]):
        selected = (t <= center+.010+1e-10) & (delivery <= center+.010+1e-10)
        count = int(selected.sum())
        times = t[selected]
        supports_field = count >= 2 and abs(np.median(np.diff(times)) - .005) <= 1.e-6
        if not supports_field:
            rendered.append(filter_rgb(rgb, 1000, 20))
            active.append(False)
        else:
            guide, _ = causal_fields(times, gyro[selected], [center])
            image, strong = model.apply(rgb, guide[0])
            rendered.append(image)
            active.append(strong)
        available.append(count)
        guided.append(supports_field)
    np.savez_compressed(output, frame_id=frames, rgb=np.asarray(rendered, dtype="u1").reshape((-1,216,384,3)),
                        strong=np.array(active, dtype=bool), guided=np.array(guided, dtype=bool),
                        eligible_imu_count=np.array(available, dtype=int))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delivery-times", type=Path, help="NPY receipt time per measured packet in the common clock")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    replay(args.observations, args.motion, args.output, args.delivery_times, args.threads)
