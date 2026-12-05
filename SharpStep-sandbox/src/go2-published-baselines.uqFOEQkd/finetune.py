"""Fine-tune the author DeepGyro checkpoint on SharpStep's development clips."""

import json
from time import perf_counter

import numpy as np
import torch

from prepare import CASES, FROZEN, HERE, RECORDINGS
from published import DeepGyro, gyro_maps
from scan_motion import imu_scale, replay_condition
from train import psnr
from train_hybrid import gradient_error


TRAINING = RECORDINGS / "go2-restoration-highres-dev.cw6LpTto/dataset"


def adapt_clips(split, stride):
    manifest = json.loads((TRAINING / "manifest.json").read_text())
    selection = json.loads((HERE / "selection.json").read_text())
    held_out = {item["seed"] for item in selection["clips"]}
    library = FROZEN / "motion"
    scale = imu_scale({}, library)
    cases = {name: replay_condition(label, library)[0] for name, label in CASES.items()}
    proxy = []
    sensor_maps = {}
    target_seeds = {"train": {7401, 7411, 7421}, "validation": {7402, 7412, 7422}}
    for row in manifest["clips"]:
        if row["split"] != split:
            continue
        seed, raw_index = row["seed"], row["raw_index"]
        assert seed in target_seeds[split] and seed not in held_out
        key = seed, raw_index
        with np.load(TRAINING / row["clip"], allow_pickle=False) as clip:
            frames, ref = clip["combined"][::stride], clip["target"][::stride]
            time = clip["reference_s"][::stride]
            ready = clip["frame_ready_s"][::stride]
        if key not in sensor_maps:
            with np.load(RECORDINGS / row["motion_source"] / "data/trajectories.npz", allow_pickle=False) as record:
                time_s, imu = record["time_s"], record["imu"][raw_index]
            data = {"reference_s": time, "combined_ready": ready}
            maps = []
            for name, case in cases.items():
                stream = case.stream(time_s, imu, scale, np.random.default_rng([741, *key]))
                camera_axes = stream.signal[:, [1, 2, 0]] * [-1, -1, 1]
                data |= {f"{name}_imu": camera_axes, f"{name}_measured": stream.reported_s,
                         f"{name}_delivered": stream.delivered_s}
                maps.append(gyro_maps(data, name, "combined", (.02, .01), frames.shape[1:3]))
            sensor_maps[key] = np.stack(maps)
        proxy.append((frames, sensor_maps[key], ref))
    if len(proxy) != 24:
        raise ValueError(f"Expected 24 {split} clips, got {len(proxy)}")
    print(f"Loaded {split}, {len(proxy)} clips and {sum(len(x[0]) for x in proxy)} frames", flush=True)
    return proxy


def tensors(images, maps, target):
    rgb = torch.from_numpy(images).to(device="cuda").permute(0, 3, 1, 2)
    gyro = torch.from_numpy(maps).to(device="cuda")
    sharp = torch.from_numpy(target).to(device="cuda").permute(0, 3, 1, 2)
    return torch.cat((rgb, gyro), dim=1).float().div_(255).contiguous(memory_format=torch.channels_last), sharp.float().div_(255)


def batch(clips, rng, count=8, crop=64):
    frame_images, gyro_maps, ref = [], [], []
    for clip_id in rng.integers(len(clips), size=count):
        inputs, signals, target = clips[clip_id]
        frame = rng.integers(len(inputs))
        case = rng.integers(len(signals))
        height, width = target.shape[1:3]
        top, left = rng.integers([height - crop + 1, width - crop + 1])
        y, x = slice(top, top + crop), slice(left, left + crop)
        frame_images.append(inputs[frame, y, x])
        gyro_maps.append(signals[case, frame, :, y, x])
        ref.append(target[frame, y, x])
    return tensors(np.stack(frame_images), np.stack(gyro_maps), np.stack(ref))


@torch.inference_mode()
def validate(model, clips):
    values = []
    for images, maps, reference in clips:
        for gyro in maps:
            x, sharp = tensors(images, gyro, reference)
            output = model(x).clamp(0, 1)
            values.extend(psnr(output[..., 8:-8, 8:-8], sharp[..., 8:-8, 8:-8]).cpu().tolist())
    return float(np.mean(values))


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    rng = np.random.default_rng(11027)
    torch.manual_seed(11027)
    train, validation = adapt_clips("train", 8), adapt_clips("validation", 48)
    model = DeepGyro(HERE / "DeepGyro.hdf5").cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 600, eta_min=3e-5)
    checkpoint = HERE / "DeepGyro-Go2.pt"
    best = -np.inf
    for step in range(1, 601):
        model.train()
        image, target = batch(train, rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(image).float()
        loss = ((output - target).square() + 1e-6).sqrt().mean() + .15 * gradient_error(output, target).mean()
        loss.backward()
        optimizer.step()
        decay.step()
        if step % 200 == 0:
            score = validate(model.eval(), validation)
            if not np.isfinite(score):
                raise ValueError("Validation loss is not finite")
            if score > best:
                torch.save({"model": model.state_dict(), "step": step, "dev_psnr_db": score}, checkpoint)
                best = score
            print(f"Step {step}, development validation PSNR {score:.3f} dB, {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
