"""Score paired restored frames under the frozen benchmark protocol."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
import lpips

from evaluate_geometry import elapsed_shutter, load_models
from evaluate_matched_commands import CHECKPOINT
from hybrid_restoration import MotionFields, current_guidance
from model import row_batch
from paired_benchmark import DEGRADATIONS
from prepare import ARMS, CASES, FROZEN, HERE
from published import DeepGyro, gyro_author_png, gyro_maps, jcd_input, load_jcd
from train import psnr, ssim


def from_rgb(image, device):
    return torch.from_numpy(image).to(device=device).movedim(-1, -3).float() / 255


def score(prediction, reference, perceptual):
    if prediction.shape != reference.shape or not torch.isfinite(prediction).all():
        raise RuntimeError("A model returned a malformed or nonfinite image")
    prediction = prediction[:, :, 8:-8, 8:-8].contiguous().clamp(0, 1)
    reference = reference[:, :, 8:-8, 8:-8].contiguous()
    measured = torch.stack((psnr(prediction, reference), ssim(prediction, reference),
                            perceptual(2 * prediction - 1, 2 * reference - 1).flatten()), dim=1)
    return measured.cpu().numpy()


def predictions(group, nets, data, variant, spec, device, row, cache):
    frames = from_rgb(data[variant], device)
    central = frames[:, 2]
    height, width = central.shape[-2:]
    exposure, readout = elapsed_shutter(spec, variant)
    if group == "sharpstep":
        span = (spec["exposure_ms"] + spec["readout_ms"]) / 1000
        physical = MotionFields(height, width, exposure, readout, trajectory_span_s=span).to(device)
        history = frames[:, [2, 1, 0]].reshape(len(frames), 9, height, width)
        scan = row_batch(np.zeros(len(frames)), height, height, device)
        yield "raw", central
        for case in CASES:
            for arm in ARMS:
                motion = torch.from_numpy(data[f"{variant}_{case}_{arm}"]).to(device)
                _, fields = current_guidance(central, motion, physical, CHECKPOINT)
                pred = nets[CHECKPOINT](history.contiguous(memory_format=torch.channels_last), fields, scan)
                yield f"sharpstep_{case}_{arm}", pred
    elif group in ("deep", "deep_adapted"):
        if group == "deep":
            blind = nets["deepblind"](central.contiguous(memory_format=torch.channels_last))
            yield "deepblind", blind
        for case in CASES:
            key = (row["seed"], row["raw_index"], variant, case)
            if key not in cache:
                cache[key] = gyro_maps(data, case, variant, (exposure, readout), (height, width))
            maps = torch.as_tensor(cache[key], device=device, dtype=torch.float32) / 255
            model_input = torch.cat((central, maps), 1).contiguous(memory_format=torch.channels_last)
            restored = nets["deepgyro"](model_input)
            if group == "deep":
                yield f"deepgyro_{case}", restored
                yield f"deepgyro_{case}_author_png", gyro_author_png(restored)
            else:
                yield f"deepgyro_adapted_{case}", restored
            if row["scene"] == "obstacles":
                del cache[key]
    elif group == "jcd":
        images = jcd_input(frames, variant)
        restored = []
        for frame in images.split(1):
            output, _, _ = nets["jcd"](frame)
            restored.append(output[0][:, [2, 1, 0]])
        yield "jcd", torch.cat(restored)
    elif group == "mo":
        for case in CASES:
            prediction = from_rgb(data[f"mo_{case}"], device)
            yield f"mo_{case}", prediction
    else:
        raise ValueError(group)


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("sharpstep", "deep", "deep_adapted", "jcd", "mo"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    group = args.group
    output = args.output or HERE / f"frames-{group}.jsonl"
    selection = json.loads((HERE / "selection.json").read_text())
    spec = selection["camera"]
    device = "cuda"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    perceptual = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    if group == "sharpstep":
        nets, _ = load_models([CHECKPOINT], FROZEN / "weights", device)
        variants = DEGRADATIONS
    elif group == "deep":
        nets = {name.lower(): DeepGyro(HERE / f"{name}.hdf5").to(device, memory_format=torch.channels_last).eval()
                for name in ("DeepBlind", "DeepGyro")}
        variants = ("blur_only", "combined")
    elif group == "deep_adapted":
        model = DeepGyro(HERE / "DeepGyro.hdf5").to(device, memory_format=torch.channels_last).eval()
        adapted = torch.load(HERE / "DeepGyro-Go2.pt", map_location=device, weights_only=True)
        model.load_state_dict(adapted["model"])
        print(f"Selected step {adapted['step']} at {adapted['dev_psnr_db']:.3f} dB on development validation", flush=True)
        nets = {"deepgyro": model}
        variants = ("blur_only", "combined")
    elif group == "jcd":
        nets = {"jcd": load_jcd(device)}
        variants = ("blur_only", "combined")
    else:
        nets = {}
        variants = ("rolling_only",)
    clips = selection["clips"][:args.limit]
    cache = {}
    with output.open("w") as file:
        for n, row in enumerate(clips, 1):
            with np.load(HERE / "samples" / row["clip"], allow_pickle=False) as clip:
                reference = from_rgb(clip["target"], device)
                for variant in variants:
                    if group == "mo":
                        with np.load(HERE / "mo-output" / row["clip"], allow_pickle=False) as restored:
                            data = {variant: clip[variant], **restored}
                    else:
                        data = {variant: clip[variant]}
                        if group != "jcd":
                            data |= {name: clip[name] for name in clip.files
                                     if name.startswith(f"{variant}_") or name in ("reference_s",) or
                                     name.startswith(("sparse_", "fast_"))}
                    for method, prediction in predictions(group, nets, data, variant, spec, device, row, cache):
                        scores = score(prediction, reference, perceptual)
                        for item, values in zip(row["samples"], scores, strict=True):
                            entry = {key: row[key] for key in ("clip", "seed", "surface", "profile", "scene")}
                            entry |= item | {"variant": variant, "method": method}
                            entry |= dict(zip(("psnr_db", "ssim", "lpips"), values.tolist(), strict=True))
                            file.write(json.dumps(entry, allow_nan=False) + "\n")
            file.flush()
            if n % 48 == 0 or n == len(clips):
                print(f"{group} scored {n}/{len(clips)} clips", flush=True)


if __name__ == "__main__":
    main()
