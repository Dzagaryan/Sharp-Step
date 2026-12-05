"""Evaluate one causal stream per indoor CRVD scene and ISO on measured photosites."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import cv2
import numpy as np
import tifffile
import torch

from measure import BASE, HERE, PROFILES, linear, mosaic, net, predict, repeat_targets, risks
sys.path.insert(0, str(HERE.parent))
from field_contract import crop_rggb, validate_pixels


def read_tile(path):
    payload = path.read_bytes()
    with tifffile.TiffFile(io.BytesIO(payload)) as tiff:
        if len(tiff.pages) != 1:
            raise ValueError(f"{path}: expected one primary photosite IFD")
        page = tiff.pages[0]
        if page.samplesperpixel != 1 or int(page.photometric) not in (1, 32803):
            raise ValueError(f"{path}: expected a single-plane TIFF")
        orientation = page.tags.get(274)
        if orientation and int(orientation.value) != 1:
            raise ValueError(f"{path}: unexpected row orientation")
        pattern = page.tags.get(33422)
        if pattern and list(pattern.value) != [1, 2, 0, 1]:
            raise ValueError(f"{path}: embedded CFA does not match the documented GBRG")
        image = validate_pixels(page.asarray(), "GBRG", 12)
    height, width = image.shape
    crop, offset = crop_rggb(image, "GBRG", (width-384)//2, (height-216)//2)
    crop = crop.copy()
    meta = {"file": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
            "width_height": [width, height], "crop_xy": offset,
            "crop_sha256": hashlib.sha256(crop.tobytes()).hexdigest()}
    return crop, meta


def scan(directory, position, mode):
    first = directory / f"frame{position}_noisy0.tiff"
    if mode == "published":
        references = [directory / f"frame{position}_clean.tiff"]
    else:
        pattern = re.compile(r"frame" + str(position) + r"_noisy([1-9][0-9]*)\.tiff")
        indexed = [(int(m.group(1)), p) for p in directory.glob(f"frame{position}_noisy*.tiff")
                   if (m := pattern.fullmatch(p.name))]
        references = [p for i, p in sorted(indexed)]
        if not references:
            raise ValueError(f"{directory}, frame {position}: no independent noisy repeat supplied")
    loaded = [read_tile(p) for p in [first, *references]]
    shape = loaded[0][1]["width_height"]
    if any(entry["width_height"] != shape for _, entry in loaded):
        raise ValueError("input and reference frame dimensions differ")
    hashes = [entry["crop_sha256"] for _, entry in loaded]
    if len(set(hashes)) != len(hashes):
        raise ValueError("input or reference crop is duplicated within one exposure position")
    return loaded


def evaluate(directory, iso, model, mode, nominal_ms):
    frames = [scan(directory, j, mode) for j in range(1, 8)]
    crop_ids = [meta["crop_sha256"] for frame in frames for _, meta in frame]
    if len(set(crop_ids)) != len(crop_ids):
        raise ValueError("one measurement was reused across positions or inside the model history")
    all_geometry = {(tuple(meta["crop_xy"]), tuple(meta["width_height"])) for frame in frames for _, meta in frame}
    if len(all_geometry) != 1:
        raise ValueError("frame geometry changed along the sequence")
    input_codes = np.stack([frame[0][0] for frame in frames])
    outputs = predict(input_codes, iso, model, nominal_ms)
    metrics = {}
    for i, frame in enumerate(frames):
        source = linear(input_codes[i])
        refs = np.stack([linear(code) for code, _ in frame[1:]])
        if mode == "published":
            targets, corrections = {"published_overlap_unknown": refs[0]}, {}
        else:
            counts = sorted({n for n in (1, 2, 4, 8, len(refs)) if n <= len(refs)})
            targets, corrections = repeat_targets(source, refs, counts)
        methods = {"input": source, **{k: mosaic(v[i]) for k, v in outputs.items()}}
        metrics[i+1] = {k: risks(v, targets, corrections) for k, v in methods.items()}
    site_mse = {}
    for method in metrics[1]:
        fields = set.intersection(*(set(m[method]) for m in metrics.values()))
        site_mse[method] = {k: float(np.mean([m[method][k] for m in metrics.values()])) for k in sorted(fields)}
    return {"frames": [[meta for _, meta in frame] for frame in frames],
            "mse_each_position_rgb8_units": metrics, "sequence_mean_site_mse": site_mse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with scene7/ISO12800 etc.")
    parser.add_argument("--scenes", type=int, nargs="+", default=list(range(7, 12)))
    parser.add_argument("--iso", type=int, nargs="+", choices=list(PROFILES), default=list(PROFILES))
    parser.add_argument("--reference", choices=("repeats", "published"), default="repeats")
    parser.add_argument("--model-exposure-ms", type=float, default=12.,
                        help="assumed metadata for frozen network, normalized shot dose is preserved")
    parser.add_argument("--weights", type=Path, default=BASE / "cfa-camera-transfer/weights/train/y.pt")
    args = parser.parse_args()
    if not np.isfinite(args.model_exposure_ms) or args.model_exposure_ms <= 0:
        parser.error("positive model exposure required")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = net(args.weights)
    study = {"root": str(args.root), "model_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
             "source_phase": "GBRG", "black": 240, "white": 4095, "reference": args.reference,
             "model_exposure_ms_assumed": args.model_exposure_ms, "data": {}}
    for scene in args.scenes:
        for iso in args.iso:
            directory = args.root / f"scene{scene}" / f"ISO{iso}"
            study["data"][f"{scene}/{iso}"] = evaluate(directory, iso, model, args.reference, args.model_exposure_ms)
    print(json.dumps(study, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
