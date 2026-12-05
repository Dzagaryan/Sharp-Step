"""Recreate the four panels in the SharpStep report from the archived test case."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
from PIL import Image

RUNS = Path(__file__).resolve().parents[1]
RESTORER = RUNS / "trajectory-wiener-cnn-v1"
sys.path.insert(0, str(RESTORER))
from calibrated import apply
from experiment import metrics, models
from transfer import records


def choose_crop(raw):
    width, height = 104, 64
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.35)
    strength = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) ** 2
    strength += cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) ** 2
    candidates = []
    for y in range(8, raw.shape[0] - height - 7, 8):
        for x in range(8, raw.shape[1] - width - 7, 8):
            score = strength[y:y + height, x:x + width].mean()
            candidates.append((float(score), x, y))
    _, x, y = max(candidates)
    return x, y, width, height


def render(destination):
    archive = json.loads((RESTORER / "noisy-calibrated.json").read_text())
    clip = "psf-confirm-01-reverse"
    first, second = sorted((r for r in archive if r["clip"] == clip), key=lambda r: r["frame"])
    frame = second["frame"]
    assert first["frame"] < frame
    row = next(r for r in records() if r[1:3] == (clip, frame))
    family, _, _, _, raw, sharp, _, sensor, command, _, _ = row
    model = models()["rapid"]
    with (RESTORER / "strength.pkl").open("rb") as f:
        calibrator = pickle.load(f)["rapid"]
    panels = {
        "raw": raw,
        "cal_sensor": apply(model, calibrator, raw, sensor, True),
        "cal_command_sensor": apply(model, calibrator, raw, command, True),
        "sharp": sharp,
    }
    x, y, width, height = choose_crop(raw)
    scores = {}
    hashes = {}
    destination.mkdir(parents=True, exist_ok=True)
    for name, pixels in panels.items():
        hashes[name] = hashlib.sha256(pixels.tobytes()).hexdigest()
        if name != "sharp":
            value = metrics(pixels, sharp)[0]
            assert abs(second["metrics"][name][0] - value) < 1e-7
            scores[name] = value
        Image.fromarray(pixels).save(destination / (name + ".png"))
        crop = pixels[y:y + height, x:x + width]
        Image.fromarray(crop).save(destination / (name + "-crop.png"))
    result = {
        "family": family, "clip": clip, "frame": frame,
        "selection": "First numbered family; reverse branch, second registered exposure. Crop maximizes mean squared Sobel gradient of the Gaussian-smoothed input on a fixed grid, before comparing outputs.",
        "crop_xywh": [x, y, width, height],
        "full_psnr_db": scores, "sha256_rgb": hashes,
    }
    (destination / "figure.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    render(parser.parse_args().destination)
