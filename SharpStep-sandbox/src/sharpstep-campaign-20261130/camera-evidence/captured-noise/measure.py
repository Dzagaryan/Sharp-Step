"""Calibrated photosite predictions and repeat-based squared risks on a common scale."""
from pathlib import Path
import math
import sys
import cv2
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "cfa-restoration"))
import evaluate_bank as ev
from fast import FastRestore, History
from cfa import SITES, mosaic, mhc, to8
from scipy.special import ndtr
from scipy.stats import poisson


# DN per photoelectron and Gaussian variance in DN squared, in author-provided ISO order.
PROFILES = {
    1600: (3.513262, 11.917691), 3200: (6.955588, 38.117816),
    6400: (13.486051, 130.818508), 12800: (26.585953, 484.539790),
    25600: (52.032536, 1819.818657),
}
BLACK = 240
WHITE = 4095
SPAN = WHITE - BLACK


def physical_profile(iso):
    gain, variance = PROFILES[iso]
    return SPAN / gain, math.sqrt(variance) / gain


def draw(signal, iso, rng):
    gain, variance = PROFILES[iso]
    electrons = rng.poisson(signal * (SPAN / gain / 255))
    dn = BLACK + gain * electrons + rng.normal(0.0, math.sqrt(variance), size=signal.shape)
    return np.rint(dn).clip(0, WHITE).astype("u2")


def linear(dn):
    return (np.asarray(dn, dtype="f4") - BLACK) * np.float32(255 / SPAN)


def mean_adc(iso):
    gain, variance = PROFILES[iso]
    sigma = math.sqrt(variance)
    levels = np.arange(256) * (SPAN / gain / 255)
    counts = np.arange(int(poisson.ppf(1 - 1e-14, levels[-1])) + 1)
    weights = poisson.pmf(counts[None, :], levels[:, None])
    # At any fixed count only thresholds within ten Gaussian standard deviations
    # differ materially from deterministic rounding. E[Q] = sum_j P(code > j).
    means = BLACK + gain * counts
    expected = []
    for mu in means:
        low = int(np.clip(math.floor(mu - 10 * sigma), 0, WHITE))
        high = int(np.clip(math.ceil(mu + 10 * sigma), 0, WHITE))
        thresholds = .5 + np.arange(low, high)
        expected.append(low + ndtr((mu - thresholds) / sigma).sum())
    return ((weights @ expected - BLACK) * (255 / SPAN)).astype("f4")


def net(path):
    model = FastRestore().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def filtered(raw8, dose, sigma):
    scale = 255 / dose
    out = np.empty(raw8.shape, dtype="f4")
    for y, x, _ in SITES:
        a = np.ascontiguousarray(raw8[y::2, x::2], dtype="f4")
        local = cv2.blur(a, (5, 5))
        v = cv2.blur(a * a, (5, 5)) - local * local
        noise = local * scale + (sigma * scale) ** 2
        gain = 1 - np.minimum(1, noise / np.maximum(v, .0001))
        out[y::2, x::2] = local + gain * (a - local)
    return out


def predict(codes, iso, model, nominal_ms=12):
    dose, read = physical_profile(iso)
    settings = dose * 8 / nominal_ms
    signed = linear(codes)
    raw8 = to8(signed)
    direct = np.stack([to8(mhc(a)) for a in raw8])
    outputs = {"mhc": direct}
    for sigma, label in ((3.0, "fixed"), (read, "profile")):
        frames = np.stack([to8(mhc(filtered(a, dose, sigma))) for a in raw8])
        state = History()
        features = [np.concatenate((a, b, state.update(b, dose)), axis=2) for a, b in zip(direct, frames)]
        outputs["wiener_" + label] = frames
        outputs["classic_" + label] = np.stack(ev.build(frames, dose)["four"])
        outputs["compact_" + label] = ev.output(model, np.stack(features), settings, nominal_ms, "video")
    return outputs


def repeat_targets(sensor_input, repeats, counts):
    targets = {"reuse_input": sensor_input}
    corrections = {}
    for n in counts:
        mean = repeats[:n].mean(axis=0, dtype="f4")
        targets["independent_" + str(n)] = mean
        if n >= 2:
            targets["overlap_" + str(n)] = (sensor_input + repeats[:n-1].sum(axis=0)) / n
            corrections["corrected_" + str(n)] = (
                "independent_" + str(n), np.mean(repeats[:n].var(axis=0, ddof=1), dtype="f8") / n)
    return targets, corrections


def squared(x, y):
    residual = np.subtract(x, y, dtype="f4")
    return float(np.mean(residual * residual, dtype="f8"))


def risks(prediction, targets, corrections):
    out = {k: squared(prediction, v) for k, v in targets.items()}
    for label, (original, delta) in corrections.items():
        out[label] = float(out[original] - delta)
    return out
