"""File, phase, estimator, causal-application and reference-overlap regressions."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import tifffile
import cv2
import torch

from crvd import evaluate, read_tile, scan
from measure import BASE, BLACK, PROFILES, SPAN, draw, linear, mean_adc, mosaic, net, physical_profile, predict, repeat_targets, risks, squared


def expect_error(fun):
    try:
        fun()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    iso = 12800
    rng = np.random.default_rng(550144)
    checks = []
    # Enumerating independent symmetric +/-1 repeats gives known unbiased risk.
    corrected = []
    uncorrected = []
    for a in (-1., 1.):
        for b in (-1., 1.):
            ref = np.array([a, b], dtype="f4")[:, None]
            ts, cs = repeat_targets(np.zeros(1, "f4"), ref, (2,))
            r = risks(np.array([2.], dtype="f4"), ts, cs)
            corrected.append(r["corrected_2"])
            uncorrected.append(r["independent_2"])
    np.testing.assert_allclose([np.mean(corrected), np.mean(uncorrected)], [4., 4.5])
    checks.append("finite repeat risk identity including unbiased two-repeat cross product")
    for preset in PROFILES:
        dose, read = physical_profile(preset)
        assert 70 < dose < 1200 and .7 < read < 1.1
        signals = np.broadcast_to(np.array([0, 40, 128, 252, 255], dtype="u1"), (20000, 5))
        codes = draw(signals, preset, rng)
        np.testing.assert_allclose(linear(codes).mean(axis=0, dtype="f8"), mean_adc(preset)[signals[0]], atol=.48)
    checks.append("five ISO profiles with independent mean test including zero and white clipping")
    model = net(BASE / "cfa-camera-transfer/weights/train/y.pt")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        h, w = 224, 390
        yy, xx = np.indices((h, w))
        rgb = np.stack([(xx % 120) + 60, (yy % 130) + 40, (yy+xx) % 80 + 20], axis=-1).astype("u1")
        pattern = np.array([[1, 2], [0, 1]])
        signal = rgb[yy, xx, pattern[yy % 2, xx % 2]]
        for j in range(1, 8):
            clean = np.roll(signal, 2*j, axis=1)
            for k in range(3):
                tifffile.imwrite(root / f"frame{j}_noisy{k}.tiff", draw(clean, iso, rng))
            tifffile.imwrite(root / f"frame{j}_clean.tiff", np.rint(BLACK + clean.astype("f4")*SPAN/255).astype("u2"))
        signal_tile, meta = read_tile(root / "frame1_clean.tiff")
        x, y = meta["crop_xy"]
        assert y % 2 == 1 and x % 2 == 0
        expected = np.roll(rgb, 2, axis=1)[y:y+216, x:x+384]
        np.testing.assert_allclose(linear(signal_tile), mosaic(expected), atol=.034)
        checks.append("native GBRG source phase, no interpolation, matching RGGB crop in all three colors")
        outputs = evaluate(root, iso, model, "repeats", 12.)
        published = evaluate(root, iso, model, "published", 12.)
        assert set(outputs["mse_each_position_rgb8_units"]) == set(range(1, 8))
        assert "corrected_2" in outputs["sequence_mean_site_mse"]["compact_profile"]
        assert set(published["sequence_mean_site_mse"]["compact_profile"]) == {"published_overlap_unknown"}
        base = np.stack([read_tile(root / f"frame{j}_noisy0.tiff")[0] for j in range(1, 8)])
        changed = base.copy()
        changed[4:] = 4095 - changed[4:]
        original = predict(base, iso, model)
        poisoned = predict(changed, iso, model)
        for tag in original:
            np.testing.assert_array_equal(original[tag][:4], poisoned[tag][:4])
        checks.append("both reference modes, all seven assignments, zero future dependence for all seven estimators")
        input_file = root / "frame1_noisy0.tiff"
        (root / "frame1_noisy3.tiff").write_bytes(input_file.read_bytes())
        expect_error(lambda: scan(root, 1, "repeats"))
        (root / "frame1_noisy3.tiff").unlink()
        tifffile.imwrite(root / "rgb.tiff", expected)
        expect_error(lambda: read_tile(root / "rgb.tiff"))
        tifffile.imwrite(root / "invalid.tiff", np.full((224, 390), 4096, dtype="u2"))
        expect_error(lambda: read_tile(root / "invalid.tiff"))
        (root / "frame7_noisy2.tiff").write_bytes(input_file.read_bytes())
        expect_error(lambda: evaluate(root, iso, model, "repeats", 12.))
        checks.append("reject a duplicate within position, duplicate from earlier model history, RGB and out-of-range ADC")
    report = {"scope": "generated TIFF fixture only", "checks": checks, "synthetic_positions": 7,
              "profile_count": len(PROFILES), "project_native_physical_crvd_positions": 0}
    out = json.dumps(report, indent=1) + "\n"
    if args.out:
        args.out.write_text(out)
    print(out)


if __name__ == "__main__":
    main()
