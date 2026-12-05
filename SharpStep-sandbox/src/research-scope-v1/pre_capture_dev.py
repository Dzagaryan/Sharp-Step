"""Development diagnostic for adjustable shutter duration on archived Go2 motion."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

STAND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STAND))
from exposure_scene import HEIGHT, RENDER_RAYS, ROOM_MAX, ROOM_MIN, WIDTH, _room_intensity

SHUTTERS_MS = np.array([2, 8, 16])
READOUT_S = 0.012
ELECTRONS_PER_8MS = (100, 1000, 10000)
READ_NOISE_E = 3.0
ROWS = np.arange(2, HEIGHT, 6)
RAYS = RENDER_RAYS.reshape(HEIGHT, WIDTH, 4, 3)[ROWS, 2::6].reshape(len(ROWS), -1, 3)
CENTERS = 1.0 + np.arange(0, 151, 15) / 30


def sampled_image(times, clock, positions, rotations):
    """Sample photosites on a native 192x108 grid, with four subrays per photosite."""
    flat_times = times.ravel()
    origins = np.stack([np.interp(flat_times, clock, axis) for axis in positions.T], axis=-1)
    if not np.all((origins > ROOM_MIN) & (origins < ROOM_MAX)):
        raise ValueError("Camera left the modeled room")
    origins = origins.reshape(*times.shape, 3)
    matrices = rotations(flat_times).as_matrix().reshape(*times.shape, 3, 3)
    directions = np.einsum("trij,rpj->trpi", matrices, RAYS)
    linear = _room_intensity(origins, directions)
    return linear.reshape(*times.shape, -1, 4).mean(axis=-1)


def calculate_rows(clip, clock, position, rotation, samples):
    rotations = Slerp(clock, Rotation.from_quat(rotation[:, [1, 2, 3, 0]]))
    row_offsets = (ROWS / (HEIGHT - 1) - 0.5) * READOUT_S
    results = []
    convergence = []
    for index, center in enumerate(CENTERS):
        target = sampled_image(np.full((1, len(ROWS)), center), clock, position, rotations)[0]
        errors = {light: [] for light in ELECTRONS_PER_8MS}
        for duration in SHUTTERS_MS:
            def integrate(count):
                offsets = ((np.arange(count) + 0.5) / count - 0.5) * duration / 1000
                times = center + row_offsets[None] + offsets[:, None]
                return sampled_image(times, clock, position, rotations).mean(axis=0)

            signal = integrate(samples)
            if index == 0:
                convergence.append(float(np.abs(signal - integrate(2 * samples)).mean()))
            bias_squared = (signal - target) ** 2
            for light in ELECTRONS_PER_8MS:
                electrons = light * duration / 8
                variance = signal / electrons + (READ_NOISE_E / electrons) ** 2
                errors[light].append(float((bias_squared + variance).mean()))
        results.append({"seed": clip["seed"], "profile": clip["profile"], "split": clip["split"],
                        "center_s": center, "expected_mse": errors})
    return results, convergence


def summarize(rows, light):
    train = np.array([r["expected_mse"][light] for r in rows if r["split"] == "train"])
    validation = np.array([r["expected_mse"][light] for r in rows if r["split"] == "validation"])
    static = int(train.mean(axis=0).argmin())
    oracle = validation.min(axis=1).mean()
    best_validation_fixed = validation.mean(axis=0).min()
    return {"fixed_selected_on_train_ms": int(SHUTTERS_MS[static]),
            "validation_mean_expected_mse_by_shutter": validation.mean(axis=0).tolist(),
            "validation_oracle_choices": np.bincount(validation.argmin(axis=1), minlength=3).tolist(),
            "mse_reduction_pct_vs_train_selected_fixed": 100 * (1 - oracle / validation[:, static].mean()),
            "mse_reduction_pct_vs_best_fixed_on_validation": 100 * (1 - oracle / best_validation_fixed),
            "psnr_gain_db_from_pooled_expected_mse_vs_best_fixed": float(10 * np.log10(best_validation_fixed / oracle))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    runs = STAND / "runs"
    manifest = runs / "go2-restoration-highres-dev.cw6LpTto/dataset/manifest.json"
    clips = json.loads(manifest.read_text())["clips"]
    rows, convergence = [], []
    for source in sorted({c["motion_source"] for c in clips}):
        with np.load(runs / source / "data/trajectories.npz") as archive:
            clock = archive["time_s"]
            positions, orientations = archive["camera_position_m"], archive["camera_orientation_wxyz"]
        for clip in clips:
            # Both original scene labels use identical motion. Render each trajectory only once.
            if clip["scene"] == "covered" and clip["motion_source"] == source:
                i = clip["raw_index"]
                points, diagnostics = calculate_rows(clip, clock, positions[i], orientations[i], args.samples)
                rows.extend(points)
                convergence.extend(diagnostics)
    result = {"scope": "Development only. Whole-frame mean expected linear grayscale MSE at sampled photosites, before restoration. Oracle reads future motion. Fixed grid of reference centers on a 30 Hz clock, sparse scoring every fifteenth frame, common readout 12 ms. Simulated stationary illumination, shot and 3-electron read noise, ideal gain and no clipping, quantization or motion of objects. No deployed scheduler, network, track or hardware claim.",
              "source_manifest": str(manifest.relative_to(STAND)), "shutters_ms": SHUTTERS_MS.tolist(),
              "frames": len(rows), "train_seeds": sorted({r["seed"] for r in rows if r["split"] == "train"}),
              "validation_seeds": sorted({r["seed"] for r in rows if r["split"] == "validation"}),
              "pixel_sampling": "18 rows x 32 columns of native 192x108 room view; four subrays per location",
              "samples_per_exposure": args.samples,
              "quadrature_max_mean_abs_S_vs_2S_on_first_frame_per_trajectory": max(convergence),
              "by_light_electrons_for_unit_signal_at_8ms": {v: summarize(rows, v) for v in ELECTRONS_PER_8MS},
              "frames_by_trajectory": rows}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
