"""Replay a fixed exposure schedule with synthetic rolling-shutter readout."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluate_exposure import DT, EXPOSURE, METHODS, SUBFRAMES, WEIGHTS, load
from exposure_scene import HEIGHT, render_rolling_subframes, render_subframes


def psnr(image: np.ndarray, reference: np.ndarray) -> float:
    return -10 * math.log10(max(float(np.mean(np.square(image - reference))), 1e-12))


def replay(position: np.ndarray, rotation: Rotation, starts: np.ndarray, readout_s: float):
    """Return the integrated frame and sharp row-wise and global references."""
    sample_times = np.arange(len(position)) * DT
    interp_rot = Slerp(sample_times, rotation)
    row_delay = np.linspace(0, readout_s, HEIGHT)
    for start in starts:
        times = start + SUBFRAMES[:, None] * DT + row_delay
        row_position = np.column_stack([np.interp(times.ravel(), sample_times, p) for p in position.T])
        row_rotation = interp_rot(times.ravel()).as_matrix()
        frames = render_rolling_subframes(
            row_position.reshape(len(SUBFRAMES), HEIGHT, 3), row_rotation.reshape(len(SUBFRAMES), HEIGHT, 3, 3),
        )
        blurred = np.tensordot(WEIGHTS, frames, axes=1)
        center = start + (EXPOSURE * DT + readout_s) / 2
        reference_position = np.array([[np.interp(center, sample_times, p) for p in position.T]])
        global_reference = render_subframes(reference_position, interp_rot([center]).as_matrix())[0]
        yield blurred, frames[EXPOSURE // 2], global_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readout_ms", type=float, default=10.0)
    args = parser.parse_args()
    if not math.isfinite(args.readout_ms) or args.readout_ms < 0:
        parser.error("readout_ms must be finite and nonnegative")

    evaluation = json.loads((args.evaluation / "metrics.json").read_text(encoding="utf-8"))
    _, data = load(Path(evaluation["test"]))
    with (args.evaluation / "frames.csv").open(encoding="utf-8", newline="") as input_file:
        rows = [row for row in csv.DictReader(input_file) if row["image_psnr_db"]]
    results = []
    demo_frames = {}
    example = next((row for row in rows if row["profile"] == "combined" and row["slot"] == "30"), rows[0])
    readout_s = args.readout_ms / 1000
    for run in sorted({int(row["run"]) for row in rows}):
        selected = [row for row in rows if int(row["run"]) == run]
        position = data["camera_position_m"][run]
        quats = data["camera_orientation_wxyz"][run][:, [1, 2, 3, 0]]
        starts = np.array([float(row["exposure_start_s"]) for row in selected])
        captures = replay(position, Rotation.from_quat(quats), starts, readout_s)
        for row, (blurred, sharp_rows, sharp_global) in zip(selected, captures, strict=True):
            results.append({
                **row,
                "rolling_blur_psnr_db": psnr(blurred, sharp_rows),
                "rolling_vs_global_psnr_db": psnr(blurred, sharp_global),
            })
            if (row["run"], row["slot"]) == (example["run"], example["slot"]):
                demo_frames[row["method"]] = (blurred, sharp_rows, sharp_global)
    metrics = {}
    for method in METHODS:
        selected = [row for row in results if row["method"] == method]
        metrics[method] = {"frames": len(selected)}
        for key in ("rolling_blur_psnr_db", "rolling_vs_global_psnr_db"):
            scores = np.array([row[key] for row in selected])
            metrics[method][key] = {"mean": float(scores.mean()), "p05": float(np.quantile(scores, 0.05))}
    args.output.mkdir()
    report = {"source_evaluation": str(args.evaluation), "readout_ms": args.readout_ms,
              "exposure_ms": evaluation["exposure_ms"], "methods": metrics}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "frames.csv").open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(METHODS), 3, figsize=(9, 7.2), layout="constrained")
    figure.suptitle(f"Rolling shutter · экспозиция {evaluation['exposure_ms']:g} мс · считывание {args.readout_ms:g} мс")
    for index, (method, label) in enumerate(METHODS.items()):
        for axis, image, title in zip(axes[index], demo_frames[method],
                                     ("Экспозиция", "Резкие строки", "Резкий глобальный кадр"), strict=True):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.set_title(f"{title}\n{label}" if title == "Экспозиция" else title, fontsize=9)
            axis.axis("off")
    figure.savefig(args.output / "frames.png", dpi=155)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
