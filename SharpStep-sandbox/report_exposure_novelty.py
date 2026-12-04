"""Plot the frozen confirmation result and replay the scheduled synthetic frames."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_exposure import DT, PERIOD, image_replay, load
from exposure_novelty import PROTOCOL, digest, source_hashes, write_json


LABELS = {"periodic": "Равномерная съёмка", "gyro_command": "Гироскоп + команда",
          "imu_command": "Прогноз IMU + команда", "full": "Прогноз по всем сигналам"}
COLORS = {"periodic": "#626d77", "gyro_command": "#80597d", "imu_command": "#a65726", "full": "#166677"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    args = parser.parse_args()
    output = args.confirmation
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    frozen_path = Path(report["frozen"]) / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if report["frozen_sha256"] != digest(frozen_path) or frozen["sources_sha256"] != source_hashes():
        raise ValueError("The confirmation report or frozen source has changed")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    stride = protocol["image_replay"]["slot_stride"]
    with (output / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    trajectories = {}
    for batch in report["confirmation"]:
        metadata, data = load(Path(batch["path"]))
        for i, run in enumerate(metadata["runs"]):
            name = f"{metadata['seed']}-{run['environment_index']}"
            position = data["camera_position_m"][i]
            rotation = Rotation.from_quat(data["camera_orientation_wxyz"][i][:, [1, 2, 3, 0]])
            trajectories[name] = (position, rotation)
    primary = [row for row in rows if row["surface"] in ("flat", "wave")]
    image_stats = {}
    for method in LABELS:
        captured = [row for row in primary if row["method"] == method]
        by_episode = {episode: [row for row in captured if row["run"] == episode]
                      for episode in sorted({row["run"] for row in captured})}
        gaps = []
        psnr = []
        for episode, frames in by_episode.items():
            position, rotation = trajectories[episode]
            starts = np.array([100 + int(row["slot"]) * PERIOD + round(int(row["offset_ms"]) / (1000 * DT))
                               for row in frames])
            gaps.extend(np.diff(starts) * DT * 1000)
            psnr.extend(image_replay(position, rotation, start)[0] for start, frame in zip(starts, frames, strict=True)
                        if int(frame["slot"]) % stride == 0)
        low, high = protocol["clock"]["interval_limits_ms"]
        if min(gaps) < low - 1e-6 or max(gaps) > high + 1e-6:
            raise RuntimeError("A confirmation exposure violates the frozen interval limits")
        image_stats[method] = {"frames": len(psnr), "psnr_mean_db": float(np.mean(psnr)),
                               "interval_min_ms": round(float(min(gaps))), "interval_max_ms": round(float(max(gaps)))}
    write_json(output / "image_checks.json", image_stats)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    figure.suptitle("SharpStep · Независимая проверка выбора экспозиции", fontsize=15, fontweight="semibold")
    for method, label in LABELS.items():
        values = np.sort([float(row["rms_px"]) for row in primary if row["method"] == method])
        axes[0].plot(values, np.arange(1, len(values) + 1) / len(values), label=label, color=COLORS[method])
    axes[0].set(xlabel="Разброс проекции (пиксели)", ylabel="Доля кадров", ylim=(0, 1.01))
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    methods = ["periodic", "gyro_command", "imu_command"]
    for index, method in enumerate(methods):
        effect = report["primary_comparisons"][method]
        low, high = effect["interval_95_percent"]
        point = effect["reduction_percent"]
        axes[1].plot([low, high], [index, index], color=COLORS[method], linewidth=2)
        axes[1].plot(point, index, marker="o", color=COLORS[method])
    axes[1].axvline(0, color="#89909a", linewidth=1)
    axes[1].set_yticks(range(len(methods)), [LABELS[name] for name in methods])
    axes[1].set(xlabel="Снижение 95-го процентиля смаза (%)", ylim=(-0.6, 2.6))
    axes[1].invert_yaxis()
    for ax in axes:
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "confirmation.png", dpi=150)
    print(json.dumps(image_stats, indent=2))


if __name__ == "__main__":
    main()
