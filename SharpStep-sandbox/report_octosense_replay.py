"""Plot the observed real-frame effects relative to the learned IMU baseline."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "periodic": "Равномерный отбор",
    "gyro_command": "Гироскоп + джойстик",
    "joints": "IMU + джойстик + суставы",
    "contacts": "IMU + джойстик + датчики лап",
    "full": "Все сигналы",
}


def plot(run: Path) -> None:
    report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    blocks = report["scores_by_block"]
    aggregate = report["pooled_descriptive"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True, layout="constrained")
    for index, method in enumerate(LABELS):
        y = np.full(len(blocks), float(index))
        for axis, field, scale in zip(axes, ("mean_stereo_matches", "track_survival"), (1, 100), strict=True):
            paired = [scale * (block["scores"][method][field] - block["scores"]["imu_command"][field])
                      for block in blocks if block["scores"][method][field] is not None
                      and block["scores"]["imu_command"][field] is not None]
            axis.plot(paired, y[:len(paired)], "o", color="#88aabc", markersize=5)
            if aggregate[method][field] is not None and aggregate["imu_command"][field] is not None:
                combined = scale * (aggregate[method][field] - aggregate["imu_command"][field])
                axis.plot(combined, index, "D", color="#164d66", markersize=6)
    axes[0].set(yticks=range(len(LABELS)), yticklabels=list(LABELS.values()))
    axes[0].invert_yaxis()
    for axis, label in zip(axes, ("Стереосовпадения, шт. на кадр", "Сохранение треков, п. п."), strict=True):
        axis.set_xlabel(label)
        axis.axvline(0, color="#555555", linewidth=.9)
        axis.grid(axis="x", alpha=.25)
    axes[-1].plot([], [], "o", color="#88aabc", label="Отрезок записи")
    axes[-1].plot([], [], "D", color="#164d66", label="Совокупная оценка")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Go2-W · Разница относительно IMU и джойстика на реальных кадрах")
    fig.savefig(run / "octosense_replay.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)
