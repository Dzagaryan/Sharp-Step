"""Draw the preregistered simultaneous quality intervals and their operational limits."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text())
    comparisons = result["b_loss_relative_to_ref"]
    keys = ("C_nominal", "D_nominal", "C_absent", "D_absent")
    labels = ["Опора 100 Гц, сразу", "Опора 100 Гц, ждать ≤25 мс",
              "Без потока опоры, сразу", "Без потока опоры, ждать ≤25 мс"]
    fig, plots = plt.subplots(1, 3, figsize=(10.7, 3.8), sharey=True)
    for ax, (item, title, scale) in zip(plots, [
        ("endpoint", "Ошибка трека, px при ширине 192", 1.),
        ("retention", "Потеря удержания, п. п.", 100.),
        ("psnr", "Потеря PSNR, дБ", 1.)], strict=True):
        for y, key in enumerate(keys):
            interval = comparisons[key][item]
            mean, low, high = [interval[k] * scale for k in ("mean_loss", "low", "high")]
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], marker="o",
                        color="#155571", linewidth=1.9, markersize=5, capsize=4)
        ax.axvline(0, color="#a6adb3", lw=1)
        ax.axvline(comparisons[keys[0]][item]["margin"] * scale, color="#bd5235", linestyle="--", lw=1.8)
        ax.set_xlabel(title, fontsize=9)
        ax.grid(axis="x", alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
    plots[0].set_yticks(range(len(labels)), labels)
    plots[0].invert_yaxis()
    fig.suptitle("Что теряет восстановитель, получая только команды корпуса?",
                 x=.02, ha="left", weight="bold", fontsize=14)
    fig.text(.02, .865, "Разность с указанной полной политикой при IMU 10 Гц и доставке 20 мс.", fontsize=10)
    fig.text(.02, .052, "Полосы — одновременные 95%-е интервалы по парным прогонам. "
             "Правее красного штриха потери превышают допуск.", fontsize=9)
    fig.subplots_adjust(left=.238, right=.985, top=.78, bottom=.22, wspace=.29)
    fig.savefig(args.figure, dpi=165)


if __name__ == "__main__":
    main()
