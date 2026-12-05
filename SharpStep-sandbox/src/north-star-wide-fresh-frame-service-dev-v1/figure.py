"""Plot the observed trade-off in the 24 assigned paired phase runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE.parent / "north-star-wide-adc-phase-live-dev-v1/results.json").read_text())
    optics = json.loads((HERE.parent / "north-star-wide-adc-phase-optics-dev-v1/results.json").read_text())
    _, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), layout="constrained")
    ax, bx = axes
    x = np.arange(3)
    heads = ("S", "C", "L")
    width = .25
    for shift, arm, label, key, color in (
        (-1, "0", "Исходная фаза", "scheduled_p95", "#395370"),
        (0, "7", "Ранняя, от общего центра", "scheduled_p95", "#008873"),
        (1, "7", "Ранняя, от своего центра", "own_p95", "#c5692e"),
    ):
        arr = [data["arms"][h+arm][key] for h in heads]
        bars = ax.bar(x+shift*width, arr, width=width, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(1000/30, ls="--", color="#545454", lw=1)
    ax.set(ylabel="p95 до применения мотором, мс", ylim=(0,47), title="Когда привод получил RGB")
    ax.set_xticks(x, ["Датчики", "Датчики\n+ команды", "Датчики\nадапт. затвор"])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.15), fontsize=8)
    for shift, clock, label, color in (
        (-.5, "own", "В момент раннего снимка", "#c5692e"),
        (.5, "common", "В момент, нужный контроллеру", "#008873"),
    ):
        arr = [optics["contrasts"][f"{h}7 vs {h}0/{clock}"]["full"]["mean"] for h in heads]
        bars = bx.bar(x+shift*.34, arr, width=.34, color=color, label=label)
        for bar, val in zip(bars, arr):
            bx.text(bar.get_x()+bar.get_width()/2, val-.08 if val < -.5 else val+.08,
                    f"{val:+.2f}", ha="center", va="top" if val < -.5 else "bottom", fontsize=9)
    bx.axhline(-.10, ls="--", color="#545454", lw=1)
    bx.set(ylabel="Ранняя минус исходная, полный PSNR, дБ", ylim=(-2.7,.65),
           title="Что видно на изображении")
    bx.set_xticks(x, ["Датчики","Датчики\n+ команды","Датчики\nадапт. затвор"])
    bx.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5,-.15))
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.18)
    plt.gcf().suptitle("Сдвиг затвора на 7,5 мс при непрерывной съёмке Go2", fontsize=15)
    plt.savefig(HERE / "early-shutter.png", dpi=165)


if __name__ == "__main__":
    main()
