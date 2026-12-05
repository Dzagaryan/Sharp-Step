"""Endpoint error gain by route on fixed 3D features for both anchor choices."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

root = Path(__file__).resolve().parent
r = json.loads((root / "result.json").read_text())
routes = sorted(r["routes"])
fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.9), sharey=True)
fig.subplots_adjust(left=.10, right=.98, bottom=.20, top=.81, wspace=.18)
colors = {"S0": "#225f96", "E6": "#aa541a"}
for ax, (clock, title) in zip(axes, (("own", "В собственный момент съёмки"),
                                    ("nominal", "В общий номинальный момент")), strict=True):
    ax.axvline(0, color="#555", linewidth=1)
    ax.axvline(.020, color="#437c48", linewidth=1.4, linestyle="--")
    for k, (anchor, color) in enumerate(colors.items()):
        shift = (k - .5)*.26
        for i, route in enumerate(routes):
            row = r["routes"][route]["anchors"][anchor]
            if row["same_sharp_trackable"]:
                v = row["arms"]
                effect = v["S0"][clock]["available"]["epe"] - v["E6"][clock]["available"]["epe"]
                ax.plot(effect, i+shift, marker="o" if k==0 else "^", color=color, ms=5.4, linestyle="")
        agg = r["anchors"][anchor]["comparisons"][f"{clock}-available"]["epe"]["gain"]
        lo, hi = agg["ci95"]
        ax.errorbar(agg["mean"], len(routes)+.35+shift, xerr=[[agg["mean"]-lo], [hi-agg["mean"]]],
                    capsize=3.2, color=color, marker="o" if k==0 else "^", ms=6)
    ax.axhline(len(routes)-.32, color="#bcc3c7", linewidth=.8)
    ax.grid(axis="y", linewidth=.6, color="#dde2e4")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.2f}".replace(".", ",")))
    ax.set_xlabel("Уменьшение ошибки у E6, px192")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(list(range(len(routes)))+[len(routes)+.35], [name[-2:] for name in routes]+["Среднее"])
axes[0].set_ylim(len(routes)+.85, -.8)
axes[0].set_ylabel("Маршрут")
fig.suptitle("Одинаковые 3D-ориентиры при сдвиге камеры на +6 мс", x=.10, y=.95,
             ha="left", fontsize=17, fontweight="bold")
fig.text(.10,.87,"Выигрыш — меньшая ошибка конца 12-кадрового трека при ширине 192. Справа от нуля лучше.",fontsize=10)
legend = [Line2D([0],[0], color=c, marker="o" if k=="S0" else "^", ls="", label=f"Начальные точки {k}")
          for k,c in colors.items()]
legend.append(Line2D([0],[0],color="#437c48",ls="--",label="Цель +0,020 px"))
fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.088,.066), ncol=3, frameon=False)
fig.text(.10,.043,"Пустая строка означает отсутствие совместно отслеживаемых ближних точек. Интервалы у среднего — 95% по маршрутам.",fontsize=9)
fig.savefig(root / "paired-landmarks.png", dpi=165, facecolor="white")
