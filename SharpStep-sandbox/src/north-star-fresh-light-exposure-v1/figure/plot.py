"""Draw each route separately so that the four-state uncertainty remains visible."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

ROOT = Path(__file__).resolve().parent
d = json.loads((ROOT.parent / "results.json").read_text())
levels = [50, 200, 1000, 5000]
names = ["Ровная прямая", "Волнистая прямая", "Разгон, поворот, стоп", "Неровный поворот"]
colors = ["#4997b7", "#72a38b", "#b97959", "#9877b3"]
fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.9), layout="constrained")
for ax, a, b, metric, title, ylabel in zip(
        axes, ("fixed20", "fixed20", "frame-S"), ("fixed8", "fixed8", "frame-F"),
        ("epe", "full", "epe"), ("Короткая выдержка", "Короткая выдержка", "Добавление команд"),
        ("Снижение ошибки трека, px192", "Изменение полного PSNR, дБ", "Снижение ошибки трека, px192"), strict=True):
    values = []
    for ix, (color, label) in enumerate(zip(colors, names, strict=True)):
        y = []
        for level in levels:
            record = d[f"{level}/all"]["routes"][ix]["means"]
            y.append((record[a][metric]-record[b][metric]) if metric=="epe" else (record[b][metric]-record[a][metric]))
        values.append(y)
        ax.plot(levels, y, color=color, alpha=0.85, linewidth=1.1, marker="o", markersize=3.5, label=label)
    ax.plot(levels, np.mean(values,axis=0), color="#11283d", linewidth=2.5, marker="D", markersize=4, label="Среднее по маршрутам")
    ax.axhline(0, color="#879298", linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xticks(levels, labels=["50","200","1 000","5 000"])
    ax.xaxis.set_minor_locator(mtick.NullLocator())
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Фотоэлектроны на белом за 8 мс", fontsize=9)
    ax.grid(axis="y", color="#dbe1e5", linewidth=.65)
    ax.spines[["top","right"]].set_visible(False)
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:g}".replace(".", ","))
    ax.tick_params(axis="both", labelsize=9)
axes[2].axhline(.020, color="#7b5341", linewidth=1, linestyle="--",label="Цель +0,020 px192")
handles, labels = axes[2].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
fig.suptitle("Выдержка 8 мс против 20 мс и вклад команд при четырёх уровнях света", fontsize=14, fontweight="bold")
fig.savefig(ROOT / "exposure-by-light.png", dpi=180, facecolor="white")
