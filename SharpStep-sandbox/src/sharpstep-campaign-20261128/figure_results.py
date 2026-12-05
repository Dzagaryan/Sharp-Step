"""Recreate the three panels from route-level numerical artifacts, without fitting models."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parent
with (root / "forecast-confirm/family-effects.csv").open() as stream:
    families = list(csv.DictReader(stream))
missions = json.loads((root / "physical-forecast-missions/full-state/proper-state/results.json").read_text())
windows = [json.loads(path.read_text()) for path in sorted((root / "specialist-track/scores").glob("*.json"))]
tracks = [row["methods"] for row in windows if row["primary"]]
assert (len(families), len(missions["missions"]), len(tracks)) == (18, 14, 30)
teal, blue, grey = "#00756e", "#315b97", "#56616a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "axes.axisbelow": True,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), gridspec_kw={"wspace": .48})
fig.subplots_adjust(left=.065, right=.99, bottom=.20, top=.74)
fig.suptitle("От прогноза движения камеры к сопровождению ориентира",
             y=.965, fontsize=17, fontweight="bold")

ax = axes[0]
gain = np.array([float(r["gain"]) for r in families])
x = np.arange(1, len(gain) + 1)
ax.axhline(0, color="#788188", lw=.9)
ax.scatter(x, gain, color=teal, s=27)
ax.axhline(gain.mean(), color=teal, lw=1.4, ls="--")
ax.text(9., gain.mean()+.008, f"Среднее {gain.mean():.3f}".replace(".", ","), color=teal, fontsize=9)
ax.set(xlabel="Семейство поворотов", ylabel="Снижение ошибки следа, px192", xticks=[1, 6, 12, 18])
ax.set_title("Симуляция Go2\nРанний план и след смаза", loc="left", fontsize=12, pad=12)

ax = axes[1]
for case in missions["missions"].values():
    gains = [100 * (1 - case[k]["current"] / case[k]["body"]) for k in ("all", "updates")]
    ax.plot([0, 1], gains, color="#9eabb4", lw=.8, alpha=.8, zorder=1)
    ax.scatter([0, 1], gains, c=[blue, teal], s=13, zorder=2)
for position, k in enumerate(("all", "updates")):
    result = missions["comparisons"][k]["body"]["current"]
    estimate, (lo, hi) = result["pct"], result["ci_pct"]
    ax.errorbar(position + .11, estimate, yerr=[[estimate-lo], [hi-estimate]], color="#17252d",
                marker="D", capsize=3, markersize=5, zorder=3)
ax.axhline(0, color="#788188", lw=.9)
ax.set(xlim=(-.28, 1.50), ylabel="Снижение ошибки вращения, %", xticks=[0, 1],
       xticklabels=["Все пригодные\nкадры", "После изменения\nуставки"])
ax.set_title("Физический ANYmal\nКоманда при полной проприоцепции", loc="left", fontsize=12, pad=12)

ax = axes[2]
db = np.array([(10 * np.log10(np.array(m["photon"]["mse"]) / m["candidate"]["mse"])).mean() for m in tracks])
epe = np.array([m["photon"]["all"]["epe"] - m["candidate"]["all"]["epe"] for m in tracks])
ax.axhline(0, color="#788188", lw=.9)
ax.axhline(.020, color=blue, lw=1.2, ls=":", label="Порог трека +0,020")
ax.scatter(db, epe, s=25, alpha=.78, color=teal)
ax.scatter([db.mean()], [epe.mean()], marker="D", color="#17252d", s=46, label="Среднее по маршрутам")
ax.legend(loc="center left", bbox_to_anchor=(0, .37), fontsize=8.5, frameon=False)
ax.set(xlabel="Прирост полного PSNR к Photon, дБ", ylabel="Снижение ошибки трека, px192")
ax.set_title("Симуляция Go2\nСпециалист и трек за 12 кадров", loc="left", fontsize=12, pad=12)
for ax in axes:
    ax.grid(axis="y", color="#dbe1e4", lw=.7)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(length=3, color=grey)
fig.text(.065, .035, "Каждая точка — отдельная семья, миссия или маршрут. На центральном графике ромб и отрезок — оценка по 14 миссиям и 95% интервал.",
         fontsize=9, color=grey)
fig.savefig(root / "figure-results.png", dpi=160)
fig.savefig(root / "figure-results.pdf")
