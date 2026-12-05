"""Draw the fourth STOP using only archived exposure and actuator times."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
records = json.loads((HERE.parents[1] / "north-star-light-switch-live-v1/decision-limit.json").read_text())
rows = {r["arm"]: r for r in records}
assert set(rows) == {"F8", "F20", "L"}
origin = rows["F8"]["signal_s"]


def milliseconds(t):
    return 1000 * (t - origin)


fig, ax = plt.subplots(figsize=(9, 3.6))
colors = {"previous": "#94a3b8", "red": "#de694b", "deadline": "#984500", "act": "#115477"}
for y, arm in enumerate(("F20", "L", "F8")):
    r = rows[arm]
    length = 1000 * (r["first_close_s"] - r["first_open_s"])
    prior_end = milliseconds(r["previous_close_s"])
    ax.barh(y, length, left=prior_end-length, height=.27, color=colors["previous"])
    ax.barh(y, length, left=milliseconds(r["first_open_s"]), height=.27, color=colors["red"])
    ax.scatter(milliseconds(r["ack_s"]), y, marker="D", color=colors["act"], s=30, zorder=4)
    label = ("+" + format(r["close_late_ms"], ".2f")).replace(".", ",")
    ax.annotate(label + " мс", (milliseconds(r["first_close_s"]), y),
                xytext=(4, -1), textcoords="offset points", va="center", fontsize=9, color=colors["deadline"])
last = milliseconds(rows["F8"]["deadline_s"])
for x, name, color in ((0,"Сигнал", "#333333"), (last,"Конец окна",colors["deadline"]),
                        (milliseconds(rows["F8"]["ack_s"]),"Привод",colors["act"])):
    ax.axvline(x, ymax=.87, color=color, ls="--", lw=1)
    ax.text(x, 2.61, name, ha="center", color=color, fontsize=10)
ax.set_yticks([0,1,2], ["20 мс", "Автовыдержка", "8 мс"])
ax.set_xlim(-35,47)
ax.set_ylim(-.49,2.85)
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.set_xlabel("Время относительно появления красного сигнала, мс", labelpad=7)
ax.spines[["left","top","right"]].set_visible(False)
ax.tick_params(axis="y", length=0, pad=8)
fig.subplots_adjust(left=.17, right=.975, top=.76, bottom=.23)
fig.suptitle("Даже короткая экспозиция закончилась после непрерывного безопасного окна",
             x=.03, ha="left", y=.98, fontsize=14)
fig.text(.03,.84,"Go2 в симуляторе · правый поворот 04 · серый — предыдущая экспозиция, красный — первая с сигналом",
         fontsize=9, color="#405061")
fig.savefig(HERE/"decision-clock.png", dpi=155, facecolor="white",
            metadata={"Software": "SharpStep"})
