"""Produce reviewable, family-balanced geometry and image results from audit files."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE/name).read_text())


def aggregate():
    geom = read("geometry.json")
    ambiguity = read("ambiguity.json")
    prefix = read("prefix.json")
    noise = read("noise.json")
    summary = {}
    for f in (48,49):
        row = {}
        for ms in (2,8,10,20):
            bounds = {}
            for key in ("S","S_plus_issued_12D"):
                bounds[key] = statistics.mean(route["membership"][str(f)][key]["lower_bound_px192"][str(ms)] for route in prefix.values())
            bounds["S_plus_12D_and_completed_camera_motion"] = statistics.mean(next(r for r in family["rows"] if r["frame"]==f and r["ms"]==ms)["observers"]["sensors_and_issued_joints"]["mean_lower_bound_px192"] for family in ambiguity.values())
            row[ms] = bounds
        summary[f] = row
    image = {}
    for ms in ("2","8","20"):
        m = np.array([v[ms]["confusion"] for v in noise.values()])
        image[ms] = dict(correct=int(m.trace(axis1=1,axis2=2).sum()), total=int(m.sum()), accuracy=float(m.trace(axis1=1,axis2=2).sum()/m.sum()),
                         family_accuracy=[v[ms]["accuracy"] for v in noise.values()])
    sensitivity = read("substep.json")
    by_model = {}
    for ms in ("8", "20"):
        by_model[ms] = {}
        for model in ("linear", "hermite", "hold"):
            correct = sum(sum(info[ms][model]["confusion"][i][i] for i in range(3)) for info in sensitivity.values())
            by_model[ms][model] = dict(correct=correct, total=432)
    return dict(substep_classification=by_model, common_landmarks_by_family={k:g["common_points"] for k,g in geom.items()},
        centers_checked=sum(len(route["board_pixel_count"]) for v in geom.values() for route in v["render"].values()),
        max_depth_absolute_error_m=max(route["max_board_depth_error_m"] for v in geom.values() for route in v["render"].values()),
        same_prefix_psf_W2_lower_bound_px192=summary,
        previous_raw_classification_from_known_family_templates=image)


def figure(data):
    fig, axes = plt.subplots(1,2,figsize=(9.5,4),layout="constrained")
    ax, bx = axes
    ms = (2,8,10,20)
    for f, label, color in [(48,"Кадр 48 · центр до действия","#08775f"),(49,"Кадр 49 · центр после действия","#235c96")]:
        ys = [data["same_prefix_psf_W2_lower_bound_px192"][f][m]["S"] for m in ms]
        ax.plot(ms,ys,"o-",lw=2,label=label,color=color)
    ax.set(title="Одинаковая история датчиков",xlabel="Выдержка, мс",ylabel="Нижняя граница ошибки формы смаза, px192",xticks=ms,ylim=(-.01,.32))
    ax.legend(frameon=False,fontsize=9)
    tests = data["previous_raw_classification_from_known_family_templates"]
    for i,(label,color) in enumerate([("Ровный","#235c96"),("Волнистый","#ab6529"),("Неровный","#08775f")]):
        xx=[m+(i-1)*.21 for m in [2,8,20]]
        bx.scatter(xx,[100*tests[str(m)]["family_accuracy"][i] for m in [2,8,20]],s=45,color=color,label=label,alpha=.85)
    bx.axhline(100/3,ls="--",color="#999",lw=1)
    bx.set(title="Манёвр по одному RAW · исходная интерполяция",xlabel="Выдержка, мс",ylabel="Правильное решение со знанием шаблонов, %",xticks=[2,8,20],ylim=(26,104))
    bx.legend(frameon=False,fontsize=9)
    for a in axes:
        a.grid(axis="y",alpha=.16);a.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE/"preview-evidence.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    result=aggregate()
    (HERE/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    figure(result)
