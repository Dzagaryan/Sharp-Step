import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
NAMES=("on_time","early_raw","B","S","F","true_pose","true_pose_depth")
FIELDS=("epe","retention_pp","full_db","crop_db")


def read(p):
    return json.loads(p.read_text())


def interval(x):
    m=float(np.mean(x));d=float(t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x)))
    return {"n":len(x),"mean":m,"ci95":[m-d,m+d]}


def summarize(folder):
    routes=[read(p) for p in sorted((folder/"scores").glob("*.json"))]
    assert len(routes)==4
    result={}
    for sub in ("all","high"):
        states={}
        for d in routes:
            ws=[w for w in d["windows"] if sub=="all" or w["high"]]
            good=[w for w in ws if w["support"]]
            ids=list(range(150)) if sub=="all" else [i for w in ws for i in range(w["first"],w["first"]+12)]
            if not ids:continue
            methods={}
            for name in NAMES:
                photos=np.asarray(d["photo"][name])[ids]
                methods[name]=dict(epe=float(np.mean([w["scores"][name]["epe_px192"] for w in good])) if good else None,
                                   retention_pp=float(100*np.mean([w["scores"][name]["retention"] for w in good])) if good else None,
                                   full_db=float(photos[:,0].mean()),crop_db=float(photos[:,1].mean()))
            states[d["route"]]={"methods":methods,"windows":len(ws),"supported":len(good),"points":sum(w["support"] for w in good)}
        pairs={}
        for a,b in (("on_time",n) for n in NAMES if n!="on_time"):
            pairs[(a,b)]=None
        for n in ("B","S","F","true_pose","true_pose_depth"):pairs[("early_raw",n)]=None
        pairs["S","F"]=None
        comps={}
        for a,b in pairs:
            metrics={}
            for f in FIELDS:
                sign=-1 if f=="epe" else 1
                vals=[sign*(s["methods"][b][f]-s["methods"][a][f]) for s in states.values() if s["methods"][a][f] is not None]
                metrics[f]=interval(vals)
            comps[f"{a} → {b}"]=metrics
        result[sub]={"states":states,"paired":comps}
    result["pose"]={m:{k:float(np.mean([np.mean(r["pose_error"][m][k]) for r in routes])) for k in ("translation_mm","rotation_deg")} for m in ("B","S","F")}
    result["outside_percent"]={m:100*float(np.mean([np.mean(r["edge_fraction"][m]) for r in routes])) for m in ("B","S","F","true_pose","true_pose_depth")}
    result["warm"]={r["route"]:150-sum(r["history_under_120ms"]) for r in routes}
    return result


def report(result,cost):
    def number(v,prec=5):return f"{v:.{prec}f}".replace(".",",")
    lines=["# Ранняя GS8 и перенос изображения к общему времени трекинга","",
           "На четырёх ранее записанных движениях Go2 заново отрендерены 600 выдержек 8 мс с центром на 10 мс раньше номинального. Наблюдение закрывается за 6 мс до номинального центра. Ориентиры и резкий RGB во всех строках относятся к общему времени. В 21 из 48 назначенных окон есть 223 ближние опоры, включая 100 опор всех семи сильных окон на двух траекториях. Цифровая операция может компенсировать часть проективного смещения деталей, попавших в раннюю экспозицию. Возраст их фактического наблюдения сохраняется.","",
           "Положительный знак означает снижение EPE, лучшее удержание или более высокий PSNR у второго метода. Доверительные интервалы парные по поддержанным маршрутам. «Истинная поза + Z» использует геометрию общего центра для диагностики. Остальные карты рассчитаны на глубине 0,75 м. У каждой применимой модели доступны только пакеты, доставленные к закрытию раннего затвора.","",
           "| Первый → второй | Все окна, ΔEPE [95%], px192 | Δ удержания, п.п. | Δ полного / crop8 PSNR, дБ | Сильный смаз, ΔEPE |",
           "|---|---:|---:|---:|---:|"]
    for pair,x in result["all"]["paired"].items():
        ep=x["epe"];lo,hi=ep["ci95"]
        lines.append(f"| {pair} | {number(ep['mean'])} [{number(lo)}; {number(hi)}] | {number(x['retention_pp']['mean'],2)} | {number(x['full_db']['mean'],3)} / {number(x['crop_db']['mean'],3)} | {number(result['high']['paired'][pair]['epe']['mean'])} |")
    lines+=["","На 40 исходных TRAIN использованы 6000 меток движения с раннего центра к общему. Для всех 600 оценочных кадров воспроизведены признаки пяти источников по индивидуально обрезанному префиксу (3000 проверок). В среднем ошибки прогнозов за 10 мс составили:","",
            "| Источник | Ошибка переноса, мм | Ошибка вращения, ° | Карта и билинейное чтение, p95 мс |","|---|---:|---:|---:|"]
    for m in ("B","S","F"):
        lines.append(f"| {m} | {number(result['pose'][m]['translation_mm'],3)} | {number(result['pose'][m]['rotation_deg'],3)} | {number(cost[m],3)} |")
    metrics=result["all"]["paired"]
    gate=all(metrics[p]["epe"]["mean"]>=.020 and metrics[p]["retention_pp"]["mean"]>=-3 and min(metrics[p]["full_db"]["mean"],metrics[p]["crop_db"]["mean"])>=-.10 for p in ("S → F","on_time → F"))
    lines+=["",f"Зарегистрированный допуск для моторной серии: {'пройден' if gate else 'не пройден'}. Измерена работа построения карты и чтения RGB на одном CPU, включая внутренний контроль диапазона проекции. Собственный моторный возраст такого кадра не измерялся. Оценка EPE условна на наблюдаемых ориентирах, сцена статична. [Регистрация](REGISTRATION.md) · [Все маршруты и интервалы](results.json) · [Воспроизведение](reproduce.sh) · [Проверка численного типа](WITNESS.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE);x=p.parse_args().out
    result=summarize(x);(x/"results.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")
    arrays=[read(s) for s in sorted((HERE/"timing").glob("*.json"))]
    assert len(arrays)==4
    cost={m:float(np.quantile([d for route in arrays for d in route[m]],.95)) for m in arrays[0]}
    (x/"README.md").write_text(report(result,cost))
