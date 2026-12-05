"""Exact hindsight window selection within registered exposure and POST families."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from summary import route_ci

ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def num(x,k=5):return f"{x:.{k}f}".replace(".",",")
def interval(x):return "["+"; ".join(num(a) for a in x)+"]"
POST=("raw","wiener","sensor_post")
MEASURES=("epe","retention","full_db","crop_db")


def performance(rows,field):
    out={}
    states=sorted({r["state"] for r in rows})
    for s in states:
        per_branch=[]
        for branch in ("A","B","Z"):
            a=[r[field] for r in rows if r["state"]==s and r["branch"]==branch and r[field] is not None]
            if a:per_branch.append(np.mean(a))
        out[s]=float(np.mean(per_branch)) if per_branch else None
    return out


def record(z,window,method,tag):
    state,branch=z["case"].rsplit("-",1)
    return dict(state=state,branch=branch,first=window["first"],eligible=window["eligible"],
                chooser=tag,method=method,**{m:window["methods"][method][m] for m in MEASURES})


def contrast(rows,ref):
    effect={}
    for m in MEASURES:
        a=performance(rows,m);b=performance(ref,m);sign=-1 if m=="epe" else 1
        effect[m]=route_ci([sign*(a[k]-b[k]) for k in a if a[k] is not None and b[k] is not None])
    return effect


def choose(cases,base,members,guard,name):
    selected=[];default=[]
    for z in cases:
        for w in z["windows"]:
            methods=w["methods"]
            first=methods[base]
            if not w["eligible"]:
                pick=base
            else:
                allowed=members
                if guard:
                    allowed=[m for m in members if methods[m]["full_db"]>=first["full_db"]-.1-1e-12
                             and methods[m]["crop_db"]>=first["crop_db"]-.1-1e-12
                             and methods[m]["retention"]>=first["retention"]-.03-1e-12]
                assert base in allowed
                pick=min(allowed,key=lambda m:methods[m]["epe"])
            selected.append(record(z,w,pick,name))
            default.append(record(z,w,base,"static"))
    return selected,default


def main():
    initial=read(ROOT/"results.json");scores=ROOT/"scores"
    cases=[read(f) for f in sorted(scores.glob("dense-*.json"))]
    strong=initial["best_by_epe"]
    s3=[a+"/sensor_post" for a in ("S","F2","F8")]
    p3=s3+["P/sensor_post"]
    all_s=[a+"/"+p for a in ("S","F2","F8") for p in POST]
    all_p=all_s+["P/"+p for p in POST]
    static=min(s3,key=lambda m:initial["pooled"][m]["epe"]["mean"])
    families={"S-P":("S/sensor_post",["S/sensor_post","P/sensor_post"]),
              "S-F":(static,s3),"S-F-P":(static,p3),
              "9-sensor":(strong,all_s),"12-with-command":(strong,all_p)}
    combinations={};table={}
    rows_flat=[]
    strong_rows=[record(z,w,strong,"strong-static") for z in cases for w in z["windows"]]
    for guard in (False,True):
        select="guard" if guard else "unrestricted"
        for name,(ref,members) in families.items():
            tag=name+":"+select
            selected,default=choose(cases,ref,members,guard,tag)
            rows_flat+=selected
            combinations[tag]=selected
            entry=dict(base=ref,window_picks=dict(Counter(r["method"] for r in selected if r["eligible"])),
                empty_fallback=ref,absolute={m:route_ci(list(performance(selected,m).values())) for m in MEASURES},
                gain_to_base=contrast(selected,default),gain_to_best_static=contrast(selected,strong_rows))
            if name in ("S-F-P","12-with-command"):
                smaller=("S-F" if name=="S-F-P" else "9-sensor")+":"+select
                entry["gain_from_adding_P"]=contrast(selected,combinations[smaller])
            table[tag]=entry
    with (ROOT/"oracle-windows.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows_flat[0]));wr.writeheader();wr.writerows(rows_flat)
    (ROOT/"oracle.json").write_text(json.dumps(table,indent=1,allow_nan=False)+"\n")
    def gain(family,guard,ref="gain_to_base"):
        return table[family+":"+guard][ref]["epe"]["mean"]
    n=initial["pooled"][strong]["epe"]["mean"]
    lines=["# Идеальный выбор расписания на уже снятых окнах","",
           f"При неизменной обработке sensor_post статически лучший сенсорный соперник — {static}. "
           f"Даже при доступе к истинной будущей ошибке выбор среди его расписания и остальных S/F2/F8/P уменьшает "
           f"поддержанную EPE максимум на **{num(gain('S-F-P','unrestricted'))} px192** относительно {static}. "
           f"Вклад разрешения P в сравнении с таким же идеальным выбором только из S/F2/F8 — "
           f"**{num(gain('S-F-P','unrestricted','gain_from_adding_P'))} px192**. "
           f"При фиксированном POST и разрешении выбирать только между S и P выигрыш относительно S мог бы достичь {num(gain('S-P','unrestricted'))} px192.",
           "",f"В полном семействе четырёх расписаний и трёх POST нижняя достижимая ошибка равна "
           f"{num(table['12-with-command:unrestricted']['absolute']['epe']['mean'])} px192, "
           f"исходная EPE лучшего статического сенсорного соперника {strong} — {num(n)}. "
           f"Из общего предельного улучшения {num(gain('12-with-command','unrestricted'))} px192 "
           f"добавление трёх вариантов командного расписания к девяти сенсорным даёт {num(gain('12-with-command','unrestricted','gain_from_adding_P'))} px192.",
           "","| Доступные варианты | Выбор с защитой | Выигрыш EPE к статическому методу семьи | К лучшему статическому из девяти | Из него от добавления P | Полный / crop8 PSNR выбранных, дБ | Удержание, % |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for tag,entry in table.items():
        name,guard=tag.split(":");a=entry["absolute"]
        incremental=entry.get("gain_from_adding_P")
        lines.append(f"| {name} | {'да' if guard=='guard' else 'нет'} | {num(entry['gain_to_base']['epe']['mean'])} | "
                     f"{num(entry['gain_to_best_static']['epe']['mean'])} | "
                     f"{num(incremental['epe']['mean']) if incremental else '—'} | "
                     f"{num(a['full_db']['mean'],3)} / {num(a['crop_db']['mean'],3)} | {num(a['retention']['mean']*100,2)} |")
    lines+=["", "S-P — выбор расписания S или P при общем sensor_post и статической базе S. "
            "S-F — только сенсорное и две фиксированные выдержки, S-F-P также включает P; их статическая база — сильнейшая по EPE при том же sensor_post. "
            "9-sensor допускает также выбор обработки, 12-with-command добавляет командное расписание с каждым из трёх способов обработки. "
            "Для строк с защитой полный и crop8 PSNR на каждом непустом окне не ниже своей статической базы более чем на 0,10 дБ, "
            "удержание сохраняется в пределах 3 п.п.",
            "", "Пределы точны для измеренных поддержанных окон и данного конечного списка вариантов. Оптимизатор использует истинную будущую EPE для выбора каждого окна. "
            "Окна без совместно отслеживаемых ближних опор остаются пустыми. Для публикации фотометрии на них сохраняется статическая базовая обработка. "
            "Постоянный фиксированный метод и окно выбираются на тех же разработочных данных. Для нового пространственного метода, произвольной покадровой "
            "последовательности затвора и новой замкнутой траектории эти пределы не установлены.",
            "", "[Протокол дополнительного расчёта](ORACLE_PROTOCOL.md) · [Выбор на каждом назначенном окне](oracle-windows.csv) · "
            "[Разности для трёх начальных состояний](oracle.json) · [Фактически исполнимые правила](README.md)"]
    (ROOT/"ORACLE.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":main()
