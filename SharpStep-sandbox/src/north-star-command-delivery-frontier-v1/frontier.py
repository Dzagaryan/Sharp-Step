"""Resolve all common-readout budget strata exactly on the deployed camera/physics/motor lattice."""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DENSE = ROOT.parent/"north-star-dense-commands-dev-v1"
BUDGET = (0,2.5,5,6,7.5,10,12.5,14,15,17.5,20)


def signals():
    old = ROOT.parent/"north-star-preview-slot-audit-v1/frame-pairs.csv"
    with old.open() as f:
        historical = [(r["route"],r["direction"],int(r["frame"]),int(r["s_ms"]),int(r["p_ms"])) for r in csv.DictReader(f)]
    assert len(historical)==918
    dense=[]
    for case in sorted((DENSE/"cases").iterdir()):
        x=json.loads((case/"choices.json").read_text())
        assert x["route"]+"-"+x["branch"]==case.name
        assert [r["frame_id"] for r in x["frames"]]==list(range(144))
        for r in x["frames"]:
            i=r["frame_id"]
            assert abs(r["center_s"]-(i+.5)/30)<1e-10
            dense.append((x["route"],x["branch"],i,r["ms_S"],r["ms_P"]))
    assert len(dense)==1296 and len({(s,b,f) for s,b,f,_,_ in dense})==1296
    return {"single":historical,"dense":dense,"dense_turns":[r for r in dense if r[1] in ("A","B")],
            "dense_zero":[r for r in dense if r[1]=="Z"],
            "single_turns":[r for r in historical if r[1]!="straight"],
            "single_zero":[r for r in historical if r[1]=="straight"]}


def arrive(center, exposure, budget, strict):
    # Units of 1/6 ms include the 1/3-ms camera grid and half-millisecond probes.
    close=center + 3*exposure
    last_state=((close+29)//30)*30
    available=last_state + int(round(budget*6))
    tick=((available+119+int(strict))//120)*120
    grid=np.arange(0,int(np.max(available))+241,120)
    np.testing.assert_array_equal(tick,grid[np.searchsorted(grid,available,side="right" if strict else "left")])
    return tick-center


def calculation(rows,budget,strict):
    i=np.asarray([r[2] for r in rows])
    c=(2*i+1)*100
    shutters={"S":np.asarray([r[3] for r in rows]),"P":np.asarray([r[4] for r in rows]),
              "F2":np.full(len(i),2),"F8":np.full(len(i),8)}
    assert np.all(shutters["P"]<=shutters["S"])
    ages={a:arrive(c,ms,budget,strict) for a,ms in shutters.items()}
    rank=math.ceil(.95*len(rows))
    v={k:int(np.partition(a,rank-1)[rank-1]) for k,a in ages.items()}
    required=v["S"]-30
    need=max(0,rank-int(np.count_nonzero(ages["S"]<=required)))
    crossings=int(np.count_nonzero((ages["S"]>required)&(ages["P"]<=required)))
    assert (v["S"]-v["P"]>=30)==(crossings>=need)
    return dict(n=len(i), p95_ms={k:y/6 for k,y in v.items()}, gain_ms=(v["S"]-v["P"])/6,
                earlier=int(np.sum(ages["P"]<ages["S"])), required_for_5ms=need,crossing=crossings,
                exposures_changed=int(np.sum(shutters["S"]!=shutters["P"])))


def main():
    rows=signals()
    results={}
    for name,r in rows.items():
        series = {"at_or_after":{str(b):calculation(r,b,False) for b in BUDGET}}
        series["strictly_after_boundary"]={str(b):calculation(r,b,True) for b in BUDGET if b%5==0}
        results[name]=series
    for name,series in results.items():
        # Nothing changes between adjacent breakpoints of a 5-ms lattice.
        k=series["at_or_after"]
        assert k["6"]==k["7.5"] and k["14"]==k["12.5"]
        for b in (0,5,10,15):
            assert series["strictly_after_boundary"][str(b)]==k[str(b+2.5)]
    path=ROOT/"results.json"
    path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    lines = [
       "# Когда общий бюджет выдачи может менять выигрыш команды по p95",
       "",
       "В прежних девяти движениях поворот был объявлен один раз. Для сравнения в девяти новых нативных движениях "
       "контроллер получил 12 последовательных объявлений. Два из трёх вариантов каждого состояния содержали повороты, "
       "третий сохранял прямой ход. В расчёте взяты решения об экспозиции до съёмки на всей реальной механической траектории. "
       "Сетка 30/200/50 Гц, нулевая фаза и один и тот же фиксированный бюджет B от доступности последней позы до полного "
       "решения — явные допущения. Таблица описывает условно достижимые такты; фактическим датчиком и моторным показателем "
       "остаётся стендовый журнал.",
       "",
       "| Корпус | Бюджет выдачи B, мс | p95 S / P / фикс. 2 / фикс. 8, мс | У P раньше моторный такт | Для выигрыша 5 мс нужно переходов / получилось | Выигрыш p95 P, мс |",
       "|---|---|---:|---:|---:|---:|"]
    def f(v):return f"{v:.2f}".replace(".",",")
    for name, title in (("single","Один поворот"),("dense","Частые команды, все"),("dense_turns","Только два расписания с поворотами"),("dense_zero","Контрольные прямые")):
        for b,label in ((0,"0"),(2.5,"(0, 5]"),(7.5,"(5, 10]"),(12.5,"(10, 15]"),(17.5,"(15, 20]")):
            entry=results[name]["at_or_after"][str(b)]
            # At B=5, admission at equality still uses the same tick as any B in (0,5].
            assert entry==results[name]["at_or_after"][str(0 if b==0 else int(5*math.ceil(b/5)))]
            p95=" / ".join(f(entry["p95_ms"][k]) for k in ("S","P","F2","F8"))
            lines.append(f"| {title} | {label} | {p95} | {entry['earlier']}/{entry['n']} | "
                         f"{entry['required_for_5ms']} / {entry['crossing']} | {f(entry['gain_ms'])} |")
    old=results["single"]["at_or_after"]
    new=results["dense"]["at_or_after"]
    lines.extend(["",f"В исходном корпусе план меняет выдержку у {old['6']['exposures_changed']}/918 кадров, "
                  f"в плотном у {new['6']['exposures_changed']}/1296. При общем B=6 мс получено соответственно "
                  f"{old['6']['earlier']} и {new['6']['earlier']} переносов на более ранний такт. "
                  f"На плотном корпусе максимальный выигрыш p95 по всем проверенным постоянным бюджетам составляет "
                  f"{f(max(v['gain_ms'] for v in new.values()))} мс. Устойчивая доля более ранних кадров и смещение "
                  "95-го перцентиля — самостоятельные результаты.",
                  "","При трактовке строгого «после готовности» строка в точке 5, 10 или 15 мс переходит в следующий интервал. "
                  "Строки обеих конвенций опубликованы в JSON. Нулевая цена очереди и постоянное B одинаковы для методов; "
                  "в действующей виртуальной камере стоимость может зависеть от выдержки. Фото и механическое последствие "
                  "нового расписания оцениваются отдельно.",
                  "","[Регистрация](REGISTRATION.md) · [Границы и контроль прямого хода](results.json) · "
                  "[Новые нативные команды](../north-star-dense-commands-dev-v1/REGISTRATION.md) · [Перенос в изображения](../north-star-dense-commands-optics-v1/REGISTRATION.md)"])
    (ROOT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
