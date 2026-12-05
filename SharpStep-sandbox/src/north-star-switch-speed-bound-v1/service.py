import argparse
from bisect import bisect_left,bisect_right
import csv
import math
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LIVE=ROOT.parent/"north-star-light-switch-live-v1"


def read(p):
    return json.loads(p.read_text())


def p95(x):
    return sorted(x)[math.ceil(.95 * len(x))-1]


def analyze(out):
    d=read(LIVE/"design.json")
    lbase=read(ROOT/"switch.json")
    results={}
    grid=[]
    for kind in ("stop","go"):
        wanted=lbase["L/"+kind]["all"]["p95_actual_ms"]-5.
        ages=[];slacks={k:[] for k in ("enter","exit")};grace_slacks=[];entries=[]
        for name,turn,arm,signal in d["order"]:
            if arm!="F8" or signal!=kind:continue
            p=LIVE/"cases"/f"{name}-{turn}-{arm}-{signal}"
            frames=read(p/"vision/camera.json")["frames"]
            ticks=read(p/"vision/poll-events.json")["ticks"]
            epoch=read(p/"wall-clock.json")["epoch_monotonic_s"]
            with np.load(p/"actual-actions.npz") as a:
                motor=a["applied_host_monotonic_s"];ns=a["applied_s"]
            ticks=ticks[:len(ns)]
            assert np.all(np.diff(motor)>0)
            np.testing.assert_allclose(ns,[q["native_s"] for q in ticks],atol=1e-8,rtol=0)
            times={n:[q[n+"_wall_s"] for q in ticks] for n in slacks}
            for i,r in enumerate(frames):
                assert r['frame_id']==i and r["ack_wall_s"] is not None
                pos=bisect_left(ns,r["ack_native_s"]-1e-9)
                assert abs(motor[pos]-r["ack_wall_s"])<1e-7
                base=epoch+(i+.5)/30
                age=1000*(motor[pos]-base);ages.append(age)
                last=bisect_right(motor,base+wanted/1000)-1
                pub=r["publish_after_wall_s"]
                for k,poll in times.items():
                    slack=-math.inf if last<pos else 1000*(poll[last]-pub)
                    # Delta=0 is by construction the observed case, including mid-poll publication.
                    if last>=pos:slack=max(0.,slack)
                    slacks[k].append(slack)
                # The real controller may wait up to 3 ms for a pending image. Allow that wait to grow,
                # holding the remaining service and later host poll entries fixed.
                if last>=pos:
                    end_limited_by_deadline=base+wanted/1000-(motor[last]-times["exit"][last])
                    end_with_grace=max(times["exit"][last],times["enter"][last]+d["grace_ms"]/1000)
                    grace_slacks.append(max(0.,1000*(min(end_limited_by_deadline,end_with_grace)-pub)))
                else:
                    grace_slacks.append(-math.inf)
                entries.append((base,pos,pub,motor,times))
        assert len(ages)==408
        gates={k:sorted(v,reverse=True)[math.ceil(.95*len(v))-1] for k,v in slacks.items()}
        results[kind]={"F8_measured_p95":p95(ages),"L_p95":wanted+5,"F8_target_p95":wanted,"count":len(ages),"grace_policy_ms":d["grace_ms"],
                       "holding_next_polls_fixed_flexible_grace_ms":sorted(grace_slacks,reverse=True)[math.ceil(.95*len(ages))-1],
                       "max_extra_ms":{k:v if math.isfinite(v) else None for k,v in gates.items()}}
        for delta in np.arange(0,10.001,.25):
            values={k:[] for k in slacks}
            for base,pos,pub,motor,times in entries:
                for hint,poll in times.items():
                    j=pos if delta==0 else max(pos,bisect_left(poll,pub+delta/1000))
                    values[hint].append(1000*(motor[j]-base) if j<len(motor) else math.inf)
            for hint,v in values.items():
                q=p95(v)
                if delta==0:assert q==p95(ages)
                assert (q<=wanted)==(delta<=gates[hint])
                grid.append({"signal":kind,"poll":hint,"extra_service_ms":float(delta),
                             "conditional_p95_ms":q,"within_target":sum(vv<=wanted for vv in v)})
    out.mkdir(exist_ok=True,parents=True)
    (out/"service.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    with (out/"service.csv").open("w") as f:
        w=csv.DictWriter(f, list(grid[0]));w.writeheader();w.writerows(grid)
    lines=["# Добавочная обработка после появления GS8","",
           "На каждом из восьми ранее запечатанных потоков фиксированной GS8 уже известны публикация RGB и фактический такт привода. Сохраняя эту траекторию, добавляем ко времени публикации одинаковую задержку и определяем ближайший допустимый зарегистрированный моторный такт. Все 816 исходных квитанций включены, нулевая добавка точно воспроизводит исходный p95.","",
           "| Сигнал | p95 L, мс | p95 F8, мс | Предельный p95 для −5 мс | Макс. добавка до входа / выхода опроса, мс |","|---|---:|---:|---:|---:|"]
    for k,v in results.items():
        g=v["max_extra_ms"]
        nums=[v["L_p95"],v["F8_measured_p95"],v["F8_target_p95"],g["enter"],g["exit"]]
        a,b,c,e,f=[f"{x:.3f}".replace(".",",") if x is not None else "—" for x in nums]
        lines.append(f"| {k.upper()} | {a} | {b} | {c} | {e} / {f} |")
    lines+=["","В действительном контроллере опрос может ждать уже поставленный в обработку кадр до 3 мс. При дополнительном допущении, что ожидание возрастает, опросы последующих тактов сохраняют прежний момент входа и время от конца опроса до 12D не меняется, допустимая надбавка составляет %.3f мс на STOP и %.3f мс на GO. Эта модель тоже описывает равномерную надбавку. Для метода с переменной стоимостью нужны покадровые вычислительные времена и собственный нативный прогон. Сумма раздельных p95 не даёт p95 тракта. Открыта также проверка качества у прошедшего по времени метода. [Условия](SERVICE_PROTOCOL.md) · [Дельты по сетке](service.csv) · [Результат](service.json)" % (results["stop"]["holding_next_polls_fixed_flexible_grace_ms"],results["go"]["holding_next_polls_fixed_flexible_grace_ms"])]
    (out/"SERVICE.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,default=ROOT);analyze(a.parse_args().out)
