"""A fixed-S-trajectory support bound for the command rule on the measured fast camera."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent/"north-star-acquisition-confirm-v1"
read=lambda p:json.loads(p.read_text())
design=read(ARCHIVE/"design.json")
primary=read(ROOT/"results.json")
out={"groups":{}}
def q95(vals):
    return sorted(vals)[math.ceil(.95*len(vals))-1]
masks=["switched","active","after_delivery"]
labels={"switched":"Только фактическое правило смены выдержки на траектории S","active":"Любой кадр во время уже объявленного поворота","after_delivery":"Любой кадр после доставки пакета до конца маршрута"}
for kind in ("stop","go"):
    sample=[]
    for name,branch in design["assignments"]:
        reports=read(ROOT/"routes"/(name+".json"))
        sensors=reports["Sm6x/"+kind]
        S,P=[ARCHIVE/"cases"/f"{name}-{branch}-{arm}-{kind}" for arm in ("Sm6x","Pm6x")]
        native=read(S/"bus.json")["events"]
        other=read(P/"bus.json")["events"]
        sr,pr=[next(e for e in bus if e["kind"]=="issued") for bus in (native,other)]
        packet=sr["packet"]
        receipt,=[e for e in other if e["kind"]=="observer_received"]
        assert packet==pr["packet"]==receipt["packet"] and abs(sr["sim_s"]-pr["sim_s"])<1e-9
        assert abs(receipt["sim_s"]-sr["sim_s"]-.005)<1e-8
        for folder in (S,P):
            cam=read(folder/"vision/camera.json")
            for i,(row,age) in enumerate(zip(cam["frames"],sensors["common_age_ms"],strict=True)):
                prep=cam["preparations"][str(i)];ev=prep["candidate"]
                delivered=receipt["sim_s"]<=prep["native_lock_s"]+1e-9
                active=bool(delivered and packet["apply_sim_s"]<=row["center_s"]<packet["end_sim_s"] and packet["yaw_rad_s"]!=0)
                if folder==P:
                    assert delivered==ev["receipt_seen"] and active==ev["plan_active"]
                    assert ev["plan_override"]==(active and not ev["sensor_short"])
                    assert row["exposure_ms"]==(2 if ev["sensor_short"] or active else 8)
                else:
                    assert not ev["receipt_seen"] and not ev["plan_override"] and age is not None
                    assert row["exposure_ms"]==(2 if ev["sensor_short"] else 8)
                    sample.append(dict(route=name,f=i,age=age,switched=active and not ev["sensor_short"],active=active,after_delivery=delivered))
    ages=[r["age"] for r in sample]; n=len(ages);rank=math.ceil(.95*n)
    q=q95(ages); threshold=q-5.
    assert n==1224 and q==primary[kind]["arms"]["Sm6x"]["common_p95_ms"]
    above=sum(x>threshold for x in ages)
    needed=rank-(n-above)
    info={"assigned":n,"rank":rank,"sensor_p95":q,"target_ms":threshold,"needed":needed,"scenarios":{}}
    for mask in masks:
        chosen=sum(r[mask] for r in sample)
        crossing=sum(r[mask] and r["age"]>threshold for r in sample)
        best=q95([0. if r[mask] else r["age"] for r in sample])
        assert (q-best>=5)==(crossing>=needed)
        info["scenarios"][mask]=dict(frames=chosen,crossings=crossing,missing=max(needed-crossing,0),best_p95=best,max_gain=q-best)
    out["groups"][kind]=info
(ROOT/"tail.json").write_text(json.dumps(out,indent=2)+"\n")
def fmt(v):
    return f"{v:.3f}".replace(".",",")
x=out["groups"]["stop"]
lines=["# Насколько ранняя команда способна сдвинуть p95 на независимых маршрутах","",
       f"В быстрой сенсорной сборке STOP измерено {fmt(x['sensor_p95'])} мс по p95. Для выигрыша 5 мс нужно довести число кадров, впервые вошедших в бюджет {fmt(x['target_ms'])} мс, до **{x['needed']}** из 1224. Условный тест использует фактическое расписание сенсорной системы на каждом маршруте. Сокращение выдержки вычислено на её собственных измерениях при времени доставки пакета из парной P. Содержимое и время выпуска моторного пакета совпали во всех 24 парах STOP и GO, а в P его копия поступила зрительному модулю через 5 мс.",
       "","| Поток | Какие времена обнулили | Затронуто из 1224 | Может впервые пересечь порог | Сколько пересечений не хватает | Самый малый p95, мс | Верхняя граница выигрыша, мс |",
       "|---|---|---:|---:|---:|---:|---:|"]
for kind,group in out["groups"].items():
    for key,v in group["scenarios"].items():
        lines.append(f"| {kind.upper()} | {labels[key]} | {v['frames']} | {v['crossings']} | {v['missing']} | {fmt(v['best_p95'])} | {fmt(v['max_gain'])} |")
lines.extend(["","Первая строка каждого потока соответствует замороженному правилу выдержки. Вторая допускает свободный выбор любого кадра на протяжении поворота. Третья показывает, какой потенциальный запас появляется при распространении воздействия на последующий поток. Нулевой возраст — заведомо оптимистичная подстановка, включающая невозможную мгновенную доставку. Возраст всех прочих кадров и траектория S фиксированы. Настоящая система с иной оптикой, очередью, моторными действиями или изменившейся траекторией требует собственного исполнения.",
              "",f"В прямом исполнении зарегистрированного плана на собственных физических траекториях наблюдались {fmt(primary['stop']['contrasts']['Sm6x/Pm6x']['point'])} мс выигрыша на STOP и {fmt(primary['go']['contrasts']['Sm6x/Pm6x']['point'])} мс на GO. [Основное исследование](README.md) · [Правило дополнительного анализа](TAIL_PROTOCOL.md) · [Точные числа](tail.json)"])
(ROOT/"TAIL.md").write_text("\n".join(lines)+"\n")
