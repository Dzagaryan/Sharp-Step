"""Earliest possible use under the recorded fast controller clock and immediate full images."""
from bisect import bisect_left,bisect_right
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/"north-star-acquisition-confirm-v1"
read=lambda p:json.loads(p.read_text())
design=read(SRC/"design.json");score=read(ROOT/"results.json")
out={}
for kind in ("stop","go"):
    sensor=score[kind]["arms"]["Sm6x"]["common_p95_ms"]
    target=sensor-5.
    results={k:[] for k in ("actual_pose","short_pose","short_continuous")}
    for name,branch in design["assignments"]:
        p=SRC/"cases"/f"{name}-{branch}-Sm6x-{kind}"
        cam=read(p/"vision/camera.json")
        polls=read(p/"vision/poll-events.json")["ticks"]
        epoch=read(p/"wall-clock.json")["epoch_monotonic_s"]
        with np.load(p/"actual-actions.npz") as a,np.load(p/"wall-clock.npz") as w:
            actor=a["applied_host_monotonic_s"]; actor_nat=a["applied_s"]
            sim=w["native_time_s"]; host=w["observed_host_monotonic_s"]
        polls=polls[:len(actor)]
        native=np.array([v["native_s"] for v in polls]);ends=np.array([v["exit_wall_s"] for v in polls])
        np.testing.assert_allclose(native,actor_nat,atol=1e-9,rtol=0)
        assert np.all(np.diff(ends)>0) and np.all(ends<=actor)
        for i,r in enumerate(cam["frames"]):
            center=(i+.5)/30
            phys_c=r["center_s"]
            for key in results:
                # The native renderer releases the result on the first physics sample at/after closure.
                close=r["close_s"] if key=="actual_pose" else phys_c+.001
                j=bisect_left(sim,close-1e-9)
                if key=="actual_pose":
                    assert abs(r["complete_native_s"]-sim[j])<1e-8
                discrete=key!="short_continuous"
                first_nat=sim[j] if discrete else close
                first_host=host[j] if discrete else float(np.interp(close,sim,host))
                k=max(bisect_left(native,first_nat-1e-9),bisect_left(ends,first_host))
                age=float((actor[k]-epoch-center)*1000)
                assert age<=1000*(r["ack_wall_s"]-epoch-center)+1e-6
                deadline=epoch+center+target/1000
                latest=bisect_right(actor,deadline)-1
                slack=float((ends[latest]-first_host)*1000) if latest>=0 and native[latest]>=first_nat-1e-9 else None
                results[key].append((age,slack))
    out[kind]={}
    for key,values in results.items():
        rank=math.ceil(len(values)*.95)
        best=sorted(v[0] for v in values)[rank-1]
        slacks=sorted([-math.inf if s is None else s for _,s in values],reverse=True)
        budget=slacks[rank-1]
        at_zero=sum(s>=0 for s in slacks)
        assert (best<=target)==(at_zero>=rank)
        out[kind][key]=dict(assigned=len(values),target=target,p95_lower_ms=best,maximum_gain_ms=sensor-best,
                             within_goal_at_zero=at_zero,required=rank,
                             max_constant_budget_for_goal_ms=budget if budget>=0 else None)
(ROOT/"clock-floor.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
labels={"actual_pose":"Наблюдавшаяся выдержка, дискретные позы","short_pose":"GS2 у всех, дискретные позы","short_continuous":"GS2 у всех, мгновенный RGB при закрытии"}
def fmt(x):return "—" if x is None else f"{x:.3f}".replace(".",",")
lines=["# Что допускают часы камеры и привода при нулевом времени обработки","",
       "На двенадцати новых сенсорных траекториях реальной быстрой сборки заменили время построения и передачи полной картинки на ноль. Каждый кадр оказывается доступен в первом допустимом опросе привода. Часы опроса и моменты записи акторов сохранены. Таблица показывает расчётный предел при таких условиях.",
       "","| Поток | Изображение доступно | Минимальный p95, мс | Максимальный выигрыш, мс | Успевают к требуемому порогу при нулевой задержке | Наибольший постоянный бюджет от получения последней позы/закрытия до конца опроса, мс |",
       "|---|---|---:|---:|---:|---:|"]
for kind,group in out.items():
    for key,v in group.items():
        lines.append(f"| {kind.upper()} | {labels[key]} | {fmt(v['p95_lower_ms'])} | {fmt(v['maximum_gain_ms'])} | {v['within_goal_at_zero']}/{v['assigned']}, нужно {v['required']} | {fmt(v['max_constant_budget_for_goal_ms'])} |")
lines.extend(["","Порог для выигрыша 5 мс на STOP равен "+fmt(out["stop"]["actual_pose"]["target"])+" мс. Первые две строки каждого потока требуют получения последней опорной позы 200 Гц, на которой реально заканчивает экспозицию рендер. Третья допускает чтение кадра в момент интерполированного закрытия, ещё до поступления следующей позы. Числовой бюджет ограничивает конвейер только при одном постоянном времени обработки у всех кадров и сохранении наблюдавшегося расписания. Камера и сеть могут иметь разное время вычисления на разных кадрах. Прочерк означает, что даже при нулевом времени бюджет цели недостижим. Это условная граница для данных часов. Улучшение камеры может также сдвинуть сами моменты опросов и записи привода.",
              "","[Регистрация расчёта](CLOCK_PROTOCOL.md) · [Полные числа](clock-floor.json) · [Охват командного правила](TAIL.md) · [Действительные измерения](README.md)"])
(ROOT/"CLOCK_FLOOR.md").write_text("\n".join(lines)+"\n")
