"""Order-statistic ceiling for effects restricted to actual shutter changes."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measure(rows, clock):
    n = len(rows)
    rank = math.ceil(.95*n)
    if clock == "host":
        ages = [float(r["s_host_ms"]) for r in rows]
    else:
        ages = [round(1000*(int(r["s_tick"])/50-float(r["center"])), 7) for r in rows]
    assert all(math.isfinite(x) and x>0 for x in ages)
    baseline = sorted(ages)[rank-1]
    target = baseline - 5.
    late = {i for i,a in enumerate(ages) if a > target+1e-8}
    required = max(0, len(late) - (n-rank))
    selected = {i for i,r in enumerate(rows) if int(r["s_ms"])!=int(r["p_ms"])}
    assert all(rows[i]["override"]=="True" and (int(rows[i]["s_ms"]),int(rows[i]["p_ms"]))==(8,2) for i in selected)
    earlier = {i for i in selected if int(rows[i]["ideal_gain"])>0}
    answer = dict(n=n,rank=rank,baseline_ms=baseline,target_ms=target,currently_late=len(late),moves_needed=required)
    for name, can in (("choices",selected),("first_possible_slot",earlier)):
        best = sorted(0. if i in can else a for i,a in enumerate(ages))[rank-1]
        linked = len(can & late)
        deficit = max(0,required-linked)
        assert (best <= target+1e-8) == (deficit==0)
        answer[name]=dict(eligible=len(can),eligible_late=linked,other_moves_needed=deficit,
                          optimistic_p95_ms=best,upper_gain_ms=baseline-best)
    return answer


def main():
    with (ROOT.parent/"north-star-preview-slot-audit-v1/frame-pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==918 and len({(r["route"],r["direction"],r["frame"]) for r in rows})==918
    groups = {"full":rows,"f36–47":[r for r in rows if 36<=int(r["frame"])<=47]}
    groups.update({tag:[r for r in rows if r["route"]==tag] for tag in sorted({r["route"] for r in rows})})
    out = {name:{clock:measure(rr,clock) for clock in ("host","native")} for name,rr in groups.items()}
    (ROOT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    v=out["full"]["host"]
    num=lambda x:f"{x:.3f}".replace(".",",")
    lines=["# Какой выигрыш по всему потоку вообще позволяет смена выдержки", "",
           f"Для снижения p95 исходной сенсорной сборки с {num(v['baseline_ms'])} до {num(v['target_ms'])} мс на наблюдавшихся "
           f"настольных часах нужно ускорить как минимум **{v['moves_needed']} из 918 кадров** до этого порога. "
           f"Из 48 кадров, действительно переключённых планом, за порогом находятся {v['choices']['eligible_late']}. "
           f"Даже при мгновенной доставке всех 48 и сохранении остальных времён верхняя граница выигрыша — **{num(v['choices']['upper_gain_ms'])} мс**. "
           f"Ещё {v['choices']['other_moves_needed']} кадров пришлось бы ускорить иным путём. Эта граница относится к изменению выбора выдержки "
           "на реально наблюдавшемся профиле команд и фиксирует остальные задержки.", "",
           "| Срез | Часы | Кадры | S, p95 мс | Порог −5 мс | Надо ускорить | Смена выдержки среди кадров за порогом | Из них открыт более ранний такт | Предельный выигрыш на изменённых выдержках, мс |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group,val in out.items():
        for clock,r in val.items():
            name="весь поток" if group=="full" else group
            lines.append(f"| {name} | {'компьютер' if clock=='host' else 'физика'} | {r['n']} | {num(r['baseline_ms'])} | "
                         f"{num(r['target_ms'])} | {r['moves_needed']} | {r['choices']['eligible_late']} | "
                         f"{r['first_possible_slot']['eligible_late']} | {num(r['choices']['upper_gain_ms'])} |")
    lines += ["","Наиболее оптимистический вариант заменяет время каждого изменённого кадра на ноль. Для срезов "
              "использован собственный исходный p95. Зарегистрированные физические и оптические измерения, доверительные выводы "
              "и общая задача всего потока сохраняют исходное определение. Изменение очередей или общей реализации может повлиять на другие кадры; "
              "его следует предоставлять обоим соперникам и измерять отдельным сравнением.",
              "", "[Протокол](PROTOCOL.md) · [Все границы в двух системах часов](results.json) · [Фактические такты и выдержки](../north-star-preview-slot-audit-v1/README.md)"]
    (ROOT/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
