"""Mechanical repair of a shadowed local name in the sealed summary; uses the registered parity gate."""
import runpy
import numpy as np
from score_transfer import ROOT, D, SPEC, read, core, base, exact_rate, paired, opt_pair, physics_prefix, terminal


def summary():
    assert terminal()
    samples=[read(ROOT/"scores-live"/("-".join(row)+".json")) for row in D["order"]]
    clocks={tuple(r):read(ROOT/"scores-clock"/("-".join(map(str,r))+".json")) for r in D["calibration"]}
    assert len(clocks)==144
    for q in samples:q["budget"]=base.paired_budget(q,clocks)
    by={(r["route"],r["arm"],r["kind"]):r for r in samples}
    rates={};arms={};routes={};gain=[];loss=[];invalid=[];opt=[]
    for a in D["arms"]:
        aset=[s for s in samples if s["arm"]==a]
        arms[a]=base.aggregate_arm(aset)
        rates[a]={k:exact_rate(count,12) for k,count in dict(
            timely=arms[a]["stop"]["timely"],recognized=arms[a]["stop"]["first_stops"],
            false_go=arms[a]["go"]["false_cases"],premature_stop=arms[a]["stop"]["false_cases"]).items()}
    for route,branch in D["assignments"]:
        cases={}
        for arm in D["arms"]:
            cells={}
            for kind in ("stop","go"):
                rec=by[(route,arm,kind)]
                if not rec["budget"]["exact_twin"] or not rec["budget"]["positive_control"]:invalid.append([route,arm,kind])
                cells[kind]=dict(brake=rec["brake"],budget=rec["budget"],false_ids=rec["false_ids"],first_mixture=rec["dual"]["first_mixture"],
                     first_edge=rec["dual"]["first_edge"],overrides=rec["dual"]["overrides"],quality=rec["quality"],
                     ages95={k:core.p95(v) for k,v in rec["measurements"].items()},acks=rec["acks"])
            cases[arm]=cells
        s,e=by[(route,"S0","stop")],by[(route,"E6","stop")]
        if e["budget"]["calibrated_timely"] and not s["budget"]["calibrated_timely"]:gain.append(route)
        if s["budget"]["calibrated_timely"] and not e["budget"]["calibrated_timely"]:loss.append(route)
        quality=opt_pair(s,e)
        opt.append(quality)
        twins={kind:physics_prefix(by[(route,"S0",kind)],by[(route,"E6",kind)]) for kind in ("go","stop")}
        common_green={}
        for arm in D["arms"]:
            go=by[(route,arm,"go")];red=by[(route,arm,"stop")]
            green_pairs=list(zip(go["pre_event_rgb"],red["pre_event_rgb"],strict=True))
            unequal=[u[0] for u,v in green_pairs if u!=v]
            same_exposure_changed=[u[0] for u,v in green_pairs if u[:2]==v[:2] and u!=v]
            # An early false stop can physically change the subsequent green-camera trajectory.
            if not (go["false_ids"] or red["false_ids"]):assert not same_exposure_changed
            common_green[arm]=dict(frames=len(green_pairs),unequal=unequal)
        routes[route]=dict(branch=branch,seed=SPEC[route]["seed"],speed=SPEC[route]["speed"],event_s=SPEC[route]["signal_s"],
            cases=cases,matched_physical_prefix=twins,common_green_before_event=common_green,paired_quality=quality)
    outcome=paired(len(gain),len(loss),12)
    nogo=rates["E6"]["false_go"]["yes"]==0
    practice=bool(outcome["net"]>=1 and not loss and nogo and not invalid)
    supported=[r for r in opt if r["common_support"]]
    means={k:(float(np.mean([r[k] for r in group])) if group else None) for k,group in
        [("epe_gain",supported),("retention_gain",supported),("full_db_gain",opt),("crop_db_gain",opt)]}
    guard=bool(supported and means["retention_gain"]>=-.03 and means["full_db_gain"]>=-.10 and means["crop_db_gain"]>=-.10)
    timing={k:arms["S0"]["stop"]["p95"][k]-arms["E6"]["stop"]["p95"][k]
            if None not in (arms["S0"]["stop"]["p95"][k],arms["E6"]["stop"]["p95"][k]) else None for k in ("center","common","observed","native")}
    return dict(practical_gate=practice,valid=not invalid,invalid=invalid,statistical=outcome,gained=gain,lost=loss,rates=rates,arms=arms,routes=routes,
        quality=dict(common_supported=len(supported),total=12,conditional=means,passes_guards_only=guard,
                     optical_joint_with_complete_support=guard and len(supported)==12 and means["epe_gain"]>=.020),
        time_gain_ms=timing,
        counts=dict(live=len(samples),calibration=len(clocks),actors=sum(r["actor_writes"] for r in samples),frames=sum(r["assigned"] for r in samples),
            acks=sum(r["acks"] for r in samples),total_pre_post_verified=sum(r["assigned"] for r in samples),optical_probes=sum(len(r["probes"]) for r in samples),
            exact_state_twins=sum(r["budget"]["exact_twin"] for r in samples),programming_fallbacks=sum(len(r["fallback"]) for r in samples)))


if __name__ == "__main__":
    import score_transfer
    score_transfer.summary=summary
    runpy.run_path(str(ROOT/"score_parity.py"),run_name="__main__")
    result=read(ROOT/"transfer-score.json")
    routes=result["routes"]
    gaps=[route for route,r in routes.items() if not r["cases"]["S0"]["stop"]["budget"]["positive_control"]]
    before=equal=after=0
    for route,r in routes.items():
        a,b=(r["cases"][arm]["stop"]["brake"] for arm in ("S0","E6"))
        if not a or not b:continue
        before+=int(b["tick"]<a["tick"]);equal+=int(b["tick"]==a["tick"]);after+=int(b["tick"]>a["tick"])
    def dec(x,digits):
        return f"{x:.{digits}f}".replace(".",",")
    limitations=[]
    for route in gaps:
        y=routes[route]["cases"]["S0"]["stop"]["budget"]
        limitations.append(f"На маршруте {route} подавленная реакция добавила {dec(y['omit_extra_cm'],3)} см по заранее назначенной оси. Положительный контроль требовал больше 5 см. Для этого пути не установлен срок, нарушение которого доказанно выводит робот за предел допуска. Все его назначения сохранены в знаменателях.")
    note=(f"Среди маршрутов, на которых сработали обе системы, число случаев с более ранним фактическим торможением E6 — {before}, с тем же моторным тактом — {equal}, с более поздним — {after}. "+" ".join(limitations))
    report_path=ROOT/"README.md"
    text=report_path.read_text().replace("## Физическое действие и цена задержки",note+"\n\n## Физическое действие и цена задержки")
    text=text.replace("p=1,0000; H0 о равных или меньших шансах улучшения сохраняется на уровне 0,05","p=1,0000. Данных для отклонения H0 на уровне 0,05 не получено")
    text=text.replace(" результату; ", " результату. ").replace("до его проверки; ","до его проверки. ")
    report_path.write_text(text)
