"""Prospective matched endpoint and clock analysis on all 12 enrolled Go2 states."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta, binomtest

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
sys.path.insert(0,str(RUNS/"north-star-phase-edge-joint-v1"))
import score_joint as joint
base=joint.base
core=base.core
ru=base.ru
read,save=base.read,base.save
D=read(ROOT/"design.json")
SPEC={s["clip_id"]:s for s in D["clips"]}
assert len(SPEC)==12 and len(D["order"])==48 and len(D["calibration"])==144


def initialize():
    base.ROOT=core.ROOT=ROOT
    base.SPECS=core.SPECS=SPEC
    base.D=core.D=D


def terminal():
    for prefix,rows in (("cases",D["order"]),("clock",D["calibration"])):
        if any(not (ROOT/prefix/"-".join(map(str,r))/"finished.txt").is_file() for r in rows):
            return False
    return True


def score_case(row):
    initialize()
    arm=row[2]
    base.MixtureDetector=joint.PixelDetector if arm=="E6" else joint.mixture.MixtureDetector
    record=base.score_case(row,source=ROOT)
    record["phase"]=D["camera_phase_s"][arm]
    case=ROOT/"cases"/"-".join(row)
    record["dual"]=joint.dual_replay(case,record,True)
    return record


def score_clock(row):
    initialize()
    record=core.clock_cell(row)
    p=ROOT/"clock"/"-".join(map(str,row))
    record["state_hashes"]=base.full_physics(p)
    return record


def lower_cp(x,n,tail):
    return 0. if x==0 else float(beta.ppf(tail,x,n-x+1))


def upper_cp(x,n,tail):
    return 1. if x==n else float(beta.ppf(1-tail,x+1,n-x))


def exact_rate(x,n):
    return dict(yes=x,n=n,fraction=x/n,ci95=[lower_cp(x,n,.025),upper_cp(x,n,.025)],
        lower_one95=lower_cp(x,n,.05),upper_one95=upper_cp(x,n,.05))


def paired(gain,loss,n):
    diff=gain+loss
    p=float(binomtest(gain,diff,.5,alternative="greater").pvalue) if diff else 1.
    return dict(improved=gain,lost=loss,tied=n-diff,discordant=diff,net=gain-loss,net_fraction=(gain-loss)/n,
        one_sided_sign_p=p,reject_null_at_point05=p<.05,
        conditional_improved_rate=exact_rate(gain,diff) if diff else None,
        net_lower95_bonferroni=lower_cp(gain,n,.025)-upper_cp(loss,n,.025),
        gain_rate=exact_rate(gain,n),loss_rate=exact_rate(loss,n))


def opt_pair(qs,qe):
    a,b=qs["quality"],qe["quality"]
    x=a["scores"]["available"];y=b["scores"]["available"]
    common=bool(a["eligible"] and b["eligible"])
    return dict(s_tracks=a["eligible"],e_tracks=b["eligible"],common_support=common,
        epe_gain=x["epe"]-y["epe"] if common else None,retention_gain=y["retention"]-x["retention"] if common else None,
        full_db_gain=y["full_db"]-x["full_db"],crop_db_gain=y["crop_db"]-x["crop_db"],same_sharp=a["reference_sha"]==b["reference_sha"])


def equal_until(x,y,keys,mask):
    return all(np.array_equal(x[k][mask],y[k][mask]) for k in keys)


def physics_prefix(first,other):
    cases=[ROOT/"cases"/"-".join(q[k] for k in ("route","branch","arm","kind")) for q in (first,other)]
    stops=[q["brake"]["tick"] if q["brake"] else None for q in (first,other)]
    cut=min(t for t in stops if t is not None)/50 if stops[0]!=stops[1] else 1e6
    with np.load(cases[0]/"actual-actions.npz") as a,np.load(cases[1]/"actual-actions.npz") as b:
        k=a["applied_s"]<cut-1e-9
        assert equal_until(a,b,("raw_actor_12","processed_joint_targets_12","command_body_3"),k)
    with np.load(cases[0]/"body-truth.npz") as a,np.load(cases[1]/"body-truth.npz") as b:
        keep=a["time_s"]<=cut+1e-9
        assert equal_until(a,b,("root_pos_w","root_quat_wxyz","lin_vel_w"),keep)
    return dict(common_motor_ticks=int(k.sum()),common_body_ticks=int(keep.sum()),first_divergent_s=None if cut>1e5 else cut)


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
            paired=list(zip(go["pre_event_rgb"],red["pre_event_rgb"],strict=True))
            unequal=[u[0] for u,v in paired if u!=v]
            same_exposure_changed=[u[0] for u,v in paired if u[:2]==v[:2] and u!=v]
            # An early false stop can physically change the subsequent green-camera trajectory.
            if not (go["false_ids"] or red["false_ids"]):assert not same_exposure_changed
            common_green[arm]=dict(frames=len(paired),unequal=unequal)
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


def depict(q):
    brake=q["brake"]
    return (f"f{brake['frame']}, {ru(brake['native_event_ms'],1)} мс" if brake else "пропуск")+f", {ru(q['budget']['extra_cm'],2)} см"


def report(v):
    t=v["statistical"];rates=v["rates"];a=v["arms"];cnt=v["counts"]
    ok="выполнен" if v["practical_gate"] else "не выполнен"
    text=["# Перенос изменённой фазы и краевого детектора на 12 новых маршрутов","",
      f"Практический критерий переноса **{ok}**. Базовая S0 своевременно применила первое торможение на {rates['S0']['timely']['yes']}/12 новых маршрутах, комбинированная E6 — на {rates['E6']['timely']['yes']}/12. Маршрутов с дополнительным успехом {t['improved']}, с потерей прежнего успеха {t['lost']}. На полностью зелёных испытаниях S0 дала {rates['S0']['false_go']['yes']}/12 ложных остановок, E6 — {rates['E6']['false_go']['yes']}/12.","",
      f"Парный односторонний точный sign-test эффекта E6 против S0: p={ru(t['one_sided_sign_p'],4)}; H0 о равных или меньших шансах улучшения {'отвергается' if t['reject_null_at_point05'] else 'сохраняется'} на уровне 0,05. Независимые единицы — 12 начальных состояний. Чистая разность своевременных остановок {ru(100*t['net_fraction'],1)} п.п., консервативная нижняя 95%-я граница {ru(100*t['net_lower95_bonferroni'],1)} п.п. Обычные кадровые ACK считаются отдельно от первого события.","",
      "| Сборка | Своевременные STOP / 12 | Точный 95% ДИ доли успехов | Ложные GO / 12 | p95 от своего / общего нулевого центра, мс | В 33,33 мс (STOP) | EPE, px192 | Удержание, % | Полный / crop8 PSNR | Окна / треки |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in D["arms"]:
        z=a[arm]["stop"];q=z["quality"]["available"];tm=z["p95"];interval=rates[arm]["timely"]["ci95"]
        text.append(f"| {arm} | {z['timely']}/12 | {ru(100*interval[0],1)}–{ru(100*interval[1],1)}% | {rates[arm]['false_go']['yes']}/12 | {ru(tm['center'])} / {ru(tm['common'])} | {z['in_period']}/{z['assigned']} | {ru(q['epe'],5)} | {ru(q['retention']*100,2) if q['retention'] is not None else 'нет'} | {ru(q['full_db'])} / {ru(q['crop_db'])} | {z['supported']}/12, {z['eligible']} |")
    qo=v["quality"];diff=qo["conditional"]
    text+=["",f"На сопоставимых {qo['common_supported']}/12 оптических окнах разность EPE в пользу E6 составила {ru(diff['epe_gain'],5)} px192, разность удержания — {ru(100*diff['retention_gain'],2) if diff['retention_gain'] is not None else 'нет'} п.п. Разности полного и crop8 PSNR для всех 12 маршрутов — {ru(diff['full_db_gain'])} и {ru(diff['crop_db_gain'])} дБ. Каждый из двух пакетов оценивается по резкой цели в собственные моменты съёмки. Разница во времени применения E6 относительно S0 от единого исходного нулевого расписания составила {ru(v['time_gain_ms']['common'])} мс выигрыша; от собственных центров — {ru(v['time_gain_ms']['center'])} мс.","",
      "## Физическое действие и цена задержки","",
      "Показаны первый сработавший frame_id, время от одних и тех же мировых часов события до фактически выданной команды и лишний выкат относительно немедленного прекращения команды на том же пути. Для пропуска приводится выкат при продолжении движения. Сроки справа получены отдельными нативными испытаниями; за последним измеренным временем интерполяция не выполняется.","",
      "| Новый маршрут | S0 | E6 | Последнее безопасное / первое недопустимое измеренное время, мс |","|---|---|---|---:|"]
    for route,row in v["routes"].items():
        x=row["cases"]["S0"]["stop"];y=row["cases"]["E6"]["stop"];cal=x["budget"];last=cal["first_unsafe_event_age_ms"]
        text.append(f"| {route} | {depict(x)} | {depict(y)} | {ru(cal['tested_safe_event_age_ms'],1)} / {ru(last,1) if last is not None else 'не достигнуто в сетке'} |")
    text+=["",f"Проверены {cnt['acks']}/{cnt['frames']} полных RGB, {cnt['actors']} реальных 12D выходов актора и все {cnt['calibration']} назначенных временных вмешательств. У {cnt['exact_state_twins']}/{cnt['live']} испытаний совпали актор, 12 выставленных суставных целей, команды и все сохранённые состояния тела с соответствующей полной калибровкой. Независимо воспроизведены все {cnt['total_pre_post_verified']} причинных решений PRE и результатов POST; для {cnt['optical_probes']} кадров повторены 24 подвыборки с шумом. Обе системы работали на одинаковом симуляторе Go2 и получали только допустимые для их оптики сенсорные признаки. Перенос касается комбинации сдвига камеры и RGB-детектора; он не позволяет выделить отдельный эффект каждой стадии или пользу управляющих команд.","",
      "[Парные исходы по всем 12 маршрутам, отдельные GO, STOP, интервалы, качество и часы](transfer-score.json) · [Зарегистрированные проверки](SCORE_PROTOCOL.md)"]
    (ROOT/"README.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["cases","clock","summary","selftest"]);parser.add_argument("--shard",type=int,default=0);parser.add_argument("--count",type=int,default=1)
    args=parser.parse_args()
    if args.stage=="selftest":
        assert paired(0,0,12)["one_sided_sign_p"]==1 and paired(0,0,12)["conditional_improved_rate"] is None
        assert np.isclose(paired(5,0,12)["one_sided_sign_p"],1/32) and np.isclose(paired(1,1,12)["one_sided_sign_p"],.75)
        print("Matched sign/empty-support/bounds fixtures pass; prior phase and pixel archives serve as optical references.")
    elif args.stage=="summary":
        result=summary();save(ROOT/"transfer-score.json",result);report(result)
    else:
        assert terminal()
        rows=D["order"] if args.stage=="cases" else D["calibration"]
        directory=ROOT/("scores-live" if args.stage=="cases" else "scores-clock");directory.mkdir(exist_ok=True)
        for row in rows[args.shard::args.count]:
            out=score_case(row) if args.stage=="cases" else score_clock(row)
            save(directory/("-".join(map(str,row))+".json"),out)
