"""Verify the crossed camera-phase and pixel detector intervention for the same four Go2 paths."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
OLD=RUNS/"north-star-edge-confirm-v1"
PHASE=RUNS/"north-star-phase-live-v1"
sys.path[:0]=[str(PHASE),str(OLD)]
import score_phase as base
from pixel_detector import PixelDetector
import mixture
import lamp_detector
import pixel_detector
import edge

read,save,ru=base.read,base.save,base.ru
D=read(ROOT/"design.json")
THRESHOLD=read(OLD/"threshold.json")["threshold"]
assert THRESHOLD==16.41097101641468


def terminal():
    return all((ROOT/"cases"/"-".join(v)/"finished.txt").is_file() for v in D["order"])


def source(phase):
    return ROOT if phase else OLD


def dual_replay(case,record,new):
    cam=read(case/"vision/camera.json")
    if new:
        arm=record["arm"]
        assert cam["detector"]==arm and cam["policy"]=="S" and not cam["preview_available"] and cam["post_modalities"]=="S"
        expected=[Path(mixture.__file__),Path(lamp_detector.__file__)]
        if arm=="E6":expected.extend([Path(pixel_detector.__file__),Path(edge.__file__),OLD/"threshold.json"])
        assert cam["classifier_sources"]=={p.name:sha256(p.read_bytes()).hexdigest() for p in expected}
        assert cam["detector_threshold"]==(THRESHOLD if arm=="E6" else None)
    s=mixture.MixtureDetector();e=PixelDetector(THRESHOLD)
    effects=[];both=[];hashes=[]
    with np.load(case/"vision/camera.npz") as data:
        enhanced=data["enhanced_rgb"]
        for i,img in enumerate(enhanced):
            so=s(img);eo=e(img);r=cam["frames"][i]
            assert so["decision"]==eo["base"]
            actual=eo if record["arm"].startswith("E") else so
            for k,v in actual.items():
                assert v==r[k],(case.name,i,k)
            if eo["decision"]!=so["decision"]:
                effects.append(dict(frame=i,mixture=so["decision"],pixel=eo["decision"],score=eo["score"],anchor=eo["anchor_frame"]))
            both.append((so["decision"],eo["decision"]))
            hashes.append([r["complete_native_s"],r["exposure_ms"],r["raw_sha"],r["enhanced_sha"]])
    assert e.capture.calls==102
    return {"first_mixture":next((i for i,x in enumerate(both) if x[0]=="stop"),None),
            "first_edge":next((i for i,x in enumerate(both) if x[1]=="stop"),None),
            "overrides":effects,"rgb":hashes}


def single(row,phase):
    directory=source(phase)
    route,branch,arm,kind=row
    base.ROOT=directory
    base.D=dict(D,camera_phase_s={name:phase for name in ("E6","S6","E","S")})
    base.MixtureDetector=PixelDetector if arm.startswith("E") else mixture.MixtureDetector
    case=directory/"cases"/"-".join(row)
    record=base.score_case(row,source=directory)
    record["dual"]=dual_replay(case,record,phase>0)
    record["phase"]=phase
    if phase==0:
        past=read(OLD/"scores-live"/("-".join(row)+".json"))
        assert record["quality"]==past["quality"]
        for key,old_key in (("center","planned_ms"),("observed","observed_ms"),("native","native_ms")):
            np.testing.assert_allclose(record["measurements"][key],past[old_key],rtol=0,atol=1e-6)
        assert bool(record["brake"])==bool(past["first_brake"])
        if record["brake"]:assert record["brake"]["tick"]==past["first_brake"]["tick"]
    return record


def prefix(a,b):
    phase=a["phase"]
    folder=source(phase)/"cases"
    names=lambda q:"-".join(q[k] for k in ("route","branch","arm","kind"))
    ticks=[q["brake"]["tick"] if q["brake"] else None for q in (a,b)]
    split=(min(t for t in ticks if t is not None)/50) if ticks[0]!=ticks[1] else 1e6
    visible=0
    for aa,bb in zip(a["dual"]["rgb"],b["dual"]["rgb"],strict=True):
        if max(aa[0],bb[0])>split+1e-9:break
        assert aa==bb,(names(a),names(b),"longitudinal image equality",visible)
        visible+=1
    with np.load(folder/names(a)/"actual-actions.npz") as x,np.load(folder/names(b)/"actual-actions.npz") as y:
        m=x["applied_s"]<split-1e-9
        for k in ("raw_actor_12","processed_joint_targets_12","command_body_3"):np.testing.assert_array_equal(x[k][m],y[k][m])
    with np.load(folder/names(a)/"body-truth.npz") as x,np.load(folder/names(b)/"body-truth.npz") as y:
        keep=x["time_s"]<=split+1e-9
        for k in ("root_pos_w","root_quat_wxyz","lin_vel_w"):np.testing.assert_array_equal(x[k][keep],y[k][keep])
    assert a["quality"]==b["quality"],"same images and same optical quality prior to the lamp"
    return dict(matched_complete_images=visible,matched_actor_ticks=int(m.sum()),matched_body_ticks=int(keep.sum()),
        first_different_motor_tick_s=None if split>1e5 else split)


def score_summary():
    assert terminal()
    clocks=base.calibration()
    keys=[(r,b) for r,b in D["assignments"]]
    cohorts={}
    for block,arms in (("phase0",("S","E")),("phase6",("S6","E6"))):
        rows=[read(ROOT/"scores-joint"/("-".join((r,b,a,k))+".json")) for r,b in keys for a in arms for k in ("stop","go")]
        for row in rows:row["budget"]=base.paired_budget(row,clocks)
        by={(q["route"],q["arm"],q["kind"]):q for q in rows}
        paired={};gained=[];lost=[];false=[];effect_cm=[];budget_details={}
        for route,branch in keys:
            paired[route]={};budget_details[route]={}
            for kind in ("stop","go"):
                a,b=(by[(route,arm,kind)] for arm in arms)
                paired[route][kind]=prefix(a,b)
                for rec in (a,b):
                    details=budget_details[route].setdefault(rec["arm"],{})
                    details[kind]=dict(budget=rec["budget"],brake=rec["brake"],
                         first_mixture=rec["dual"]["first_mixture"],first_edge=rec["dual"]["first_edge"],
                         overrides=rec["dual"]["overrides"],false_ids=rec["false_ids"],program_fallbacks=rec["fallback"])
                if kind=="stop":
                    if b["budget"]["calibrated_timely"] and not a["budget"]["calibrated_timely"]:gained.append(route)
                    if a["budget"]["calibrated_timely"] and not b["budget"]["calibrated_timely"]:lost.append(route)
                    effect_cm.append(a["budget"]["extra_cm"]-b["budget"]["extra_cm"])
                if b["false_ids"]:false.append([route,kind])
        cohorts[block]=dict(arms={a:base.aggregate_arm([r for r in rows if r["arm"]==a]) for a in arms},matched_prefix=paired,
            routes=budget_details,timely_edge_minus_sensor=len(gained)-len(lost),gained=gained,lost=lost,edge_false_cases=false,
            mean_rollout_saved_cm=float(np.mean(effect_cm)),route_rollout_saved_cm={r:d for (r,_),d in zip(keys,effect_cm)},
            primary_joint_gate=bool("edge-confirm-01" in gained and not lost and not false),
            verified_cases=len(rows),rgb_ids=sum(r["acks"] for r in rows),physical_twins=sum(r["budget"]["exact_twin"] for r in rows),
            probes=sum(len(r["probes"]) for r in rows),actor_ticks=sum(r["actor_writes"] for r in rows))
    c0,c6=cohorts["phase0"],cohorts["phase6"]
    g0=c0["arms"]["E"]["go"]["false_cases"]-c0["arms"]["S"]["go"]["false_cases"]
    g6=c6["arms"]["E6"]["go"]["false_cases"]-c6["arms"]["S6"]["go"]["false_cases"]
    return dict(calibration_doses=len(clocks),cohorts=cohorts,
        interaction=dict(additional_timely_count=c6["timely_edge_minus_sensor"]-c0["timely_edge_minus_sensor"],
            additional_timely_fraction=(c6["timely_edge_minus_sensor"]-c0["timely_edge_minus_sensor"])/4,
            false_green_count_difference=g6-g0,additional_mean_cm_saved=c6["mean_rollout_saved_cm"]-c0["mean_rollout_saved_cm"],
            route_extra_cm_saved={r:c6["route_rollout_saved_cm"][r]-c0["route_rollout_saved_cm"][r] for r,_ in keys}))


def report(r):
    c=r["cohorts"];g=r["interaction"];z=c["phase6"]
    text=["# Совместный эффект фазы камеры и детектора у края изображения","",
        f"На четырёх ранее известных физических путях детектор края при +6 мс вернул {len(z['gained'])} своевременных остановок относительно исходного детектора той же фазы. Потеряно {len(z['lost'])}. В восьми новых полностью зелёных потоках ложных торможений {sum(x['go']['false_cases'] for x in z['arms'].values())}. Зарегистрированное условие возврата маршрута 01 с сохранением ранее принятых и без ложной остановки {('выполнено' if z['primary_joint_gate'] else 'не выполнено')}.","",
        "| Время серии и детектор | Правильные / своевременные STOP из 4 | Ложные GO из 4 | p95 свой / общий нулевой центр, мс | В пределах 33,33 мс | Near EPE, px192 | Удержание, % | PSNR полный / crop8, дБ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for block,coh in c.items():
        for a,splits in coh["arms"].items():
            x=splits["stop"];q=x["quality"]["available"];tm=x["p95"]
            text.append(f"| {block}, {a} | {x['first_stops']} / {x['timely']} | {splits['go']['false_cases']} | {ru(tm['center'])} / {ru(tm['common'])} | {x['in_period']}/{x['assigned']} | {ru(q['epe'],5)} | {ru(q['retention']*100,2) if q['retention'] is not None else 'нет'} | {ru(q['full_db'])} / {ru(q['crop_db'])} |")
    text+=["","Кадровая задержка использует все 408 ID четырёх STOP-проходов в каждой строке; ещё 408 GO-ID на сборку опубликованы в результатах. Сравнение классификаторов по host-времени допустимо внутри одного временного блока. Фазы 0 и +6 запускались в разных блоках.","",
       "| Маршрут | S при 0 | E при 0 | S при +6 | E при +6 | Дополнительное сокращение выката при +6, см |",
       "|---|---|---|---|---|---:|"]
    for route,_ in D["assignments"]:
        vals=[]
        for coh in c.values():
            for arm in coh["arms"]:
                x=coh["routes"][route][arm]["stop"];b=x["brake"]
                vals.append((f"f{b['frame']}, {ru(b['native_event_ms'],1)} мс" if b else "пропуск")+f", {ru(x['budget']['extra_cm'],2)} см")
        text.append(f"| {route} | "+" | ".join(vals)+f" | {ru(g['route_extra_cm_saved'][route],2)} |")
    text+=["",f"В таблице для первого фактического торможения приведены frame_id, нативное время от одного и того же физического изменения лампы и избыточный выкат относительно немедленного ответа. Разность эффектов E−S между фазами составила {g['additional_timely_count']:+d} своевременных исходов из 4 ({ru(100*g['additional_timely_fraction'],1)} п.п.), {g['false_green_count_difference']:+d} ложных зелёных исходов и {ru(g['additional_mean_cm_saved'],2)} см дополнительного снижения среднего выката.","",
       "## Что проверено","",
       f"Новые 16 проходов дали {z['rgb_ids']} полных подтверждённых RGB и {z['actor_ticks']} физических записей штатного 12D-актора. Для всех назначенных IDs сверены PRE, полный выход Photon S, оба RGB-решения и времена привода. {z['probes']} опорных кадров побайтно повторились из 24 подвыборок и исходного фотонного шума. {z['physical_twins']}/16 точных двойников совпали с одним из {r['calibration_doses']} прежних нативных вмешательств по актору, его цели и полной физике тела. Те же операции выполнены для 16 исторических S/E при нулевой фазе. В каждой паре сравниваются изображения и управляющие записи до первого расходящегося двигательного такта. Наблюдения после него принадлежат своему физическому продолжению.","",
       "Трекинг и PSNR рассчитаны на одинаковом улучшенном RGB до смены лампы внутри каждой фазы. Оба детектора получают один и тот же кадр. Использованы только сенсорные настройки без канала preview; эксперимент измеряет распознавание внешнего события и его физическую цену. Четыре выбранных маршрута были известны до запуска.","",
       "[Калибровки, доказательства совпадения, контрольные прогоны и часы](joint-score.json) · [Зарегистрированная проверка](SCORE_PROTOCOL.md)"]
    (ROOT/"README.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["cases","summary","archive-test"])
    parser.add_argument("--shard",type=int,default=0);parser.add_argument("--count",type=int,default=1)
    opt=parser.parse_args()
    if opt.stage=="archive-test":
        rs=[single([*D["assignments"][0],a,"stop"],0.) for a in ("S","E")]
        print(prefix(*rs))
    elif opt.stage=="cases":
        assert terminal()
        dest=ROOT/"scores-joint";dest.mkdir(exist_ok=True)
        jobs=[(v,.006) for v in D["order"]]+[([r,b,a,k],0.) for r,b in D["assignments"] for a in ("S","E") for k in ("stop","go")]
        for row,p in jobs[opt.shard::opt.count]:
            save(dest/("-".join(row)+".json"),single(row,p))
    else:
        result=score_summary();save(ROOT/"joint-score.json",result);report(result)
