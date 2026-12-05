"""Independent assessment of the four camera/preview assignments on the archived Go2 runs."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Slerp, Rotation

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
EDGE = RUNS / "north-star-edge-confirm-v1"
BASE = RUNS / "north-star-window-live-v1"
INPUT = RUNS / "north-star-window-command-live-v1"
sys.path.insert(0, str(INPUT))
import input_audit as provenance
from input_features import fp, predict, streams

audit = provenance.old
module_spec = importlib.util.spec_from_file_location("registered_window_clock_score", BASE / "score.py")
core = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(core)
from mixture import MixtureDetector
from optical import LampWorld, to_uint8

read = core.read
near = provenance.within
D = read(ROOT / "design.json")
SPECS = {s["clip_id"]: s for s in D["clips"]}
ARM = D["arms"]
F = np.arange(102)
C0 = (F + .5) / 30
HERO = np.arange(36,48)
WINDOW = slice(36,48)
FRACTIONS = (np.arange(24)+.5)/24-.5
NOMINAL = 1.913800640424501
cv2.setNumThreads(1)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False)+"\n")
    tmp.replace(path)


def full_physics(path):
    with np.load(path/"actual-actions.npz") as a, np.load(path/"body-truth.npz") as b:
        return {k: fp(src[k]) for src, keys in [(a, ["raw_actor_12", "processed_joint_targets_12", "command_body_3"]),
             (b, ["root_pos_w","root_quat_wxyz","lin_vel_w"])] for k in keys}


def calibration():
    core.ROOT = EDGE
    core.SPECS = SPECS
    core.D = D
    clocks = {}
    for route, branch in D["assignments"]:
        for dose in D["calibration_doses_ms"]:
            record = core.clock_cell((route,branch,dose))
            name = f"{route}-{branch}-{dose}"
            previous = read(EDGE/"scores-clock"/(name+".json"))
            assert previous == record, ("registered physical calibration", name)
            record["state_hashes"] = full_physics(EDGE/"clock"/name)
            clocks[(route, branch, dose)] = record
    assert len(clocks) == 48
    return clocks


def paired_budget(live, clocks):
    route, branch = live["route"], live["branch"]
    dose_set = [clocks[(route,branch,dose)] for dose in D["calibration_doses_ms"]]
    distance = [q["max_advance_m"]-dose_set[0]["max_advance_m"] for q in dose_set]
    limit = D["tolerance_m"]
    good = distance[-1] > limit+1e-9
    failure = next((i for i,x in enumerate(distance[:-1]) if x > limit+1e-9), len(distance)-1)
    safe = dose_set[failure-1]
    act = live["brake"]
    twin = next((x for x in dose_set if x["tick"] == (act["tick"] if act else None)), None)
    same = twin is not None and live["state_hashes"]==twin["state_hashes"]
    if twin:
        assert same and abs(live["max_advance_m"]-twin["max_advance_m"])<1e-7
    correct = bool(act and live["kind"]=="stop" and not live["false_ids"])
    return dict(dose=twin["dose"] if twin else None,exact_twin=same,correct=correct,positive_control=good,
        calibrated_timely=bool(correct and good and same and act["tick"]<=safe["tick"]),
        extra_cm=100*(live["max_advance_m"]-dose_set[0]["max_advance_m"]),
        tested_safe_event_age_ms=safe["native_age_ms"],first_unsafe_event_age_ms=dose_set[failure]["native_age_ms"],
        omit_extra_cm=100*distance[-1],host_before_tested_age=bool(act and act["host_event_bounds_ms"][1]<=safe["native_age_ms"]))


def score_case(row, source=ROOT):
    route, branch, arm, kind = row
    phase = D["camera_phase_s"][arm]
    ctime = C0 + phase
    s = SPECS[route]
    event = s["signal_s"]
    name = "-".join(row)
    # The optional historical test exercises the same mathematics on the existing zero-phase S records.
    case = source/"cases"/(name if source==ROOT else "-".join([route,branch,"S",kind]))
    assert (case/"finished.txt").is_file()
    cam = read(case/"vision/camera.json")
    ctrl = read(case/"controller.json")
    wall = read(case/"wall-clock.json")
    bus = read(case/"bus.json")
    ingress = read(case/"vision/optical-ingress.json")
    polls = read(case/"vision/poll-events.json")["ticks"]
    rows = cam["frames"]
    seen = audit.channel(bus, "C" if arm.startswith("P") else "S", branch)
    assert len(rows)==102 and cam["preview_available"]==arm.startswith("P") and ingress["arm"]=="S"
    assert cam["material"]==kind and cam["seed"]==s["scene_seed"]
    if source==ROOT and (case/"identity.json").is_file():
        ident=read(case/"identity.json")
        assert [ident[k] for k in ["route","branch","arm","stimulus"]]==row
    near(ctrl["signal_s"],event)
    near(wall["native_event_s"],event)
    ep=wall["epoch_monotonic_s"]
    with (np.load(case/"physics/trajectory.npz") as z,np.load(case/"actual-actions.npz") as a,
          np.load(case/"wall-clock.npz") as wc,np.load(case/"body-truth.npz") as b):
        t=z["time_s"];xyz=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
        joints=z["joints"][0];imu=z["imu"][0];contact=z["contacts_n"][0]
        mt=a["applied_s"];act=a["raw_actor_12"];joint=a["processed_joint_targets_12"];body=a["command_body_3"];ah=a["applied_host_monotonic_s"]
        rt=b["root_pos_w"]
        near(t,b["time_s"]);near(t,wc["native_time_s"]);host=wc["observed_host_monotonic_s"]
    assert np.all(np.diff(host)>0) and np.all(np.diff(ah)>0)
    near(wall["event_host_scheduled"],ep+event)
    channels=streams(t,imu,joints,contact,mt,body,mt,joint)
    assert set(ingress["signals"])=={"imu","joint","stance"}
    for key,src in ingress["signals"].items():
        measured,arrived,values=channels[key]
        near(src["t"],measured);near(src["arrived"],arrived);assert src["sha256"]==fp(values)
    rinterp=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    cpos=np.stack([np.interp(ctime,t,col) for col in xyz.T],axis=1);crot=rinterp(ctime).as_matrix()
    with np.load(case/"vision/centers.npz") as a:
        near(cpos,a["position_m"],2e-7);near(crot,a["rotation"],2e-7)
    with np.load(case/"vision/camera.npz") as a, np.load(case/"vision/motor-rgb.npz") as b:
        raw=a["raw_rgb"];enh=a["enhanced_rgb"];ids=b["frame_id"];delivered=b["enhanced_rgb"]
        assert raw.shape==enh.shape==(102,216,384,3)
        np.testing.assert_array_equal(enh[ids],delivered)
    assert [i for p in polls for i in p["consumed_ids"]]==ids.tolist()==[i for i,r in enumerate(rows) if r["ack_wall_s"] is not None]
    near([p["native_s"] for p in polls],np.arange(175)/50)
    # Detect unexpected current or future non-causal brightness or altered post-processing.
    world=LampWorld(s["scene_seed"],kind,event); detector=MixtureDetector()
    measurements={k:[] for k in ("center","common","observed","native","raw","enhanced","publish","poll")}
    canonical={};fingerprints=[];sharp=[];depth=[];fallback=[];locked=[];short=[];false=[];stop_ids=[]
    for i,(r,c) in enumerate(zip(rows,ctime,strict=True)):
        assert r["frame_id"]==i
        near(r["center_s"],c)
        prep=cam["preparations"][str(i)]; candidate=prep["candidate"]
        lock=np.floor((c-.020)*200+1e-8)/200
        near(prep["native_lock_s"],lock);near(candidate["cutoff_s"],lock)
        pre,valid=predict(channels,"S",lock,True,False)
        px=audit.proxy(pre);near(candidate["score_px"],px,1e-7)
        arrived=bool(seen and seen["sim_s"]<=lock+1e-9)
        active=bool(arrived and seen["packet"]["yaw_rad_s"] and seen["packet"]["apply_sim_s"]<=c<seen["packet"]["end_sim_s"])
        auto=bool(valid and px>=NOMINAL)
        assert [candidate[k] for k in ("sensor_ready","sensor_short","receipt_seen","plan_active","plan_override")]==[valid,auto,arrived,active,active and not auto]
        if arrived:assert seen["host_monotonic_s"]<=prep["host_prepare_s"]
        proposed=2 if active or auto else 8
        assert candidate["ms"]==proposed
        ms=r["exposure_ms"]
        assert ms==prep["ms"]
        if ms!=proposed:
            assert prep["selection"]=="missed-programming-fallback" and ms==8
            fallback.append(i)
        short.append(ms)
        if active and not auto: locked.append(i)
        near([r["open_s"],r["close_s"]],[c-ms/2000,c+ms/2000])
        near(r["complete_native_s"],np.ceil(200*(c+ms/2000)-1e-8)/200)
        assert prep["native_called_s"]<r["open_s"] and prep["host_prepare_s"]<=prep["host_maps_ready_s"]<=r["linear_ready_wall_monotonic_s"]
        assert fp(raw[i])==r["raw_sha"] and fp(enh[i])==r["enhanced_sha"] and r["payload_bytes"]==enh[i].nbytes
        assert r["raw_ready_wall_monotonic_s"]<=r["enhanced_ready_wall_monotonic_s"]<=r["decision_wall_monotonic_s"]<=r["payload_ready_wall_s"]<=r["publish_before_wall_s"]
        est,_=predict(channels,"S",lock,True,True)
        full=provenance.post_image(raw[i],ms,est)
        assert np.array_equal(full,enh[i]),(name,i,"full POST replay")
        if detector(enh[i])["decision"]!=r["decision"]:raise AssertionError((name,i,"RGB classifier"))
        if r["decision"]=="stop":
            stop_ids.append(i)
            if kind=="go" or r["close_s"]<=event:false.append(i)
        for key,field in (("raw","raw_ready_wall_monotonic_s"),("enhanced","enhanced_ready_wall_monotonic_s"),("publish","publish_after_wall_s"),("poll","poll_wall_s")):
            measurements[key].append(None if r.get(field) is None else 1000*(r[field]-ep-c))
        wk=wall["frames"][i]
        near([wk["center_s"],wk["center_scheduled_host"],wk["center_observed_host"]],[c,ep+c,np.interp(c,t,host)],1e-7)
        if r["ack_native_s"] is None:
            for k in ("center","common","native","observed"):measurements[k].append(None)
        else:
            j=round(r["ack_native_s"]*50)
            assert r["ack_actor_sha256"]==fp(act[j]) and r["consumer_rgb_sha256"]==fp(enh[i]) and i in polls[j]["consumed_ids"]
            near(r["ack_wall_s"],ah[j]);near(r["ack_native_s"],mt[j])
            assert r["publish_before_wall_s"]<=r["poll_wall_s"]<=r["poll_exit_wall_s"]<=ah[j]<=r["motor_copy_begin_wall_s"]
            values=[1000*(ah[j]-ep-c),1000*(ah[j]-ep-C0[i]),1000*(mt[j]-c),1000*(ah[j]-np.interp(c,t,host))]
            for k,v in zip(("center","common","native","observed"),values):measurements[k].append(float(v))
            near([wk["scheduled_center_to_ack_ms"],wk["observed_center_to_ack_ms"]],[values[0],values[3]],1e-5)
        if i in HERO:
            world.view.atlas=world.atlas["stop" if kind=="stop" and c>=event else "go"]
            world.view.paint(cpos[i],crot[i]);sharp.append(to_uint8(world.view.linear));depth.append(world.view.depth.copy())
        if i in (36,47):
            ts=c+FRACTIONS*(ms/1000);ps=np.stack([np.interp(ts,t,col) for col in xyz.T],axis=1)
            lin,_,_=world.acquire(ts,ps,rinterp(ts).as_matrix())
            noise=audit.independent_noise(lin,s["scene_seed"],i,ms)
            assert fp(to_uint8(lin))==r["clean_sha"] and np.array_equal(noise,raw[i]),(name,i,"physical render")
            canonical[str(i)]={"ms":ms,"pre_sha":fp(pre),"post_pose_sha":fp(est),"rgb_sha":fp(raw[i]),"enh_sha":fp(full)}
        if c+.004<event:fingerprints.append([i,ms,fp(raw[i]),fp(enh[i])])
    first=next((i for i in stop_ids if rows[i]["ack_native_s"] is not None),None)
    motor=audit.motor(case,ctrl,bus,arm,s,branch,first,rows)
    brake=None
    if first is not None:
        j=motor["first_stop_tick"]
        hi=np.searchsorted(t,event-1e-10);lo=hi if abs(t[hi]-event)<1e-9 else hi-1
        near(wall["event_observed_host_bracket"],host[[lo,hi]],1e-7)
        brake=dict(frame=first,tick=j,native_event_ms=1000*(mt[j]-event),host_event_bounds_ms=[1000*(ah[j]-host[hi]),1000*(ah[j]-host[lo])],
                   host_scheduled_event_ms=1000*(ah[j]-ep-event),center_to_motor_ms=measurements["center"][first],
                   actor_sha=fp(act[j]),joint_sha=fp(joint[j]),delivered_ms=1000*(rows[first]["publish_after_wall_s"]-ep-event))
    quality=provenance.quality(sharp,depth,cpos[WINDOW],crot[WINDOW],raw[WINDOW],enh[WINDOW])
    return dict(route=route,branch=branch,arm=arm,kind=kind,assigned=len(rows),acks=len(ids),measurements=measurements,brake=brake,
                false_ids=false,physics_prefix=[fp(rt[t<event-1e-9]),fp(act[mt<event-1e-9])],pre_event_rgb=fingerprints,
                quality=quality,probes=canonical,fallback=fallback,override=locked,exposures_ms=short,actor_writes=motor["count"],
                fps=wall["fps_capture_centers_101_intervals"],max_advance_m=core.excursion(t,rt,event),state_hashes=full_physics(case))


def aggregate_arm(cases):
    groups = {}
    for kind in ["stop", "go", "all"]:
        rows=[r for r in cases if kind=="all" or r["kind"]==kind]
        timings={key:[v for r in rows for v in r["measurements"][key]] for key in rows[0]["measurements"]}
        scores=[r["quality"] for r in rows]
        eligible=[q for q in scores if q["eligible"]]
        quality={}
        for method in ("available","raw"):
            quality[method]=dict(
                epe=float(np.mean([q["scores"][method]["epe"] for q in eligible])) if eligible else None,
                retention=float(np.mean([q["scores"][method]["retention"] for q in eligible])) if eligible else None,
                **{k:float(np.mean([q["scores"][method][k] for q in scores])) for k in ("full_db","crop_db")})
        bounds=[[r["brake"]["host_event_bounds_ms"][j] if r["brake"] else None for r in rows] for j in range(2)]
        groups[kind]=dict(assigned=len(timings["center"]),acks=sum(r["acks"] for r in rows),
            in_period=sum(x is not None and x<=1000/30+1e-8 for x in timings["center"]),
            in_period_common=sum(x is not None and x<=1000/30+1e-8 for x in timings["common"]),
            p95={k:core.p95(v) for k,v in timings.items()},
            p95_center_phases=[core.p95(timings["center"][j::3]) for j in range(3)],
            p95_common_phases=[core.p95(timings["common"][j::3]) for j in range(3)],
            cases=len(rows),supported=len(eligible),eligible=sum(q["eligible"] for q in scores),quality=quality,
            first_stops=sum(r["brake"] is not None for r in rows),timely=sum(r["budget"]["calibrated_timely"] for r in rows),
            false_cases=sum(bool(r["false_ids"]) for r in rows),false_ids=sum(len(r["false_ids"]) for r in rows),
            native_event_p95=core.p95([r["brake"]["native_event_ms"] if r["brake"] else None for r in rows]),
            host_event_bounds_p95=[core.p95(col) for col in bounds],
            fps_range=[min(r["fps"] for r in rows),max(r["fps"] for r in rows)])
    return groups


def difference(a,b):
    return None if a is None or b is None else a-b


def all_cases():
    assert len(D["order"])==32 and all((ROOT/"cases"/"-".join(row)/"finished.txt").is_file() for row in D["order"])
    return D["order"]


def summarize():
    shots=[read(ROOT/"scores-phase"/("-".join(row)+".json")) for row in all_cases()]
    calibrations=calibration()
    for s in shots:s["budget"]=paired_budget(s,calibrations)
    for route,_ in D["assignments"]:
        sib=[s for s in shots if s["route"]==route]
        assert len({tuple(s["physics_prefix"]) for s in sib})==1
        for p in ("0","6"):
            same=[s for s in sib if s["arm"].endswith(p)]
            assert len({s["quality"]["reference_sha"] for s in same})==1
            for i,a in enumerate(same):
                for b in same[:i]:
                    for one,two in zip(a["pre_event_rgb"],b["pre_event_rgb"],strict=True):
                        if one[:2]==two[:2]:assert one==two
    arms={a:aggregate_arm([s for s in shots if s["arm"]==a]) for a in ARM}
    contrasts={}
    for test,ref in [("P0","S0"),("P6","S6"),("S6","S0"),("P6","P0"),("P6","S0")]:
        key=f"{test}_vs_{ref}"
        contrasts[key]={}
        for sub in ("stop","go","all"):
            a=arms[test][sub];b=arms[ref][sub];qa=a["quality"]["available"];qb=b["quality"]["available"]
            qgain=difference(qb["epe"],qa["epe"]); rgain=difference(qa["retention"],qb["retention"])
            t=difference(b["p95"]["center"],a["p95"]["center"]);u=difference(b["p95"]["common"],a["p95"]["common"])
            strong= qgain is not None and qgain>=.020 and rgain>=-.03 and qa["full_db"]-qb["full_db"]>=-.1 and qa["crop_db"]-qb["crop_db"]>=-.1
            contrasts[key][sub]=dict(age_gain_ms=t,common_gain_ms=u,
                native_age_gain_ms=difference(b["p95"]["native"],a["p95"]["native"]),epe_gain=qgain,
                full_db_gain=qa["full_db"]-qb["full_db"],crop_db_gain=qa["crop_db"]-qb["crop_db"],retention_gain=rgain,
                observed_5ms_own=t is not None and t>=5,observed_5ms_common=u is not None and u>=5,
                quality_threshold_on_supported=strong,all_routes_supported=a["supported"]==b["supported"]==a["cases"],
                preview_combined_gate=bool(sub=="stop" and test[-1]==ref[-1] and t is not None and t>=5 and strong and a["supported"]==b["supported"]==a["cases"]))
    per={}
    for s in shots:
        key=s["route"]+"-"+s["kind"]
        per.setdefault(key,{})[s["arm"]]=dict(quality=s["quality"],first=s["brake"],budget=s["budget"],
            false_ids=s["false_ids"],p95_center=core.p95(s["measurements"]["center"]),p95_common=core.p95(s["measurements"]["common"]),
            short_window=s["exposures_ms"][WINDOW],programming_fallbacks=s["fallback"])
    return dict(cases=len(shots),full_rgb_ack=sum(s["acks"] for s in shots),assigned=sum(s["assigned"] for s in shots),
        calibration_doses=len(calibrations),exact_twins=sum(s["budget"]["exact_twin"] for s in shots),
        actor_writes=sum(s["actor_writes"] for s in shots),physics_rerender_probes=sum(len(s["probes"]) for s in shots),
        rgb_shutter_replays=sum(s["assigned"] for s in shots),programming_fallbacks=sum(len(s["fallback"]) for s in shots),
        arms=arms,contrasts=contrasts,by_route=per)


def ru(x,n=3):
    return "∞ / нет оценки" if x is None else f"{x:.{n}f}".replace(".",",")


def report(z):
    lines=["# Влияние фазы камеры и объявленного поворота на реальное применение кадра","",
      f"Выполнены {z['cases']} paced-прогона штатного актора Go2 на четырёх известных траекториях. Для {z['full_rgb_ack']} из {z['assigned']} кадров проверены полные RGB у контроллера, связь с моторным тактом и 12 фактически выданных команд. Для каждой фазы сенсорная S и система P с теми же датчиками используют одинаковую постобработку Photon S. У P есть отдельный реально доставленный пакет предстоящего поворота для выбора выдержки. Изменение лампы заранее неизвестно обеим сборкам.","",
      "## Скорость и качество","",
      "Основной знаменатель каждой строки — 408 кадров четырёх STOP-проходов. Вторая временная шкала всегда начинается в исходном нулевом центре соответствующего кадра. Фотометрия и трекинг рассчитаны на собственных физических центрах f36…47.","",
      "| Сборка | p95 свой / общий / наблюдаемый центр, мс | В 33,33 мс от своего центра | EPE, px192 | Удержание, % | PSNR полный / crop8, дБ | Поддержка окна, треки | STOP / вовремя из 4 | Ложные GO из 4 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,sub in z["arms"].items():
        x=sub["stop"];q=x["quality"]["available"];tm=x["p95"]
        lines.append(f"| {a} | {ru(tm['center'])} / {ru(tm['common'])} / {ru(tm['observed'])} | {x['in_period']}/{x['assigned']} | {ru(q['epe'],5)} | {ru(100*q['retention'],2) if q['retention'] is not None else 'нет'} | {ru(q['full_db'])} / {ru(q['crop_db'])} | {x['supported']}/4, {x['eligible']} | {x['first_stops']} / {x['timely']} | {sub['go']['false_cases']} |")
    lines+=["","| Сопоставление | Выигрыш p95 от своего / общего центра, мс | Изменение EPE в пользу кандидата, px192 | Изменение полного / crop8 PSNR, дБ | Δ удержания, п.п. |",
            "|---|---:|---:|---:|---:|"]
    for key,sub in z["contrasts"].items():
        x=sub["stop"]; lines.append(f"| {key.replace('_vs_',' против ')} | {ru(x['age_gain_ms'])} / {ru(x['common_gain_ms'])} | {ru(x['epe_gain'],5)} | {ru(x['full_db_gain'])} / {ru(x['crop_db_gain'])} | {ru(100*x['retention_gain'],2) if x['retention_gain'] is not None else 'нет'} |")
    outcomes=[z["contrasts"][k]["stop"] for k in ("P0_vs_S0","P6_vs_S6")]
    lines+=["",f"Целевых 5 мс от одного и того же центра против S достигли {sum(q['observed_5ms_common'] for q in outcomes)} из двух фаз. Порог 0,020 px с защитой −0,10 дБ на полном изображении и crop8 и −3 п.п. удержания на поддержанных окнах прошли {sum(q['quality_threshold_on_supported'] for q in outcomes)} из двух. Все критерии одновременно с поддержкой всех маршрутов прошли {sum(q['preview_combined_gate'] for q in outcomes)} из двух. Межфазовые разности качества включают наблюдение другой позы и другой сцены во времени.","","## Первое физическое торможение","","Задержка в таблице отсчитана по нативным часам от одного и того же внешнего события до фактического изменения управляющей команды. Указаны frame_id, задержка и дополнительный выкат в сантиметрах относительно немедленной реакции той же походки. Для пропущенного сигнала приведён выкат при продолжении.","",
      "| Маршрут | S0 | P0 | S6 | P6 | Последний допустимый / первый недопустимый измеренный срок, мс |","|---|---|---|---|---|---|"]
    for route,_ in D["assignments"]:
        row=z["by_route"][route+"-stop"]
        cells=[]
        for arm in ARM:
            q=row[arm];b=q["first"];budget=q["budget"]
            cells.append((f"f{b['frame']}, {ru(b['native_event_ms'],1)} мс" if b else "пропуск")+f", {ru(budget['extra_cm'],2)} см")
        b=row[ARM[0]]["budget"]
        lines.append("| "+route+" | "+" | ".join(cells)+f" | {ru(b['tested_safe_event_age_ms'],1)} / {ru(b['first_unsafe_event_age_ms'],1)} |")
    lines+=["",f"Воспроизведены {z['calibration_doses']} прежних нативных вмешательств по абсолютной оси исходного эксперимента. У {z['exact_twins']}/{z['cases']} новых прогонов совпали полные массивы поз, ориентаций и скоростей тела, 12 выходов актора и 12 выставленных уставок, включая случаи пропуска. Независимо воспроизведено {z['rgb_shutter_replays']} выборов выдержки и выходов POST; {z['physics_rerender_probes']} опорных кадров сверены по интеграции 24 подвыборок и исходным шумным байтам. Программных возвратов к исходной выдержке — {z['programming_fallbacks']}.","",
      "Отдельные измерения по всем 816 назначенным кадрам на сборку, распределения по трём фазам тактов, исходным шумным RGB, кадровому native age, временам подготовки/публикации/использования, интервалам host event→действие и по каждому из четырёх маршрутов доступны в машинном отчёте. Для временного порога использован порядковый p95 с полным знаменателем. Пропуск первого STOP учитывается как бесконечное время ответа на задачу; рядовые подтверждения полного RGB учитываются в кадровом времени. Четыре ранее изученных маршрута позволяют оценить механизм и очертить диапазон результата только для этого стенда.","",
      "[Полные показатели и маршрутные исходы](phase-score.json) · [Зарегистрированная методика](SCORE_PROTOCOL.md) · [Назначения](design.json)"]
    (ROOT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("cases","summary","archived-test"))
    parser.add_argument("--shard",type=int,default=0);parser.add_argument("--count",type=int,default=1)
    args=parser.parse_args()
    if args.stage=="archived-test":
        record=score_case([*D["assignments"][0],"S0","stop"],EDGE)
        original=read(EDGE/"scores-live"/("-".join([*D["assignments"][0],"S","stop"])+".json"))
        assert record["quality"]==original["quality"] and abs(core.p95(record["measurements"]["center"])-core.p95(original["planned_ms"]))<1e-6
        assert paired_budget(record,calibration())["exact_twin"]
        print("Archived 102 RGB PRE/POST/ACK plus physical probes, quality, and 48 calibration doses pass.")
    elif args.stage=="cases":
        orders=all_cases()
        dest=ROOT/"scores-phase";dest.mkdir(exist_ok=True)
        for row in orders[args.shard::args.count]:
            value=score_case(row);save(dest/("-".join(row)+".json"),value)
    else:
        result=summarize();save(ROOT/"phase-score.json",result);report(result)
