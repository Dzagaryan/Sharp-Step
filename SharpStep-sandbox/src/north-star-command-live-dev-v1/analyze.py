"""Independent ingress, optical and true actuator joins; descriptive short-route comparison."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.sched_setaffinity(0,{24,25})
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
ROOT=Path(__file__).resolve().parent
WALL=ROOT.parent/"north-star-wall-clock-v1"
CTRL=ROOT.parents[1]/"control_gs"
sys.path[:0]=[str(CTRL),str(WALL)]
import cv2
import numpy as np
import score_sustained
from score_photon_wall import analyze as optical
from summarize import q95
from optics import verify as verify_optics
cv2.setNumThreads(1)
score_sustained.N=36


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(np.asarray(value,dtype=np.float32).tobytes()).hexdigest()


def ingress(folder,arm):
    actual=read(folder/"vision/optical-ingress.json")
    assert actual["arm"]==arm and actual["stance_callbacks"]==0
    expected={"B":{"cmd"},"A":{"cmd","target"},"S":{"imu","joint","stance"},"C":{"imu","joint","stance","cmd","target"}}[arm]
    assert set(actual["signals"])==expected
    with np.load(folder/"physics/trajectory.npz") as z:
        t,c=z["time_s"],z["body_command_policy_use_s"]
        c_ok=c>=-1e-9
        assert actual["telemetry_callbacks"]==(len(t) if arm in ("S","C") else 0)
        for k in expected:
            if k=="cmd":
                times,delay,values=c[c_ok],0,z["body_command_m_s_rad_s"][0,c_ok]
            elif k=="target":
                times,delay,values=c[c_ok],0,z["joint_target_issued_rad"][0,c_ok]
            elif k=="imu":
                times,delay,values=t[::20],.02,z["imu"][0,::20]
            elif k=="joint":
                times,delay,values=t[::4],.02,z["joints"][0,::4]
            else:
                times,delay,values=t[::2],.005,z["contacts_n"][0,::2]
            record=actual["signals"][k]
            np.testing.assert_allclose(record["t"],times,rtol=0,atol=1e-10)
            np.testing.assert_allclose(record["arrived"],times+delay,rtol=0,atol=1e-10)
            assert record["sha256"]==digest(values),k
    return dict(channels=sorted(expected),callback_count=actual["telemetry_callbacks"],cadence_sha_verified=len(expected))


def calculate(folder,spec,arm,design):
    a=ingress(folder,arm)
    v=folder/"vision"
    controller=read(v/"controller.json");wall=read(v/"wall-clock.json");stage=read(v/"photon-stages.json")
    assert controller["seed"]==spec["scene_seed"] and controller["frame_count"]==36 and controller["subframes"]==24
    assert (stage["capture"],stage["restoration"],stage["light"])==("motion_"+arm.lower(),"photon_"+arm.lower(),1000)
    model=ROOT.parent/"north-star-sustained-command-only-v1"/f"forty-{arm}.npz"
    assert stage["source_sha256"][model.name]==hashlib.sha256(model.read_bytes()).hexdigest()
    meta=read(folder/"physics/metadata.json")
    assert meta["seed"]==spec["seed"] and meta["clip_id"]==spec["clip_id"] and meta["command_waypoints"]==spec["command_waypoints"]
    assert meta["initial_pose"]==spec["initial_pose"] and meta["warmup_s"]==design["warmup_s"]
    with np.load(v/"frames.npz") as z:
        poses=z["origin"],z["rotation"]
    centers=(np.arange(36)+.5)/30.
    wall["id_rows"]=score_sustained.ordered(wall["frames"],36,"host")
    stages=score_sustained.ordered(stage["frames"],36,"photon")
    deliveries=score_sustained.ordered(read(v/"async-delivery.json"),36,"poll")
    motor,phys=score_sustained.native(folder,controller["scene"],poses,controller,wall,stages,deliveries,centers,design)
    quad=verify_optics(folder,poses[0][0],poses[1][0],controller["seed"],stages)
    diagnostics=optical(folder)
    limits=np.repeat(design["limits_ms"],[6,12,18])
    ages=np.asarray([1000*(motor[i]-c) if i in motor else np.inf for i,c in enumerate(centers)])
    original=np.array([np.inf if x is None else x for x in diagnostics["latencies_ms_missing_as_null"]])
    np.testing.assert_allclose(original,ages,rtol=0,atol=1e-6)
    relevant=np.asarray([1000*(r["used_s"]-c) if r["used_s"] is not None else np.inf for r,c in zip(controller["rows"],centers)])
    aged=ages<=limits+1e-7
    native_deadline=relevant<=limits+1e-7
    mapped=[]
    ts,ws=np.asarray(wall["ticks"]).T
    for i,c in enumerate(centers):
        deadline=c+limits[i]/1000
        mapped.append(i in motor and (motor[i]<=np.interp(deadline,ts,ws)+1e-8))
    plans=[stage["plans"][str(i)] for i in range(36)]
    assert plans[0]["selection"]=="startup-fixed"
    return dict(status="scored",arm=arm,clip=spec["clip_id"],seed=spec["seed"],ingress=a,physical=phys,quadrature=quad,
        image=diagnostics["quality"],native=diagnostics["native"],n_assigned=36,age_ms=diagnostics["latencies_ms_missing_as_null"],
        deadline_pass_native=int(native_deadline.sum()),deadline_pass_host=int(aged.sum()),deadline_pass_host_mapped=sum(mapped),
        deadlines_host_per_phase=[int(aged[a:b+1].sum()) for a,b in design["deadline_bins"]],
        cold_start_frames=sum(p["selection"]=="startup-fixed" for p in plans),
        camera_program_fallback=sum(p["selection"]=="missed-programming-fallback" for p in plans),
        maps_before_open=diagnostics["maps_before_open"],programmed_before_open=diagnostics["programmed_before_open"],
        exposure_gs2=diagnostics["exposure_2ms"],host_stage=diagnostics["stage"],
        actual_enhanced_rgb_hz=diagnostics["enhanced_rgb_rate_hz"],depth_scope="near <=1m, 3x12 frames",
        target_ready_before_action_verified=len(motor))


def aggregate(rows,design):
    total=36*len(design["clips"]); arms={}
    for name in design["arms"]:
        assigned=[r for r in rows if r["arm"]==name]
        valid=[r for r in assigned if r["status"]=="scored"]
        ages=[(v if v is not None else np.inf) for row in valid for v in row["age_ms"]]+[np.inf]*(total-len(valid)*36)
        ph=[sum(v["deadlines_host_per_phase"][i] for v in valid) for i in range(3)]
        quality={}
        for source in ("raw","output"):
            arr=[v["image"][source] for v in valid]
            usable=len(arr)==len(assigned) and all(r["eligible_tracks"] for r in arr) and all(v["physical"]["geometry_and_reset_pass"] and v["quadrature"]["passed"] for v in valid)
            quality[source]=dict(route_mean_epe=float(np.mean([v["endpoint_px_at_192"] for v in arr])) if usable else None,
                 route_mean_retention=float(np.mean([v["retained_fraction"] for v in arr])) if usable else None,
                 route_mean_psnr=float(np.mean([v["mean_frame_psnr_db"] for v in arr])) if len(arr)==len(assigned) else None,
                 tracks=sum(v["eligible_tracks"] for v in arr),
                 retained=sum(round(v["retained_fraction"]*v["eligible_tracks"]) for v in arr if v["eligible_tracks"]))
        arms[name]=dict(assigned=total,scored=len(valid),native_sha_verified=sum(v["physical"]["applied_frame_sha_verified"] for v in valid),
            intended_within_nominal=int(np.sum(np.asarray(ages)<=1000/30+1e-8)),
            task_host_pass=sum(ph),task_host_by_phase=ph,all_assigned_p95_ms=q95(ages),quality=quality,
            gs2=sum(v["exposure_gs2"] for v in valid),maps_before_open=sum(v["maps_before_open"] for v in valid),
            program_before_open=sum(v["programmed_before_open"] for v in valid),
            startup_frames=sum(v["cold_start_frames"] for v in valid),fallbacks=sum(v["camera_program_fallback"] for v in valid),
            task_native_pass=sum(v["deadline_pass_native"] for v in valid),task_mapped_pass=sum(v["deadline_pass_host_mapped"] for v in valid),
            observed_rgb_rate_range=([min(v["actual_enhanced_rgb_hz"] for v in valid),max(v["actual_enhanced_rgb_hz"] for v in valid)] if valid else None))
    comp={}
    for m in ("B","A"):
        for n in ("S","C"):
            x,y=arms[m],arms[n]
            q,p=x["quality"]["output"],y["quality"]["output"]
            if any(v is None for v in (q["route_mean_epe"],p["route_mean_epe"],x["all_assigned_p95_ms"],y["all_assigned_p95_ms"])):
                comp[m+"_vs_"+n]={"qualified":False,"reason":"incomplete route or nonfinite latency"}
                continue
            epe=p["route_mean_epe"]-q["route_mean_epe"];ret=q["route_mean_retention"]-p["route_mean_retention"]
            db=q["route_mean_psnr"]-p["route_mean_psnr"];ms=y["all_assigned_p95_ms"]-x["all_assigned_p95_ms"]
            quality=epe>=-.02 and ret>=-.03 and db>=-.1
            comp[m+"_vs_"+n]=dict(quality_eligible=bool(quality),gain_ms=ms,epe_gain_px=epe,retention_gain=ret,psnr_gain_db=db,
                observed_speed_gate=bool(ms>=5),qualified=bool(quality and ms>=5 and x["all_assigned_p95_ms"]<=1000/30 and x["task_host_pass"]/total>=.95))
    by={(r["clip"],r["arm"]):r for r in rows}
    by_route={}
    for spec in design["clips"]:
        clip=spec["clip_id"];by_route[clip]={}
        for arm in ("B","A"):
            a,b=by[clip,arm],by[clip,"S"]
            if a["status"]!="scored" or b["status"]!="scored":
                by_route[clip][arm]=None
                continue
            x,y=a["image"]["output"],b["image"]["output"]
            ta,tb=a["native"]["scheduled_center_to_applied_p95_ms"],b["native"]["scheduled_center_to_applied_p95_ms"]
            by_route[clip][arm]=dict(gain_vs_s_p95_ms=tb-ta if ta is not None and tb is not None else None,
                epe_gain_vs_s=(y["endpoint_px_at_192"]-x["endpoint_px_at_192"] if x["eligible_tracks"] and y["eligible_tracks"] else None),
                psnr_gain_vs_s_db=x["mean_frame_psnr_db"]-y["mean_frame_psnr_db"])
    return {"arms":arms,"contrasts":comp,"by_route":by_route}


def fmt(n,d=4):
    return "—" if n is None else f"{n:.{d}f}".replace(".",",")


def render(r):
    msg=["# Живая проверка режима «только команды» на Go2","",
         "Три ранее открытых маршрута прошли по четыре холодных старта. Поток шёл от рендеринга GS2/GS8 на фактической позе через шесть шумовых полос камеры и улучшенные пиксели к цветовому детектору и настоящему выходу политики 12 суставов в PhysX. Все сборки использовали одинаковые веса фотометрического декодера и четыре замороженных варианта прогноза движения из 40 TRAIN. На каждом входе проверены значения и времена реально полученных пакетов.","",
         "| Вход | Проверенных действий | ≤33,33 мс | p95 центр→действие, мс | Фазовый срок | EPE, px | PSNR, дБ | Удержано |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,a in r["arms"].items():
        q=a["quality"]["output"]
        msg.append(f"| {m} | {a['native_sha_verified']}/{a['assigned']} | {a['intended_within_nominal']}/{a['assigned']} | {fmt(a['all_assigned_p95_ms'],3)} | {a['task_host_pass']}/{a['assigned']} | {fmt(q['route_mean_epe'],5)} | {fmt(q['route_mean_psnr'],3)} | {q['retained']}/{q['tracks']} |")
    msg.extend(["","B получает опубликованную команду корпуса, A также получает 12 целевых углов. Измерения IMU, состояний суставов и контактов поступают S. C получает и измерения, и отправленные команды. Физическая политика робота использует датчики для локомоции во всех вариантах. До накопления достаточной истории используется GS8 без деформации.",
        "", "| Сравнение | Выигрыш p95, мс | Выигрыш EPE, px | Выигрыш PSNR, дБ | Удержание, п.п. | Условие качества | Весь наблюдаемый допуск |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for label,v in r["contrasts"].items():
        if "gain_ms" not in v:
            msg.append(f"| {label} | — | — | — | — | — | нет |");continue
        msg.append(f"| {label.replace('_vs_',' против ')} | {fmt(v['gain_ms'],3)} | {fmt(v['epe_gain_px'],5)} | {fmt(v['psnr_gain_db'],3)} | {fmt(100*v['retention_gain'],3)} | {'да' if v['quality_eligible'] else 'нет'} | {'да' if v['qualified'] else 'нет'} |")
    msg+=["","Требование полезной скорости составляет 5 мс против немедленного эталона при p95 ≤33,33 мс. Бюджет потери качества равен 0,020 px EPE, 0,10 дБ PSNR и 3 п.п. удержания. При отсутствии использования у изображения бесконечный возраст. Описательные фазовые сроки 23,33/150/210 мс заимствованы из прежней короткой калибровки. Число укладывающихся по фазам приводится по всем 18/36/54 назначениям каждого входа.","",
        "| Вход | Начало /18 | Поворот /36 | Слежение /54 | Готовы карты до затвора | GS2 | Холодные кадры |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m,a in r["arms"].items():
        p=a["task_host_by_phase"]
        msg.append(f"| {m} | {p[0]} | {p[1]} | {p[2]} | {a['maps_before_open']}/{a['assigned']} | {a['gs2']} | {a['startup_frames']} |")
    msg+=["", "| Маршрут | Вход | Выигрыш p95 против S, мс | Выигрыш EPE против S, px | Выигрыш PSNR против S, дБ |",
          "|---|---|---:|---:|---:|"]
    for clip,paired in r["by_route"].items():
        for m,v in paired.items():
            if v is None:
                msg.append(f"| {clip} | {m} | — | — | — |")
            else:
                msg.append(f"| {clip} | {m} | {fmt(v['gain_vs_s_p95_ms'],3)} | {fmt(v['epe_gain_vs_s'],5)} | {fmt(v['psnr_gain_vs_s_db'],3)} |")
    qualified=sum(row["quadrature"]["n"] for row in r["case_rows"] if row.get("quadrature",{}).get("passed"))
    msg+=["",f"Независимая проверка исходного сигнала GS24 против GS96 охватила {qualified}/432 кадров в полностью прошедших прогонах. Допуски для каждого кадра MAE ≤0,25 уровней RGB8 и p99 ошибки ≤2. Проверен также хеш интегрированного изображения.", "", "Возраст измерен в реальном настольном времени от планового центра до фактической записи. Проверены SHA сырого 12-мерного действия, его соответствие yaw и появление заданий приводов на следующем физическом тике. Фотонная камера в этих часах включает стоимость имитации шума. Каждый маршрут имеет одинаковый вес для PSNR и признаковых метрик. Три старых маршрута дают лишь описательные результаты и не устанавливают эффект в независимой популяции или на аппаратном роботе.",
          "", "Покадровые часы, SHA движения, фактический FPS, знаменатели и результаты по каждому назначению приведены в [summary.json](summary.json). [Регистрация](REGISTRATION.md). [Сравнение на одинаковых траекториях и пикселях](../north-star-sustained-command-only-v1/README.md).",""]
    return "\n".join(msg)


def main():
    design=read(ROOT/"design.json")
    assert len(design["order"])==12
    for clip,arm in design["order"]:
        assert (ROOT/"cases"/f"{clip}-{arm}"/"load-after.txt").is_file(),"all twelve must finish before scientific scoring"
    specs={r["clip_id"]:r for r in design["clips"]}
    rows=[]
    for clip,arm in design["order"]:
        folder=ROOT/"cases"/f"{clip}-{arm}"
        failed=folder/"failed-exit-code.txt"
        if failed.exists():
            rows.append(dict(status="acquisition_failed",arm=arm,clip=clip,reason=failed.read_text().strip()))
            continue
        try:
            rows.append(calculate(folder,specs[clip],arm,design))
        except Exception as exc:
            rows.append(dict(status="integrity_failure",arm=arm,clip=clip,reason=f"{type(exc).__name__}: {exc}"))
    result=dict(format="sharpstep-issued-command-live-audit-v1",case_rows=rows,**aggregate(rows,design))
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (ROOT/"README.md").write_text(render(result))


if __name__=="__main__":
    main()
