"""Compare STOP and GO on the two missed routes, including the motor-facing time sequence."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def diff(a,b):
    assert a.shape==b.shape
    neq=np.any(np.not_equal(a,b).reshape((len(a),-1)),axis=1)
    ii=np.flatnonzero(neq)
    return dict(n=len(a),equal=int(len(a)-len(ii)),first=int(ii[0]) if len(ii) else None,sha_stop=sha(a),sha_go=sha(b))
def check(route,arm,scores):
    row=[]
    for k in ("stop","go"):
        score=read(scores/f"{route}-right-{arm}-{k}.json")
        assert score["stop"] is None and not score["false_frames"]
        row.append((ROOT/"cases"/f"{route}-right-{arm}-{k}",score))
    (a,s),(b,g)=row
    si=read(a/"identity.json");gi=read(b/"identity.json")
    assert si["seed"]==gi["seed"] and si["scene_seed"]==gi["scene_seed"] and si["stimulus"]=="stop" and gi["stimulus"]=="go"
    va=read(a/"vision/camera.json")["frames"];vb=read(b/"vision/camera.json")["frames"]
    result={}
    def store(k,A,B):result[k]=diff(A,B)
    for file,keys in (("vision/camera.npz",("raw_rgb","enhanced_rgb")),("vision/motor-rgb.npz",("frame_id","enhanced_rgb")),
          ("actual-actions.npz",("applied_s","command_body_3","processed_joint_targets_12","raw_actor_12","frame_id")),
          ("body-truth.npz",("time_s","root_pos_w","root_quat_wxyz","lin_vel_w")),
          ("vision/exposure-clock.npz",("frame_id","center_native_s","open_native_s","close_native_s","subframe_native_s","exposure_ms","cutoff_native_s"))):
        with np.load(a/file) as x,np.load(b/file) as y:
            for k in keys:store(file+"/"+k,x[k],y[k])
    with np.load(a/"physics/trajectory.npz") as x,np.load(b/"physics/trajectory.npz") as y:
        for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n","joint_target_rad","foot_position_b_m"):
            store("native/"+k,x[k][0],y[k][0])
    for key in ("linear_sha256",):
        aa,bb=[read(p/"acquisition-evidence.json")[key] for p in (a,b)]
        store(key,np.asarray(aa,"S64"),np.asarray(bb,"S64"))
    for key in ("clean_sha","raw_sha","enhanced_sha","decision","consumer_rgb_sha256"):
        store("rgb_record/"+key,np.asarray([v[key] for v in va],"S64"),np.asarray([v[key] for v in vb],"S64"))
    det=lambda u:np.asarray([json.dumps(v["delivered"],sort_keys=True).encode() for v in u["detector"]],dtype="S256")
    store("complete_rgb_detector_outputs",det(s),det(g))
    groups=[]
    for path in (a,b):
        polling=read(path/"vision/poll-events.json")["ticks"]
        groups.append({int(round(v["native_s"]*50)):v["consumed_ids"] for v in polling})
    assert groups[0].keys()==groups[1].keys()
    changes=[dict(tick=t,native_s=t/50,stop_ids=groups[0][t],go_ids=groups[1][t]) for t in groups[0] if groups[0][t]!=groups[1][t]]
    slots=[dict(frame=i,stop_tick=u,go_tick=v) for i,(u,v) in enumerate(zip(s["perceived_slots"],g["perceived_slots"],strict=True)) if v!=u]
    assert bool(slots)==bool(changes)
    with np.load(a/"vision/exposure-clock.npz") as x,np.load(b/"vision/exposure-clock.npz") as y:
        relx=x["ack_host_s"]-float(x["epoch_host_s"]);rely=y["ack_host_s"]-float(y["epoch_host_s"])
        wall=dict(relative_monotonic_ack_times_identical=bool(np.array_equal(relx,rely)),
                  max_diff_ms=float(1000*np.max(np.abs(relx-rely))))
    return dict(route=route,arm=arm,seed=si["seed"],scene_seed=si["scene_seed"],
        scheduled_red_s=read(a/"controller.json")["signal_s"],red_material_visible_frames=s["acquisition"]["frames_with_red_photons"],
        byte_and_native_time_checks=result,all_checked_native_and_rgb_equal=all(v["first"] is None for v in result.values()),
        different_frames_by_50hz_receipt=slots,different_polls_by_50hz_observation=changes,wall_clock=wall)
def main(scores,out):
    rows=[check("chroma-confirm-"+tag,arm,scores) for tag in ("02","06") for arm in ("R8x","CX8x")]
    (out/"indistinguishable.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    L=["# Что фактически видел контроллер в четырёх парах STOP/GO","",
       "Для двух маршрутов с пропущенным STOP каждый раз сопоставлены два самостоятельно исполненных ролика одной и той же сборки. В первом после внешнего события действительно выбрана красная поверхность, во втором остаётся зелёная. "
       "Повторный рендер 24 подвыборок каждого кадра проверяет, оказалась ли красная поверхность хотя бы в одном пикселе. Сопоставлены все полные массивы обеих камер и все скопированные контроллером изображения, а также время их наблюдения на сетке привода.",
       "","| Старт | Камера | Равные шумные RAW | Равные полученные RGB | Равные векторы 12D актора | Равные 12D цели | Равные позы камеры | Первый иной кадр по содержанию | Кадров на разных тактах | Первый различающийся опрос, с |",
       "|---|---|---|---|---|---|---|---|---:|---|"]
    for r in rows:
        cc=r["byte_and_native_time_checks"]
        n=lambda k:f"{cc[k]['equal']}/{cc[k]['n']}"
        ids=[v["first"] for k,v in cc.items() if k.startswith(("vision/camera.npz","vision/motor-rgb.npz")) and v["first"] is not None]
        changes=r["different_polls_by_50hz_observation"]
        L.append(f"| {r['route'][-2:]} | {r['arm']} | {n('vision/camera.npz/raw_rgb')} | {n('vision/motor-rgb.npz/enhanced_rgb')} | "
                 f"{n('actual-actions.npz/raw_actor_12')} | {n('actual-actions.npz/processed_joint_targets_12')} | {n('native/camera_position_m')} | "
                 f"{min(ids) if ids else 'нет'} | {len(r['different_frames_by_50hz_receipt'])} | {changes[0]['native_s'] if changes else '—'} |")
    equal=sum(r["all_checked_native_and_rgb_equal"] for r in rows);same=sum(not r["different_polls_by_50hz_observation"] for r in rows)
    L+=["",f"В {equal}/4 парах целиком совпали поток физических отсчётов, полные RGB по порядку frame_id, весь выход цветового детектора, фактические команды и траектории. "
       f"В {same}/4 парах совпало также распределение полученных frame_id по всем настоящим 50-Гц тактам. "
       "Часы независимых процессов сохраняются отдельно. Разница в такте получения отражает наблюдаемое время, но сама по себе не устанавливает наличие информации о переключении цвета.",
       "", "[Все хеши и первые расхождения](indistinguishable.json) · [Наблюдаемость всех STOP](OBSERVABILITY.md) · [Подтверждающая серия](README.md)"]
    (out/"INDISTINGUISHABILITY.md").write_text("\n".join(L)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scores",type=Path,default=ROOT/"scores");p.add_argument("--out",type=Path,default=ROOT);a=p.parse_args();main(a.scores,a.out)
