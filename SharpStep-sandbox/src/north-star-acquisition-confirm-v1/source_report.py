"""Read PRE and POST provenance through actual buses, preparations, and fixed weight identities."""
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(path): return json.loads(path.read_text())
def rank(values, q):
    sample=sorted(values)
    return sample[ceil(len(sample)*q)-1]
def fmt(x): return f"{x:.2f}".replace(".",",")

def main():
    design=read(ROOT/"design.json")
    freq={"imu":(10,20),"stance":(100,5),"joint":(50,20)}
    per={}
    for n,b,a,k in design["order"]:
        folder=ROOT/"cases"/("-".join((n,b,a,k)))
        assert (folder/"finished.txt").is_file()
        cam=read(folder/"vision/camera.json")
        ingress=read(folder/"vision/optical-ingress.json")
        bus=read(folder/"bus.json")
        assert cam["post_modalities"]==cam["optical_arm"]==ingress["arm"]=="S"
        r={"route":n, "branch":b, "kind":k, "arm":a}
        leads=[]; ready=[]; pref=[]; raw=[]
        sensor_age=defaultdict(list)
        for channel,(hz,transport) in freq.items():
            sig=ingress["signals"][channel]
            assert min(sig["t"])>=0 and all(abs((right-left)*hz-1)<1e-7 for left,right in zip(sig["t"],sig["t"][1:]))
            assert all(abs((v-t)*1000-transport)<1e-6 for v,t in zip(sig["arrived"],sig["t"],strict=True))
        arr=[ev for ev in bus["events"] if ev["kind"]=="observer_received"]
        assert bool(arr)==a.startswith("P")
        r["plan_native_lead_ms"]=None if not arr else 1000*(arr[0]["packet"]["apply_sim_s"]-arr[0]["sim_s"])
        props=[cam["preparations"][str(i)] for i in range(len(cam["frames"]))]
        for p,frame in zip(props,cam["frames"],strict=True):
            i=frame["frame_id"];cut=p["native_lock_s"];cand=p["candidate"]
            assert abs(cand["cutoff_s"]-cut)<1e-7
            leads.append(1000*(frame["open_s"]-p["native_called_s"]))
            for channel,sig in ingress["signals"].items():
                ix=bisect_right(sig["arrived"],cut+1e-12)-1
                if ix>=0:
                    sensor_age[channel].append(1000*(cut-sig["t"][ix]))
            if cand["sensor_ready"]: ready.append(i)
            if cand["plan_override"]: pref.append(i)
            if frame["exposure_ms"]==2:raw.append(i)
        with np.load(folder/"vision/exposure-clock.npz") as frames, np.load(folder/"wall-clock.npz") as native:
            observed=np.interp(frames["open_native_s"],native["native_time_s"],native["observed_host_monotonic_s"])
            np.testing.assert_allclose(observed,frames["open_observed_host_s"],rtol=0,atol=1e-8)
            prepared=np.asarray([p["host_maps_ready_s"] for p in props])
            np.testing.assert_allclose(prepared,frames["maps_ready_host_s"],rtol=0,atol=1e-8)
            r["maps_ready_before_observed_open_ms"]=((observed-prepared)*1000).tolist()
            r["maps_ready_before_scheduled_open_ms"]=((frames["open_scheduled_host_s"]-prepared)*1000).tolist()
            r["maps_preparation_ms"]=((prepared-frames["program_enter_host_s"])*1000).tolist()
        r.update(ready=ready,override=pref,short=raw,lead_ms=leads,latest_measurement_age_at_lock_ms=sensor_age,
                 frames=len(props),fallback=[i for i,p in enumerate(props) if p["selection"]=="missed-programming-fallback"])
        per["/".join((n,a,k))]=r
    weights={"../north-star-motion-dev-v1/model-preopen-S_joint.npz":"4819f8da782dff0414d43867a0b0bc1746e01862631879f677a381975b41266c",
             "../north-star-sustained-command-only-v1/forty-S.npz":"fe612a86cf071f0c788163073ce92478553ca4f63b05bfeaa4b59ec960b21c51"}
    for p,h in weights.items():
        assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    (ROOT/"input-provenance.json").write_text(json.dumps(dict(frequency_and_delivery_ms=freq,weight_sha256=weights,routes=per),
                   allow_nan=False,indent=1)+"\n")
    lines=["# Какие данные поступили до и после экспозиции","",
           "В исходном тракте PRE прогноз движения камеры для пяти относительных моментов выдаёт ridge-регрессия по доставленной истории IMU, контактов и суставов. "
           "Выбор 2 или 8 мс использует этот прогноз и обученный порог. P дополнительно получает пакет будущего поворота с началом, концом и угловой скоростью. "
           "На POST обе сборки используют одни и те же заранее подготовленные параметры от сенсорной модели и действительно полученный RAW. "
           "После геометрической коррекции и Photon исходный детектор присваивает метку света, контроллер забирает полное улучшенное RGB на такте 50 Гц. "
           "Фактический 12D-выход актора и 12 суставных целей регистрируются у привода. Эта S/P-пара измеряет вклад ранее известного плана поверх сенсоров.",
           "", "| Канал | Частота, Гц | Транспорт, мс | Возраст последнего доступного измерения при фиксации выбора, медиана / p95 мс |",
           "|---|---:|---:|---:|"]
    names={"imu":"IMU","joint":"Суставы","stance":"Контакты"}
    for channel,(hz,transport) in freq.items():
        measured=[x for r in per.values() for x in r["latest_measurement_age_at_lock_ms"][channel]]
        lines.append(f"| {names[channel]} | {hz} | {transport} | {fmt(rank(measured,.50))} / {fmt(rank(measured,.95))} |")
    lines+=["","| Вход, STOP | Кадры | Полная история доступна к выбору | План изменил рекомендацию S | Действительно 2 мс | Резервная выдержка | Вызов PRE до открытия, медиана / p95 мс |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ("Sm6","Sm6x","Pm6","Pm6x"):
        subset=[r for r in per.values() if r["kind"]=="stop" and r["arm"]==a]
        get=lambda key:sum(len(r[key]) for r in subset)
        lead=[x for r in subset for x in r["lead_ms"]]
        lines.append(f"| {a} | {sum(r['frames'] for r in subset)} | {get('ready')} | {get('override')} | {get('short')} | {get('fallback')} | "
                     f"{fmt(rank(lead,.5))} / {fmt(rank(lead,.95))} |")
    lines+=["","В следующей таблице время после расчёта карт до открытия сопоставлено на монотонных часах процесса. "
            "Наблюдаемое открытие независимо интерполировано по двум физическим шагам вокруг начала экспозиции. "
            "Для срока публикуется нижний хвост запаса, так как отрицательная величина означает реальное опоздание.",
            "", "| Сборка, STOP | Карт готово к наблюдаемому открытию | Карт готово к плановому открытию | Запас до наблюдаемого открытия, p5 / медиана мс | Время подготовки карт, медиана / p95 мс |",
            "|---|---:|---:|---:|---:|"]
    for arm in ("Sm6","Sm6x","Pm6","Pm6x"):
        selected=[r for r in per.values() if r["kind"]=="stop" and r["arm"]==arm]
        series=lambda name:[v for r in selected for v in r[name]]
        obs=series("maps_ready_before_observed_open_ms");sched=series("maps_ready_before_scheduled_open_ms");cost=series("maps_preparation_ms")
        assert min(cost)>=0 and len(obs)==len(sched)==len(cost)
        lines.append(f"| {arm} | {sum(v>=0 for v in obs)}/{len(obs)} | {sum(v>=0 for v in sched)}/{len(sched)} | "
                     f"{fmt(rank(obs,.05))} / {fmt(rank(obs,.5))} | {fmt(rank(cost,.5))} / {fmt(rank(cost,.95))} |")
    lead=[r["plan_native_lead_ms"] for r in per.values() if r["arm"].startswith("P")]
    lines+=["",f"Нативный запас пакета у P до применения запланированного поворота — {fmt(min(lead))}…{fmt(max(lead))} мс. "
            "На старте неполная история сенсоров приводит к предусмотренной выдержке. Датчик с низкой частотой увеличивает возраст последнего доступного измерения. "
            "В этой реализации выбор использует уже прибывшие значения до открытия, поэтому период датчика нельзя целиком прибавить к времени выдачи готового кадра.",
            "","[События PRE и возраст конкретного измерения на каждом кадре](input-provenance.json) · "
            "[Определение регрессии и лагов](../north-star-window-command-live-v1/input_features.py) · "
            "[Функция воспроизведения геометрической коррекции и Photon](../north-star-window-command-live-v1/input_audit.py)"]
    (ROOT/"INPUTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
