"""Decompose every independent STOP from first red photons through actual physical braking."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(path): return json.loads(path.read_text())
def fmt(x,n=2): return "—" if x is None else f"{x:.{n}f}".replace(".",",")
def nearest(values,p=.95):
    if not values:return None
    v=sorted(values)
    return v[math.ceil(p*len(v))-1]

def main():
    design=read(ROOT/"design.json")
    specs={s["clip_id"]:s for s in design["clips"]}
    out={}
    for route,branch,arm,kind in design["order"]:
        case="-".join((route,branch,arm,kind))
        score=read(ROOT/"scores-live"/(case+".json"))
        cam=read(ROOT/"cases"/case/"vision/camera.json")
        event=specs[route]["signal_s"]
        steps=cam["frames"]
        photons=score["acquisition"]["frames_with_red_photons"]
        labels=[r["frame_id"] for r in steps if r["decision"]=="stop"]
        brake=score["brake"]
        stop=brake["frame"] if brake else None
        ack=[i for i in labels if steps[i]["ack_native_s"] is not None]
        assert stop==(ack[0] if ack else None)
        if kind=="go": assert not photons
        first=photons[0] if photons else None
        if stop is None: path="no_red_photons" if first is None else "red_photons_no_applied_stop"
        elif first is None or stop<first: path="stop_precedes_first_red_photons"
        else: path="applied_stop"
        if kind=="go":path="false_go" if stop is not None else "go"
        timing=dict(signal_to_first_red_close_native_ms=None if first is None else 1000*(steps[first]["close_s"]-event),
                    first_red_to_applied_detector_frame=None if first is None or stop is None else stop-first,
                    signal_to_first_recognition_close_native_ms=None if stop is None else 1000*(steps[stop]["close_s"]-event),
                    recognized_close_to_motor_native_ms=None if stop is None else 1000*(steps[stop]["ack_native_s"]-steps[stop]["close_s"]),
                    signal_to_motor_native_ms=brake["native_event_ms"] if brake else None,
                    signal_to_motor_host_bounds_ms=brake["host_event_bounds_ms"] if brake else None)
        if stop is not None:
            total=timing["signal_to_first_recognition_close_native_ms"]+timing["recognized_close_to_motor_native_ms"]
            assert abs(total-brake["native_event_ms"])<1e-7
        out[case]=dict(route=route,arm=arm,kind=kind,path=path,first_red_physical_frame=first,
                       first_detector_stop_frame=labels[0] if labels else None,first_applied_stop_frame=stop,
                       red_frames=len(photons),timing=timing)
    (ROOT/"event-traces.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    lines=["# От появления красного сигнала до торможения","",
           "Для каждого полного прохода на нативной траектории заново восстановлены все 24 оптические подвыборки каждого кадра. "
           "Первый кадр с красным светом содержит хотя бы одну подвыборку с проекцией красного материала в полезное поле камеры. "
           "Такой кадр может не содержать достаточно красных пикселей для устойчивой классификации. Отдельно фиксируются первый ответ детектора, "
           "первое фактически применённое торможение и отсутствие реакции. Все времена ниже на нативной шкале симулятора.",
           "", "| Сборка, STOP | Маршруты | Не было красных подвыборок | Свет попал, реакции не было | Реакция с красным светом | Реакция до попадания света | "
           "Сигнал → закрытие первого кадра со светом, p95 мс | От того кадра до распозн. кадра, p95 кадров | Событие → закрытие кадра решения, p95 мс | Закрытие кадра решения → привод, p95 мс |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("Sm6","Sm6x","Pm6","Pm6x"):
        rs=[r for r in out.values() if r["arm"]==a and r["kind"]=="stop"]
        labels=["no_red_photons","red_photons_no_applied_stop","applied_stop","stop_precedes_first_red_photons"]
        reason=[sum(r["path"]==s for r in rs) for s in labels]
        assert sum(reason)==len(rs)
        vals=[]
        for k in ("signal_to_first_red_close_native_ms","first_red_to_applied_detector_frame","signal_to_first_recognition_close_native_ms","recognized_close_to_motor_native_ms"):
            v=[r["timing"][k] for r in rs if r["timing"][k] is not None]
            vals.append(fmt(nearest(v))+" ("+str(len(v))+"/"+str(len(rs))+")")
        lines.append("| "+" | ".join(map(str,[a,len(rs),*reason,*vals]))+" |")
    lines.extend(["","Каждый p95 задержки посчитан по числу наблюдаемых событий, указанному в скобках. "
                 "При сравнении своевременности пропущенные события остаются в полном знаменателе. "
                 "Сумма отдельных процентилей не равна процентилю суммарной задержки.",
                 "", "[Данные по всем событиям](event-traces.json) · [Порог 5 см для каждого состояния](CALIBRATION.md)"])
    (ROOT/"EVENTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
