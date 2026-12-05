"""Follow each acknowledged RGB claim to the following actual 50 Hz joint application."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "north-star-observed-light-live-dev-v1"

def read(path):
    return json.loads(path.read_text())

def stream(base, row):
    case = base / "cases" / "-".join(row)
    camera = read(case / "vision/camera.json")["frames"]
    evidence = read(case / "acquisition-evidence.json")["observed"]
    epoch = read(case / "wall-clock.json")["epoch_monotonic_s"]
    with np.load(case / "actual-actions.npz") as actions:
        native = actions["applied_s"]
        host = actions["applied_host_monotonic_s"]
        actors = actions["raw_actor_12"]
    np.testing.assert_allclose(native, np.arange(174) / 50, atol=1e-9, rtol=0)
    assert np.all(np.diff(host) > 0)
    rows = []
    for frame in camera:
        if frame["ack_native_s"] is None:
            continue
        i = frame["frame_id"]
        k = round(frame["ack_native_s"] * 50)
        assert k+1 < len(native) and hashlib.sha256(actors[k].tobytes()).hexdigest() == frame["ack_actor_sha256"]
        np.testing.assert_allclose(frame["ack_wall_s"], host[k], rtol=0, atol=1e-9)
        ob = evidence.get(str(i))
        copied = frame["motor_copy_end_wall_s"]
        completed = ob["observe_end_s"] if ob else copied
        assert host[k] <= copied <= completed <= host[k+1] and (ob is not None) == bool(evidence)
        rows.append(dict(frame=i, tick=k, next_tick=k+1,
                         interval_ms=(host[k+1]-host[k])*1000,
                         next_lateness_ms=(host[k+1]-(epoch+native[k+1]))*1000,
                         processing_after_ack_ms=(completed-host[k])*1000,
                         completion_to_next_ms=(host[k+1]-completed)*1000,
                         completion_before_ideal_next_ms=(epoch+native[k+1]-completed)*1000))
    return rows

def main(out):
    d = read(HERE/"design.json")
    paths, groups = {}, {}
    for name, branch, arm, kind in d["order"]:
        key = "/".join((name, arm, kind))
        paths[key] = {label: stream(base, [name,branch,use,kind])
                      for label,base,use in (("free",HERE,arm),("observed_fixed",PRIMARY,arm),("L",PRIMARY,"L_"+arm.split("_")[1]))}
    for arm in d["arms"]:
        for label in ("free","observed_fixed","L"):
            frames = [r for k,v in paths.items() if k.split("/")[1]==arm for r in v[label]]
            row = dict(frames=len(frames),last_measure_after_scheduled_next=sum(int(r["completion_before_ideal_next_ms"]<0) for r in frames))
            for field in ("interval_ms","next_lateness_ms","processing_after_ack_ms","completion_to_next_ms"):
                arr = [r[field] for r in frames]
                row[field+"_p95"] = float(np.quantile(arr,.95,method="inverted_cdf"))
            row["min_completion_to_next_ms"] = min(r["completion_to_next_ms"] for r in frames)
            groups[arm+"/"+label] = row
    out.mkdir(parents=True, exist_ok=True)
    (out/"next-tick.json").write_text(json.dumps(dict(groups=groups,records=paths),indent=1,allow_nan=False)+"\n")
    lines = ["# Такт привода после считывания RGB","",
             "Для каждой полученной моторной квитанции по frame_id найден действительный момент применения следующих 12 суставных целей, ровно через один физический такт 50 Гц. Измерена длительность между применениями по монотонным часам. Завершением работы для бесплатной головы считается окончание копирования RGB, для двух остальных — готовность признака observe. Все три сборки используют общий шов физики, фотонный шум и полное моторное копирование.",
             "","| Свет и сборка | Квитанции со следующим тактом | Интервал p95, мс | Опоздание следующего такта против сетки p95, мс | После ACK до готовности p95, мс | Минимум до фактического следующего такта, мс | Готовность после планового следующего такта |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, values in groups.items():
        lines.append("| "+" | ".join([arm,str(values["frames"]),
             *(f'{values[field]:.3f}' for field in ("interval_ms_p95","next_lateness_ms_p95","processing_after_ack_ms_p95","min_completion_to_next_ms")),
             str(values["last_measure_after_scheduled_next"])])+" |")
    lines.extend(["","Число квитанций и фактический FPS каждого назначения приведены в [основном отчёте](README.md). [Каждый моторный такт](next-tick.json)."])
    (out/"NEXT_TICK.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE)
    main(p.parse_args().out)
