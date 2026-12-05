"""Attribute the available time at phase-sensitive GS6 versus GS8 frames to measured callbacks."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
stages = ("linear", "noisy", "enhanced", "target")
read = lambda p: json.loads(p.read_text())


def budget(case):
    vis = case / "vision"
    wh = read(vis/"wall-clock.json")
    ticks, host = np.array(wh["ticks"]).T
    epoch = wh["epoch_monotonic_s"]
    wall = {r["frame_id"]:r for r in wh["frames"]}
    journal = {r["frame_id"]:r for r in read(vis/"photon-stages.json")["frames"]}
    latches = {round(t*50): ms for t, ms in read(vis/"control-grace.json")["polls"]}
    with np.load(vis/"all-actor-applications.npz") as a:
        motors = a["applied_sim_s"]
    rows = []
    for i in range(36,48,3):
        center = wall[i]["sim_center_s"]
        nominal = center + 1/300.
        m = np.argmin(abs(motors - nominal))
        assert abs(motors[m] - nominal) < 1e-8
        q = np.argmin(abs(ticks - nominal))
        assert abs(ticks[q] - nominal) < 1e-8
        # The native actuator write lies between consecutive recorded physics samples. At the
        # next sample it is already too late even for a zero-cost decoder on this host trace.
        after = epoch + host[q+1]
        ms = journal[i]["exposure_ms"]
        stamp = [journal[i]["wall_"+stage+"_ready"] for stage in stages]
        assert np.all(np.diff(stamp) >= 0)
        rows.append(dict(case=case.name, frame_id=i, shutter_ms=ms, nominal_early_motor_s=nominal,
                         actual_grace_poll_ms=latches.get(round(nominal*50),0), 
                         earliest_tick_host_s=host[q], following_physics_host_s=host[q+1],
                         shutter_close_from_center_ms=ms/2,
                         linear_ready_age_ms=1000*(stamp[0]-epoch-center),
                         host_linear_after_latest_possible_motor=bool(stamp[0]>after),
                         host_rgb_after_latest_possible_motor=bool(stamp[1]>after),
                         host_detection_after_latest_possible_motor=bool(stamp[-1]>after),
                         shot_and_quantize_ms=1000*(stamp[1]-stamp[0]),
                         enhancement_ms=1000*(stamp[2]-stamp[1]), detection_ms=1000*(stamp[3]-stamp[2]),
                         target_ready_age_ms=1000*(stamp[3]-epoch-center)))
    return rows


def main():
    rows = [r for case in sorted((ROOT/"cases-v2").iterdir()) for r in budget(case)]
    assert len(rows)==36 and sum(r["shutter_ms"]==6 for r in rows)==20
    metrics = ("linear_ready_age_ms","shot_and_quantize_ms","enhancement_ms","detection_ms","target_ready_age_ms")
    summary={}
    for ms in (6,8):
        selected=[r for r in rows if r["shutter_ms"]==ms]
        summary[ms]={"n":len(selected), "median":{k:float(np.median([r[k] for r in selected])) for k in metrics},
                     "past_upper_motor":{stage:sum(r["host_"+stage+"_after_latest_possible_motor"] for r in selected)
                                         for stage in ("linear","rgb","detection")}}
    (ROOT/"stage-budget.json").write_text(json.dumps(dict(by_shutter=summary, rows=rows),indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
