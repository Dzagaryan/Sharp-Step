"""Replay the registered RGB decisions and match actual actions to physical interventions."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"north-star-window-live-v1"
spec=importlib.util.spec_from_file_location("core_clock_scorer",BASE/"score.py")
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from pixel_detector import PixelDetector
from mixture import MixtureDetector
D=core.read(ROOT/"design.json")
core.D=D
core.ROOT=ROOT
core.SPECS={r["clip_id"]:r for r in D["clips"]}

def folder(row):
    return "-".join(map(str,row))

def score_live(row):
    r,b,a,k=row
    core.MixtureDetector=PixelDetector if a=="E" else MixtureDetector
    path=ROOT/"cases"/folder(row)
    cam=core.read(path/"vision/camera.json")
    assert cam["optical_arm"]=="S" and cam["detector"]==a and cam["policy"]=="S"
    assert cam["preview_available"] is False
    assert set(core.read(path/"vision/optical-ingress.json")["signals"])=={"imu","joint","stance"}
    report=core.live_cell(row)
    event_frame=next(f["frame_id"] for f in cam["frames"] if f["close_s"]>core.SPECS[r]["signal_s"])
    return dict(report,first_exposure_after_switch=event_frame,
                fallback_emissions=[f["frame_id"] for f in cam["frames"] if f.get("base")=="unknown" and f["decision"]=="stop"])

def evaluate(route,turn,live_rows,clock_rows):
    doses=[clock_rows[route,turn,d] for d in D["calibration_doses_ms"]]
    instant=doses[0]["max_advance_m"]
    delta=[100*(s["max_advance_m"]-instant) for s in doses]
    threshold=100*D["tolerance_m"]
    first_failure=next((i for i,v in enumerate(delta[:-1]) if v>threshold+1.e-7),len(doses)-1)
    last=doses[first_failure-1]
    positive=delta[-1]>threshold+1.e-7
    arms={}
    for arm in D["arms"]:
        runs={}
        for kind in ("go","stop"):
            record=live_rows[route,turn,arm,kind]
            brake=record["first_brake"]
            twin=next((s for s in doses if s["tick"]==(brake["tick"] if brake else None)),None)
            match=bool(twin and (record["body_sha"],record["motor_sha"])==(twin["body_sha"],twin["motor_sha"]))
            if twin:
                assert match and abs(record["max_advance_m"]-twin["max_advance_m"])<1.e-7,(route,turn,arm,kind)
            correct_event=bool(kind=="stop" and brake and not record["false_stops"])
            runs[kind]=dict(first_write=brake,correct_event=correct_event,false_stop_frames=record["false_stops"],
                calibrated_timely=bool(correct_event and match and positive and brake["tick"]<=last["tick"]),
                false_green_brake=bool(kind=="go" and brake),physical_extra_cm=100*(record["max_advance_m"]-instant),
                match_dose=twin["dose"] if twin else None,exact_physical_twin=match,frame_count=len(record["planned_ms"]),
                period_frames=sum(v is not None and v<=1000/30+1e-8 for v in record["planned_ms"]),
                first_cue_frame=record["first_exposure_after_switch"],fallbacks=record["fallback_emissions"])
        arms[arm]=runs
    return dict(route=route,turn=turn,positive_physical_control=positive,omit_extra_cm=delta[-1],
        last_tested_safe_age_ms=last["native_age_ms"],first_failing_age_ms=doses[first_failure]["native_age_ms"],
        dose_extra_cm=delta,outcomes=arms)

def summary():
    live_rows={tuple(row):core.read(ROOT/"scores-live"/(folder(row)+".json")) for row in D["order"]}
    cs={}
    for r,b in D["assignments"]:
        source=BASE if r==D["development_anchor"] else ROOT
        for d in D["calibration_doses_ms"]:
            cs[r,b,d]=core.read(source/"scores-clock"/(folder((r,b,d))+".json"))
    groups=[evaluate(r,b,live_rows,cs) for r,b in D["assignments"]]
    result=dict(live=len(live_rows),new_clock=len(D["calibration"]),existing_anchor_clock=12,
                development=next(g for g in groups if g["route"]==D["development_anchor"]),
                prospective=[g for g in groups if g["route"]!=D["development_anchor"]])
    arms={}
    for a in D["arms"]:
        vals=[g["outcomes"][a] for g in result["prospective"]]
        assigned=[r for r in live_rows.values() if r["arm"]==a and r["route"]!=D["development_anchor"]]
        ages=[v for row in assigned for v in row["planned_ms"]]
        arms[a]=dict(correct=sum(v["stop"]["correct_event"] for v in vals),timely=sum(v["stop"]["calibrated_timely"] for v in vals),
            false_green=sum(v["go"]["false_green_brake"] for v in vals),false_early=sum(bool(v["stop"]["false_stop_frames"]) for v in vals),
            p95_scheduled_ms=core.p95(ages),frames=len(ages),acks=sum(row["published"] for row in assigned),
            frames_in_period=sum(v is not None and v<=1000/30+1.e-8 for v in ages))
    gained=[];lost=[]
    for g in result["prospective"]:
        a=g["outcomes"]
        if a["E"]["stop"]["calibrated_timely"] and not a["S"]["stop"]["calibrated_timely"]:gained.append(g["route"])
        if a["S"]["stop"]["calibrated_timely"] and not a["E"]["stop"]["calibrated_timely"]:lost.append(g["route"])
    result.update(arms=arms,gained_on_new=gained,lost_on_new=lost,
                  prospective_gate=bool(gained and not lost and not arms["E"]["false_green"] and not arms["E"]["false_early"]))
    return result

if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="summary":
        core.write(ROOT/"result.json",summary())
    else:
        assert stage in ("live","clock")
        output=ROOT/("scores-"+stage);output.mkdir(exist_ok=True)
        for row in D["order" if stage=="live" else "calibration"]:
            data=score_live(row) if stage=="live" else core.clock_cell(row)
            core.write(output/(folder(row)+".json"),data)
