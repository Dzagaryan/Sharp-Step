"""Exact consumer payload joins and timing of motor and polling relative to the unmodified audit."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
p95=lambda y:float(np.quantile(y,.95,method="inverted_cdf"))
def compact(v):return dict(n=len(v),median=float(np.median(v)),p95=p95(v),max=max(v))
def check_case(p):
    cam=read(p/"vision/camera.json");events=read(p/"vision/poll-events.json")["ticks"];frames=cam["frames"]
    wall=read(p/"wall-clock.json")
    stamps={round(e["native_s"]*50):e for e in events if e["native_s"]>=-1e-10}
    assert len(stamps)==len(events) and list(stamps)==list(range(len(stamps)))
    seen=[i for e in events for i in e["consumed_ids"]]
    assert seen==sorted(set(seen))
    with np.load(p/"vision/motor-rgb.npz") as z:ids=z["frame_id"];copies=z["enhanced_rgb"]
    with np.load(p/"vision/camera.npz") as z:enh=z["enhanced_rgb"]
    with np.load(p/"actual-actions.npz") as z:raw=z["raw_actor_12"];t=z["applied_s"];host=z["applied_host_monotonic_s"];mids=z["frame_id"]
    assert seen==ids.tolist()
    arm=cam["assignment"];policy="eager" if arm.startswith("eager") else "audit"
    rows=[];original=read(p/"controller.json")
    for i,row in enumerate(frames):
        assert row["sealed"] and row["payload_bytes"]==216*384*3
        h=wall["frames"][i]["center_observed_host"];ready=row["payload_ready_wall_s"];a0=row["audit_start_wall_s"];a1=row["audit_end_wall_s"];pub0=row["publish_before_wall_s"];pub1=row["publish_after_wall_s"]
        assert row["enhanced_ready_wall_monotonic_s"]<=row["decision_wall_monotonic_s"]<=ready and pub0<=pub1 and a0<=a1
        if policy=="eager":assert ready<=pub0<=pub1<=a0<=a1
        else:assert ready<=a0<=a1<=pub0<=pub1
        assert row["first_delivered_wall_s"]>=pub0
        values=dict(case=p.name,policy=policy,frame=i,stimulus="go" if arm.endswith("go") else "stop",
            payload_ready_to_publish_ms=1000*(pub0-ready),audit_ms=1000*(a1-a0),publish_bracket_ms=1000*(pub1-pub0),publish_to_delivery_ms=1000*(row["first_delivered_wall_s"]-pub0),
            first_delivery_before_audit_done=bool(row["first_delivered_wall_s"]<a1),acked=False)
        if row["ack_wall_s"] is not None:
            j=round(row["ack_native_s"]*50);ep=stamps[j]
            assert i in ep["consumed_ids"] and row["poll_enter_wall_s"]==ep["enter_wall_s"] and row["poll_exit_wall_s"]==ep["exit_wall_s"]
            assert ep["enter_wall_s"]<=row["poll_wall_s"]<=ep["exit_wall_s"]<=host[j]<=row["motor_copy_begin_wall_s"]<=row["motor_copy_end_wall_s"]
            assert pub0<=row["poll_wall_s"] and row["ack_actor_sha256"]==sha(raw[j])
            k=int(np.flatnonzero(ids==i)[0]);assert np.array_equal(copies[k],enh[i])
            assert sha(copies[k])==row["consumer_rgb_sha256"]==row["enhanced_sha"]
            if row["first_stop_action"]:
                assert mids[j]==i and original["actual_stop_write"]["frame_id"]==i
            previous=stamps[j-1] if j else None
            definite=next((z for z in events if z["enter_wall_s"]>=pub1),None)
            if definite:assert ep["native_s"]<=definite["native_s"]+1e-9
            age=1000*(host[j]-h);late=age>1000/30
            values.update(acked=True,age_observed_ms=age,late=late,frame_control_tick=j,
                    poll_before_audit_done=row["poll_wall_s"]<a1,poll_entirely_before_audit_done=ep["exit_wall_s"]<a1,
                    motor_before_audit_done=host[j]<a1,hold_back_prior_poll_with_ready_RGB=bool(previous and ready<=previous["exit_wall_s"]<a1),
                    ready_before_previous_poll_started=bool(previous and ready<=previous["enter_wall_s"] and a1>previous["exit_wall_s"]),
                    controller_poll_work_ms=1000*(ep["exit_wall_s"]-ep["enter_wall_s"]),ack_copy_ms=1000*(row["motor_copy_end_wall_s"]-row["motor_copy_begin_wall_s"]))
        rows.append(values)
    return rows

def main():
    d=read(ROOT/"design.json");rows=[]
    for s,a in d["live_order"]:
        path=ROOT/"cases"/(s+"-"+a);assert (path/"finished.txt").is_file()
        rows+=check_case(path)
    summary={}
    for policy in ("audit","eager"):
        scope=[r for r in rows if r["policy"]==policy];ack=[r for r in scope if r["acked"]]
        assert len(scope)==1020
        summary[policy]=dict(planned=len(scope),ack_copy_exact=len(ack),
           **{k:sum(bool(r[k]) for r in ack) for k in ("first_delivery_before_audit_done","poll_before_audit_done","poll_entirely_before_audit_done","motor_before_audit_done","hold_back_prior_poll_with_ready_RGB","ready_before_previous_poll_started")},
           held_back_and_late=sum(r["hold_back_prior_poll_with_ready_RGB"] and r["late"] for r in ack),
           **{k:compact([r[k] for r in ack]) for k in ("payload_ready_to_publish_ms","audit_ms","publish_bracket_ms","ack_copy_ms","publish_to_delivery_ms","controller_poll_work_ms")})
    (ROOT/"publication-qa.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False,default=lambda value: value.item())+"\n")
    print(summary)
if __name__=="__main__":main()
