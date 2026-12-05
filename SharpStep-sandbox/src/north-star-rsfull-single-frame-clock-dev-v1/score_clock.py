"""Индивидуальные физические сроки; шкала пикселей сохраняет прежнюю оптику."""
import hashlib
import json
from pathlib import Path

import numpy as np
from common_clock import ROOT,read,src,probes,schedule


def equal_array_set(a,b):
    with np.load(a) as x,np.load(b) as y:
        assert x.files==y.files
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])


def clone_check(rid):
    a=src(rid);b=ROOT/"cases"/f"{rid}-clone"
    for fname in ("actors.npz","physics/trajectory.npz","physical-target.npz","vision/frames.npz","vision/motor-rgb.npz"):
        equal_array_set(a/fname,b/fname)
    np.testing.assert_array_equal(np.load(a/"vision/adc14.npy",mmap_mode="r"),np.load(b/"vision/adc14.npy",mmap_mode="r"))
    first,second=[read(p/"events.json") for p in (a,b)]
    keys=["selected","released","risk","trigger","active","features","ordinary","yaw"]
    for v,w in zip(first["acts"],second["acts"],strict=True):assert all(v[k]==w[k] for k in keys)
    for x,y in zip(first["frames"],second["frames"],strict=True):assert x["linear_sha"]==y["linear_sha"]
    return dict(all_physics_samples=497,all_12d_acts=124,all_reproduced_rgb=72,all_received_rgb=sum(x["selected"] is not None for x in first["acts"]))


def condition(rid,arm,f,k0,ref,branch,d):
    rdir=ROOT/"cases"/f"{rid}-clone";zdir=ROOT/"cases"/f"{rid}-{arm}"
    er,ez=[read(p/"events.json") for p in (rdir,zdir)]
    with np.load(rdir/"physics/trajectory.npz") as a,np.load(zdir/"physics/trajectory.npz") as b:
        np.testing.assert_array_equal(a["time_s"],b["time_s"])
        prefix=a["time_s"]<=k0/50+1e-9
        for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
            np.testing.assert_array_equal(a[k][0,prefix],b[k][0,prefix])
    equal_array_set(rdir/"physical-target.npz",zdir/"physical-target.npz")
    c=(f+.5)/30;cx=d["cx_px"];focal=d["wide_fx_px"];u0=cx+focal*d["angular_reference_tangent"]
    with np.load(rdir/"actors.npz") as a,np.load(zdir/"actors.npz") as b:
        mask=(a["time_s"]>=c-1e-9)&(a["time_s"]<=c+.3+1e-9);ticks=np.flatnonzero(mask)
        motors={}
        for k in ("body_request","raw_actor","joint_target"):
            np.testing.assert_array_equal(a[k][:k0],b[k][:k0])
            change=np.linalg.norm(a[k][mask]-b[k][mask],axis=1)
            motors[k]=dict(changed_ticks=ticks[change!=0].tolist(),max_l2=float(change.max()))
    for i in range(f+1):assert er["frames"][i]["linear_sha"]==ez["frames"][i]["linear_sha"]
    for x,y in zip(er["acts"][:k0],ez["acts"][:k0],strict=True):
        assert x["selected"]==y["selected"] and x["features"]==y["features"] and x["yaw"]==y["yaw"]
    with np.load(rdir/"vision/frames.npz") as a,np.load(zdir/"vision/frames.npz") as b:
        for k in ("raw","enhanced"):np.testing.assert_array_equal(a[k][:f+1],b[k][:f+1])
    fr=branch["frames"][f];sel=next((a for a in ez["acts"] if a["selected"]==f),None)
    due=next((a["tick"] for a in ez["acts"] if f in a["released"]),None)
    expected=k0+int(arm[-1]) if arm[-1] in "12" else None if arm.endswith("X") else k0
    assert due==expected
    superseded=due is not None and sel is None
    if superseded:
        assert any(a["selected"] is not None and a["selected"]>f for a in ez["acts"][:due+1])
    support=[];lost=[];gained=[];series=[]
    for j,(x,y) in enumerate(zip(ref["frames"][f:f+10],branch["frames"][f:f+10],strict=True)):
        ax,ay=x["truth_area"],y["truth_area"]
        if ax>=25 and ay<25:lost.append(f+j)
        if ay>=25 and ax<25:gained.append(f+j)
        row=dict(i=f+j,reference_x=x["truth_x"],x=y["truth_x"],reference_area=ax,area=ay)
        if min(ax,ay)>=25:
            dr=(y["truth_x"]-x["truth_x"])*1.25
            dw=(abs(y["truth_x"]-u0)-abs(x["truth_x"]-u0))*1.25
            row.update(trajectory_delta_original_px=dr,absolute_tracking_worsening_original_px=dw)
            support.append((dr,dw))
        series.append(row)
    n=len(support)
    pair_peak=max([abs(x) for x,_ in support],default=None)
    worse=max([x for _,x in support],default=None)
    better=max([-x for _,x in support],default=None)
    source_valid=fr["truth_area"]>=25 and fr["detected_x"] is not None and abs(fr["detected_x"]-fr["truth_x"])<=16
    waited=[max(0.,1000*(max(ez["frames"][q]["ready_host"] for q in a["released"])-a["poll_host"])) for a in ez["acts"] if a["released"]]
    return dict(arm=arm,frame=f,nominal_motor_tick=k0,due_tick=due,applied_tick=None if sel is None else sel["tick"],
         native_age_ms=None if sel is None else 1000*(sel["sim"]-c), observed_host_age_ms=fr["observed_ms"],source_correct=bool(source_valid),
         at_use_correct=fr["at_use_correct"],superseded=superseded,withheld=due is None,
         actual_actuator_yaw=None if sel is None else sel["yaw"],source_risk=None if sel is None else sel["risk"],
         n_joint_visible=n,lost_centers=lost,gained_centers=gained,peak_trajectory_delta_px=pair_peak,
         max_absolute_tracking_worsening_px=worse,max_absolute_tracking_improvement_px=better,
         traj_label="unknown" if n!=10 else "out" if pair_peak>4. else "within",
         harm_label="unknown" if n!=10 else "harmful" if worse>4. else "within",
         motors=motors,triggers=branch["triggers"],wait_p95_ms=float(np.quantile([(a.get("ready_after",a["poll_host"])-a["poll_host"])*1000 for a in ez["acts"]],.95)),
         max_released_packet_after_poll_ms=max(waited,default=0.),n_motor_polls_waiting_for_finished_packet=sum(v>0 for v in waited),
         centers=series)


def bounds(cells,key,unsafe):
    o=cells["omit"]
    if not cells["base"]["source_correct"] or o["n_joint_visible"]!=10 or o[key]!=unsafe:
        return dict(type="unidentified",reason="baseline_or_omission_did_not_establish_necessity")
    seq=[cells[k] for k in ("base","lag1","lag2")]
    if any(r[key]=="unknown" for r in seq):return dict(type="unidentified",reason="partial_common_visibility")
    direct=[r for r in seq if r["applied_tick"] is not None and r["source_correct"]]
    got_bad=False;good=None
    for r in direct:
        if r[key]==unsafe:got_bad=True
        elif got_bad:return dict(type="unidentified",reason="nonmonotone_doses")
    for r in seq:
        if r["applied_tick"] is not None and r["source_correct"] and r[key]!=unsafe:good=r
        elif r[key]==unsafe and good is not None:
            if r["applied_tick"] is None and not r["superseded"]:continue
            return dict(type="direct" if r["applied_tick"] is not None else "arbitration",lower_native_age_ms=good["native_age_ms"],
                upper_native_age_ms=1000*(r["due_tick"]/50-(r["frame"]+.5)/30),lower_tick=good["applied_tick"],
                upper_tick=r["due_tick"],upper_actually_applied=r["applied_tick"] is not None)
    return dict(type="unidentified",reason="no_adjacent_supported_bracket")


def main():
    d=read(ROOT/"design.json");out={}
    for state in d["clips"]:
        rid=state["clip_id"];events,e,u=probes(rid,d);ref=read(ROOT/"scores"/f"{rid}-clone.json");branches={}
        for name,f,tag in (("event",e,"e"),("uniform",u,"u")):
            if f is None:
                branches[name]=None;continue
            k0=next((a["tick"] for a in events["acts"] if a["selected"]==f),None)
            if k0 is None:
                branches[name]=dict(frame=f,nominally_unreceived=True);continue
            cs={};variants=[("base","clone"),("lag1",tag+"1"),("lag2",tag+"2"),("omit",tag+"X")]
            if name=="event":variants.append(("positive","pc"))
            for label,arm in variants:
                z=read(ROOT/"scores"/f"{rid}-{arm}.json")
                cs[label]=condition(rid,arm,f,k0,ref,z,d)
            with np.load(src(rid)/"wall-clock.npz") as clock:
                host_center=float(np.interp((f+.5)/30,clock["time_s"],clock["host_s"]))
            source_age=1000*(events["acts"][k0]["applied_host"]-host_center)
            branches[name]=dict(frame=f,nominally_unreceived=False,natural_host_age_ms=source_age,conditions=cs,
                functional_deadline=bounds(cs,"harm_label","harmful"),trajectory_deadline=bounds(cs,"traj_label","out"))
        rows=ref["frames"][:60]
        fresh={x["i"] for x in rows if x["correct"] and x["at_use_correct"]}
        direct={x["frame"] for x in branches.values() if x is not None and not x.get("nominally_unreceived",False)
                and x["functional_deadline"]["type"]=="direct"}&fresh
        practical={x["frame"] for x in branches.values() if x is not None and not x.get("nominally_unreceived",False)
                and x["functional_deadline"]["type"] in ("direct","arbitration")}&fresh
        out[rid]=dict(clone=clone_check(rid),cohort=state["cohort"],branches=branches,
            full_flow=dict(planned=len(rows),acknowledged=sum(x["motor_tick"] is not None for x in rows),fresh_source_and_use=len(fresh),
                       confirmed_direct_frames=sorted(direct),confirmed_including_arbiter_frames=sorted(practical),
                       bound_direct_count=[len(direct),len(fresh)],bound_including_arbiter_count=[len(practical),len(fresh)]))
    return out


if __name__=="__main__":print(json.dumps(main(),indent=2,sort_keys=True,allow_nan=False))
