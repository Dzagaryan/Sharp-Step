"""Verify each real actor/camera stream with the published scorer and the live filter evidence."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
spec=importlib.util.spec_from_file_location("early_readout_score",RUNS/"north-star-early-phase-live-v1/score.py")
early=importlib.util.module_from_spec(spec)
spec.loader.exec_module(early)
phase=early.phase
read=phase.read
D=read(ROOT/"design.json")
SPECS={c["clip_id"]:c for c in D["clips"]}
phase.ROOT=ROOT
early.ROOT=ROOT
early.D=phase.D=D
phase.SPECS=SPECS
phase.ARM=D["arms"]
BENCH=RUNS/"north-star-readout-bench-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_dir(row):
    return ROOT/"cases"/"-".join(row)


def quant(values):
    x=np.array([np.inf if v is None else float(v) for v in values])
    return {f"p{q}":(v if np.isfinite(v:=float(np.percentile(x,q,method="inverted_cdf"))) else None) for q in [50,95]}


def score_case(row):
    case=case_dir(row)
    v=read(case/"filter-evidence.json")
    exact=row[2].endswith("x")
    assert v["implementation"]==("columns_exact" if exact else "published")
    assert v["function"]==("optimized.filter_rgb_exact" if exact else "photon_restore.filter_rgb")
    assert v["filter_thread"]==dict(affinity=[10],cv_threads=1,rounding=0,light=1000,shape=[216,384,3])
    assert v["controller_cpu"]==[8,9] and v["shared_lib_sha"]==digest(BENCH/"filter.so")
    assert v["filter_source_sha"]==digest(BENCH/"optimized.py" if exact else RUNS.parent/"control_gs/photon_restore.py")
    s=phase.score_case(row,ROOT)
    assert v["calls"]==list(map(list,enumerate(s["exposures_ms"])))
    with np.load(case/"vision/exposure-clock.npz") as c,np.load(case/"wall-clock.npz") as w:
        complete=c["capture_complete_native_s"]
        stamps=w["observed_host_monotonic_s"][np.searchsorted(w["native_time_s"],complete-1e-9)]
        pub=(c["published_host_s"]-stamps)*1000
        rest=(c["enhanced_ready_host_s"]-c["raw_ready_host_s"])*1000
        assert np.all(pub >= rest) and np.all(rest > 0)
        s["extra_measurements"]={"restore_ms":rest.tolist(),"completion_to_publish_ms":pub.tolist()}
    s["instrument"]=dict(implementation=v["implementation"],n_calls=len(v["calls"]),filter_thread=v["filter_thread"],binary_sha=v["shared_lib_sha"])
    return s


def paired_prefix(case_a,case_b,require_same_inputs):
    with np.load(case_a/"actual-actions.npz") as a,np.load(case_b/"actual-actions.npz") as b:
        np.testing.assert_array_equal(a["applied_s"],b["applied_s"])
        t=a["applied_s"]
        diff=np.flatnonzero(np.any(a["command_body_3"]!=b["command_body_3"],axis=1))
        stop=float(t[int(diff[0])]) if len(diff) else None
        pmask=np.full(t.shape,True) if stop is None else t<stop-1e-8
        for k in ["raw_actor_12","processed_joint_targets_12","command_body_3"]:
            np.testing.assert_array_equal(a[k][pmask],b[k][pmask])
    with np.load(case_a/"physics/trajectory.npz") as a,np.load(case_b/"physics/trajectory.npz") as b:
        t=a["time_s"]
        pmask=np.full(t.shape,True) if stop is None else t<stop-1e-8
        for k in ["camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"]:
            np.testing.assert_array_equal(a[k][0,pmask],b[k][0,pmask])
    ca,cb=(read(p/"vision/camera.json") for p in (case_a,case_b))
    da,db=(read(p/"controller.json") for p in (case_a,case_b))
    assert da["signal_s"]==db["signal_s"]
    scene_same=ca["material"]==cb["material"]
    ids=[];choices=0
    for i,(x,y) in enumerate(zip(ca["frames"],cb["frames"],strict=True)):
        if stop is not None and max(x["close_s"],y["close_s"])>=stop-1e-9:continue
        if not scene_same and max(x["close_s"],y["close_s"])>=da["signal_s"]-1e-9:continue
        if require_same_inputs:
            assert x["exposure_ms"]==y["exposure_ms"],(i,case_a,case_b)
            assert ca["preparations"][str(i)]["candidate"]==cb["preparations"][str(i)]["candidate"]
            choices+=1
        if x["exposure_ms"]!=y["exposure_ms"]:continue
        for field in ["raw_sha","enhanced_sha","clean_sha","decision"]:
            assert x[field]==y[field],(i,field,case_a,case_b)
        ids.append(i)
    return dict(last_identical_state_before_motor_decision_s=stop,identical_motor_rows=(174 if stop is None else int(round(stop*50))),identical_physics_samples=int(np.sum(pmask)),
                comparable_full_images=len(ids),matching_pre_programs=choices)


def summarize(result_dir):
    clocks=early.clocks()
    rows={tuple(r):read(result_dir/"scores"/("-".join(r)+".json")) for r in D["order"]}
    assert len(rows)==16
    for r in rows.values():
        r["budget"]=phase.paired_budget(r,clocks)
    groups={}
    comparisons={}
    prefix={}
    for arm in D["arms"]:
        subset=[s for row,s in rows.items() if row[2]==arm]
        groups[arm]=phase.aggregate_arm(subset)
        for kind in ["stop","go","all"]:
            chosen=[s for s in subset if kind=="all" or s["kind"]==kind]
            v=groups[arm][kind]
            for k in ["restore_ms","completion_to_publish_ms"]:
                values=[x for s in chosen for x in s["extra_measurements"][k]]
                v[k]=quant(values)
                if k=="completion_to_publish_ms":v["within_6ms"]=sum(x<=6 for x in values)
            v["common_ms"]=quant([x for s in chosen for x in s["measurements"]["common"]])
    for route,branch in D["assignments"]:
        pool=[r for r in rows if r[0]==route]
        for a,b in itertools.combinations(pool,2):
            require=a[2].rstrip("x")==b[2].rstrip("x")
            key="|".join(["-".join(a),"-".join(b)])
            prefix[key]=paired_prefix(case_dir(a),case_dir(b),require)
        for arm,kind in itertools.product(["Sm6","Pm6"],["stop","go"]):
            key=f"{route}/{arm}/{kind}"
            x,y=(rows[route,branch,name,kind] for name in [arm,arm+"x"])
            slot=early.matched_slots(y,x)
            keep=["brake","budget","quality","fallback","false_ids","actor_writes","assigned","acks"]
            a={k:x[k] for k in keep};b={k:y[k] for k in keep}
            a.update({k:quant(v) for k,v in x["extra_measurements"].items()},common_ms=quant(x["measurements"]["common"]))
            b.update({k:quant(v) for k,v in y["extra_measurements"].items()},common_ms=quant(y["measurements"]["common"]))
            comparisons[key]=dict(published=a,columns_exact=b,paired_slots=slot)
    assert len(prefix)==56
    out=dict(groups=groups,compared_routes=comparisons,prefix=prefix,
           counts=dict(live=len(rows),frames=sum(r["assigned"] for r in rows.values()),calls=sum(r["instrument"]["n_calls"] for r in rows.values()),
                       delivered=sum(r["acks"] for r in rows.values()),actors=sum(r["actor_writes"] for r in rows.values()),
                       doses_exact=sum(r["budget"]["exact_twin"] for r in rows.values()),calibrators=len(clocks),
                       frame_outputs_recomputed=sum(r["assigned"] for r in rows.values()),pairs=len(prefix),
                       registered_photon_probes=sum(len(r["probes"]) for r in rows.values())))
    phase.save(result_dir/"results.json",out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["cases","summary"])
    parser.add_argument("--follow",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    out=args.out.resolve();(out/"scores").mkdir(exist_ok=True,parents=True)
    if args.stage=="summary":
        summarize(out);return
    for row in D["order"]:
        case=case_dir(row)
        if args.follow:
            while not (case/"finished.txt").is_file() and not (case/"failed.txt").is_file():time.sleep(2)
        assert (case/"finished.txt").is_file(),row
        phase.save(out/"scores"/("-".join(row)+".json"),score_case(row))


if __name__=="__main__":main()
