"""Apply frozen motion heads to the same raw bytes and visual operator at every cutoff."""
import csv
import hashlib
import itertools
import pickle
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import t as student

from motion import (HERE, RUNS, TEST, NODES, PORTS, PHASES, TOL, cutoffs, features,
                    evaluate_head, load_heads, load_streams, packet, plan_features,
                    read, sensor, write)

TRAINING = RUNS/"trajectory-wiener-cnn-v1"
MAP = RUNS/"north-star-fast-turn-preview-map-transfer-dev-v1"
sys.path[:0] = [str(TRAINING),str(MAP)]
from calibrated import apply
from experiment import models, metrics
from measure import compare_geometry, relative
from operator_map import subposes
import torch

torch.set_num_threads(2)


def knots_error(pose, truth):
    dt = np.linalg.norm(pose[:,:3]-truth[:,:3],axis=1)*1000
    r = Rotation.from_rotvec(pose[:,3:]).inv()*Rotation.from_rotvec(truth[:,3:])
    angle = np.rad2deg(r.magnitude())
    return float(np.mean(dt**2)),float(np.mean(angle**2))


def dataframe(path, rows):
    with path.open("w",newline="") as f:
        dest = csv.DictWriter(f,fieldnames=list(rows[0]))
        dest.writeheader()
        dest.writerows(rows)


def timings():
    result = []
    specs = read(TEST/"design.json")["clips"]
    for fam in sorted({s["family"] for s in specs}):
        dirs = {s["branch"]:TEST/"physical"/s["clip_id"] for s in specs if s["family"]==fam}
        values = {b:load_streams(p/"physics/trajectory.npz",0) for b,p in dirs.items()}
        clip = dirs["keep"].name
        event = packet(dirs["keep"])["packet"]["apply_sim_s"]
        for profile,(stride,lag) in PORTS.items():
            for a,b in itertools.combinations(dirs,2):
                left,right=values[a],values[b]
                arriving = []
                for k,step,delay in (("imu",stride,lag),("joints",4,.020),("contacts_n",2,.005)):
                    diff = np.any(left[k][::step]!=right[k][::step],axis=1)
                    idx = np.flatnonzero(diff)
                    if idx.size:
                        arriving.append((left["time_s"][idx[0]*step]+delay,k))
                first,channel = min(arriving)
                for j,row in enumerate(read(TEST/"scores"/f"{clip}.json")["rows"]):
                    c = np.array([row["center"]])
                    for ph in PHASES:
                        cutoff = float(cutoffs(c,ph)[0])
                        result.append(dict(family=fam,profile=profile,pair=a+"/"+b,phase=ph,
                                           index=j+1, channel=channel, first_distinct_s=float(first),
                                           cutoff_s=cutoff,arrival_since_apply_ms=float((first-event)*1000),
                                           distinguishable=bool(first<=cutoff+TOL)))
    return result


def main():
    heads = load_heads()
    with np.load(RUNS/"north-star-preview-mechanism-v1/head-preview60.npz") as arch:
        old = dict(arch)
    with (TRAINING/"strength.pkl").open("rb") as f:
        calibration = pickle.load(f)["rapid"]
    net = models()["rapid"]
    oldref = {(r["clip"],r["frame"]):r["metrics"] for r in read(TRAINING/"noisy-calibrated.json")}
    oldfile = RUNS/"research-handoff-2026-11-28/timing-replay/gyro.csv"
    with oldfile.open() as f:
        gyros = {(r["clip"],int(r["frame"]),int(r["rate"]),int(r["lag_ms"])):r for r in csv.DictReader(f)}
    rows = []
    for spec in read(TEST/"design.json")["clips"]:
        clip,family = spec["clip_id"],spec["family"]
        directory = TEST/"physical"/clip
        data = load_streams(directory/"physics/trajectory.npz",0)
        obs = packet(directory)
        src = read(TEST/"scores"/f"{clip}.json")["rows"]
        centers = np.array([r["center"] for r in src])
        with np.load(directory/"shutter-poses.npz") as z, np.load(TEST/"images"/f"{clip}.npz") as bank:
            for profile,phase in heads:
                cut = cutoffs(centers,phase)
                if phase=="pre":
                    np.testing.assert_allclose(cut,[r["lock"] for r in src],rtol=0,atol=1e-12)
                base,command,gains = heads[profile,phase]
                ready = features(data,centers,cut,profile)
                baseline = sensor(ready,base,gains)
                x = plan_features(centers,cut,ready[2],obs)
                response = evaluate_head(x,command)
                delayed = dict(obs,sim_s=float(cut.max()+.001))
                late = baseline+evaluate_head(plan_features(centers,cut,ready[2],delayed),command)
                np.testing.assert_array_equal(late,baseline)
                pred = {"sensor":baseline,"plan":baseline+response,"late":late,"gyro":ready[1],
                        "plan_rotation":baseline+response*np.array([0,0,0,1,1,1]),
                        "plan_translation":baseline+response*np.array([1,1,1,0,0,0]),
                        "old_plan":baseline+((x/old["scale"])@old["weights"]).reshape(-1,5,6)}
                for j,row in enumerate(src):
                    frame, center = row["frame"],row["center"]
                    raw,sharp = bank[f"raw_{frame}_20"],bank[f"sharp_{frame}"]
                    gold = relative(z,20,frame)
                    times = z["times_ms20"][frame]-center
                    refs = oldref[clip,frame]
                    sensor_out = None
                    for mode,poses in pred.items():
                        pose = poses[j]
                        out = apply(net,calibration,raw,pose,True)
                        if mode=="sensor":sensor_out = out
                        if mode=="late":np.testing.assert_array_equal(out,sensor_out)
                        p,s = metrics(out,sharp)
                        sampled = subposes(pose,times)
                        w2 = compare_geometry(sampled,gold)["w2_mse"]
                        tm,am = knots_error(sampled,gold)
                        if mode=="gyro" and phase=="close":
                            hz,lag = (10,20) if profile=="slow" else (200,0)
                            archived = gyros[clip,frame,hz,lag]
                            np.testing.assert_allclose([p,w2],[float(archived["psnr"]),float(archived["w2_mse"])],
                                                       atol=1e-8,rtol=0)
                        rows.append(dict(family=family,clip=clip,frame=frame,index=j+1,
                                         profile=profile,phase=phase,mode=mode,cutoff_s=float(cut[j]),
                                         plan_received_s=obs["sim_s"],plan_apply_s=obs["packet"]["apply_sim_s"],
                                         psnr=p,ssim=s,w2_mse=w2,translation_mse_mm=tm,rotation_mse_deg=am,
                                         photon=refs["photon"][0],blind=refs["cal_blind"][0],
                                         raw_sha=hashlib.sha256(raw.tobytes()).hexdigest(),
                                         rgb_sha=hashlib.sha256(out.tobytes()).hexdigest()))
        print(clip,flush=True)
    assert len(rows)==54*4*7 and len({r["raw_sha"] for r in rows})<=54
    dataframe(HERE/"frames.csv",rows)
    clocks = timings()
    dataframe(HERE/"clocks.csv",clocks)
    write(HERE/"summary.json",aggregate(rows,clocks))


def describe(values):
    values=np.array(values,dtype=float)
    mean=float(values.mean())
    half=float(student.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return dict(mean=mean,lo=mean-half,hi=mean+half,positive_families=int((values>0).sum()))


def aggregate(rows,clocks):
    fields=["psnr","ssim","w2_mse","translation_mse_mm","rotation_mse_deg"]
    modes=["sensor","plan","gyro","old_plan","late","plan_rotation","plan_translation"]
    report={"family_count":len({r["family"] for r in rows}),"subsets":{},"clock_counts":{}}
    for subset in ("all",1,2):
        res={}
        delta={}
        for prof,ph in itertools.product(PORTS,PHASES):
            sel=[r for r in rows if r["profile"]==prof and r["phase"]==ph and (subset=="all" or r["index"]==subset)]
            families=sorted({r["family"] for r in sel})
            assert len(families)==9
            cell={}
            for metric in fields:
                fn = np.sqrt if "mse" in metric else np.asarray
                v={mode:fn(np.array([np.mean([r[metric] for r in sel if r["family"]==f and r["mode"]==mode])
                                            for f in families])) for mode in modes}
                if metric=="psnr":
                    for ref in ("photon","blind"):
                        v[ref]=np.array([np.mean([r[ref] for r in sel if r["family"]==f and r["mode"]=="sensor"]) for f in families])
                gain=(v["plan"]-v["sensor"])*(-1 if "mse" in metric else 1)
                delta[prof,ph,metric]=gain
                scale=(-1 if "mse" in metric else 1)
                cell[metric]={"means":{k:float(a.mean()) for k,a in v.items()},
                              "gains_over_sensor":{k:describe((a-v["sensor"])*scale) for k,a in v.items() if k!="sensor"},
                              "plan_over_each":{k:describe((v["plan"]-a)*scale) for k,a in v.items() if k!="plan"},
                              "plan_gain_by_family":dict(zip(families,gain.tolist()))}
            res[prof+"-"+ph]=cell
            for i in [1,2]:
                key=f"{prof}-{ph}-{i}"
                clock=[r for r in clocks if r["phase"]==ph and r["profile"]==prof and r["index"]==i]
                report["clock_counts"][key]=dict(eligible=len(clock),distinguishable=sum(r["distinguishable"] for r in clock))
        res["interactions"]={}
        for metric in fields:
            res["interactions"][metric]={**{f"close_minus_pre_{p}":describe(delta[p,"close",metric]-delta[p,"pre",metric]) for p in PORTS},
                **{f"fast_minus_slow_{ph}":describe(delta["fast",ph,metric]-delta["slow",ph,metric]) for ph in PHASES}}
        report["subsets"][str(subset)]=res
    return report


if __name__ == "__main__":
    main()
