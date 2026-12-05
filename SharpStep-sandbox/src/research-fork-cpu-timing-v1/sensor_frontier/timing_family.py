"""Paired supplementary CPU timing with the same resources for all finite family members."""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import timing as primary
from control_state_motion import control_inputs,predict_control
from fork_quality import estimates
from hybrid_restoration import current_guidance
from model import row_batch
from sensor_replay import IMU_LAGS_MS

SPEC=primary.read(HERE/"protocol.json")
ARMS=SPEC["arms"]
MODES={"nominal":(primary.BASELINE,primary.BOTH),"absent":("imu","imu_command_joint_targets")}


def contexts(record, scale, body_model):
    imu=primary.SensorCondition(10,20).stream(record["time"],record["imu"],scale,np.random.default_rng(0))
    raw={k:v for k,v in record.items() if k!="stance_stream"}
    # Fork driver's nominal and absent pose arrays are reference values only for this pre-timing check.
    expected=estimates(raw,body_model)
    contexts={}
    for posture in ("nominal","absent"):
        v=record if posture=="nominal" else {
            k:value for k,value in raw.items() if k not in ("foot_position","force","joints","stance_stream")}
        for name,slot,wait,ref in (("S0",0,0,"S"),("S25",0,25,None),("C0",1,0,"C"),("D25",1,25,"D")):
            mode=MODES[posture][slot]
            with np.load(primary.LIB/f"10Hz_20ms-wait{wait}.npz") as z:
                weights=tuple(z[f"{mode}_{s}"] for s in ("mean","scale","intercept","weights"))
            x=control_inputs(v,imu,primary.SPAN,wait,only_mode=mode)
            full=predict_control(mode,x,weights)
            if ref is not None:
                np.testing.assert_allclose(full,expected[f"{ref}_{posture}"],atol=1e-7,rtol=1e-6)
            for i in range(len(v["center"])):
                y=control_inputs(v,imu,primary.SPAN,wait,slice(i,i+1),only_mode=mode)
                np.testing.assert_allclose(predict_control(mode,y,weights),full[i:i+1],atol=1e-7,rtol=1e-6)
            contexts[f"{name}_{posture}"]=(v,imu,wait,mode,weights)
    return contexts


@torch.inference_mode()
def process(raw,i,row,arm,body,body_model,policies,state,physical,net,coord):
    t0=perf_counter_ns()
    if arm=="B":
        pose=primary.body_pose(body,row["center"][i:i+1],row["ready"][i:i+1],row["lever"],body_model)[0]
        wait_ms=0.
    else:
        v,imu,budget,mode,weights=policies[arm]
        features=control_inputs(v,imu,primary.SPAN,budget,slice(i,i+1),only_mode=mode)
        pose=predict_control(mode,features,weights)[0]
        # The design always has all IMU history columns followed by the modeled waiting interval in seconds.
        wait_col=len(IMU_LAGS_MS)*(imu.signal.shape[1]+2)
        wait_ms=float(features[0][mode][0,wait_col])*1000
    t1=perf_counter_ns()
    frame=torch.as_tensor(raw[i]).permute(2,0,1)[None].float().div_(255)
    tensor=torch.as_tensor(pose,dtype=torch.float32)[None]
    image,fields=current_guidance(frame,tensor,physical,primary.CHECKPOINT)
    state.appendleft(image)
    images=list(state)+[state[-1]]*(3-len(state))
    stack=torch.cat(images,dim=1).contiguous(memory_format=torch.channels_last)
    t2=perf_counter_ns()
    out=net(stack,fields,coord)
    rgb=out.clamp(0,1).mul(255).round().to(torch.uint8)[0].permute(1,2,0).contiguous().numpy()
    t3=perf_counter_ns()
    return [(t1-t0)/1e6,(t2-t1)/1e6,(t3-t2)/1e6,(t3-t0)/1e6,wait_ms],rgb


def run_branch(k,b,raw,row,body,body_model,policies,physical,net,coord,ranks):
    output={}
    for p in range(2):
        states={a:deque(maxlen=3) for a in ARMS}
        for it in range(4):
            for a in ARMS:
                process(raw,it%2,row,a,body,body_model,policies,states[a],physical,net,coord)
        states={a:deque(maxlen=3) for a in ARMS}
        for it in range(2):
            for a in ARMS:
                process(raw,it,row,a,body,body_model,policies,states[a],physical,net,coord)
        values={a:[] for a in ARMS}
        ready=1000*row["ready"]
        finished={a:ready[2] for a in ARMS}
        for i in range(2,14):
            offset=(i-2+k+b)%len(ARMS)
            order=ARMS[offset:]+ARMS[:offset]
            if p: order.reverse()
            for rank,a in enumerate(order):
                t,image=process(raw,i,row,a,body,body_model,policies,states[a],physical,net,coord)
                assert image.shape==(primary.HEIGHT,primary.WIDTH,3) and image.dtype==np.uint8
                ranks[a][rank]+=1
                actual,wait=t[3:]
                start=max(ready[i]+wait,finished[a])
                finished[a]=start+actual
                latency=finished[a]-ready[i]
                t.extend([start-ready[i]-wait,latency,latency+1000*(primary.EXPOSURE_S+primary.READOUT_S)])
                values[a].append(t)
        for arm,items in values.items():
            backlog=0
            for j,(motion,geo,rgb,total,wait,queue,lat,optical) in enumerate(items):
                left=max(0.,backlog-1000/primary.FPS-wait) if j else 0.
                backlog=wait+total+left
                assert abs(queue-left)<1e-7 and abs(lat-backlog)<1e-7 and abs(optical-lat-30)<1e-7
                assert abs(total-motion-geo-rgb)<1e-7
            if arm!="B":
                _,imu,cap,_,_=policies[arm]
                exp=1000*(imu.wait_for_sample(row["ready"][2:],cap)-row["ready"][2:])
                np.testing.assert_allclose(exp,np.array(items)[:,4],atol=1e-8)
        output[str(p)]=values
    return {"sha256_rgb_at_centers":[hashlib.sha256(im.tobytes()).hexdigest() for im in raw],
            "reference_s":row["center"].tolist(),"ready_s":row["ready"].tolist(),"repeats":output}


def summary(seeds):
    per=[]; detailed=[]
    for s in seeds:
        x={a:np.concatenate([vals[a] for br in s["branches"] for vals in br["repeats"].values()]) for a in ARMS}
        quant={a:np.percentile(x[a],95,axis=0) for a in ARMS}
        per.append({a:float(quant[a][6]) for a in ARMS})
        detailed.append({a:{"p95_ms":dict(zip(primary.COLUMNS,quant[a],strict=True)),
                            "deadline_misses":int(sum(x[a][:,6]>1000/primary.FPS))} for a in ARMS})
    overall={a:{"mean_within_seed_p95_ms":{col:float(np.mean([d[a]["p95_ms"][col] for d in detailed]))
                                           for col in primary.COLUMNS},
                "deadline_misses":sum(d[a]["deadline_misses"] for d in detailed)} for a in ARMS}
    groups=[[i for i,s in enumerate(seeds) if s["terrain"]==t] for t in ("flat","wave","uneven")]
    rng=np.random.default_rng(21279)
    picks=np.concatenate([rng.choice(g,size=(9999,len(g)),replace=True) for g in groups],axis=1)
    refs=ARMS[1:]
    delta=np.array([[v[a]-v["B"] for a in refs] for v in per])
    mean=delta.mean(axis=0); draws=delta[picks].mean(axis=1)
    sd=draws.std(axis=0,ddof=1)
    critical=float(np.quantile((abs(draws-mean)/np.where(sd>0,sd,1)).max(axis=1),.95))
    paired={a:{"p95_ref_minus_B_ms":float(m),"simultaneous_95_interval_ms":[float(m-critical*s),float(m+critical*s)],
               "per_seed":delta[:,j].tolist()} for j,(a,m,s) in enumerate(zip(refs,mean,sd,strict=True))}
    return per,overall,paired,critical


def main():
    started=primary.utc()
    primary.verify(primary.SCOPE/"freeze.sha256",primary.WORKSPACE)
    primary.verify(primary.HERE/"registration.sha256",primary.WORKSPACE)
    primary.verify(HERE/"registration.sha256",primary.WORKSPACE)
    plan=primary.read(primary.SCOPE/"fork_confirmation_design.json")
    subset=plan["pairs"][:9]
    assert [p["seed"] for p in subset]==SPEC["seeds"] and set(os.sched_getaffinity(0))=={2,4,6}
    primary.cv2.setNumThreads(1); torch.set_num_threads(3); torch.set_num_interop_threads(1)
    train=primary.read(primary.DATASETS[0]/"manifest.json")
    train["clips"]=[c for c in train["clips"] if c["split"]=="train"]
    assert {c["seed"] for c in train["clips"]}=={7401,7411,7421}
    body_model=primary.fit(primary.load_rollouts(primary.DATASETS[0],primary.RUNS,train,primary.SPAN))
    net=primary.load_models([primary.CHECKPOINT],primary.TRAIN/"models","cpu")[0][primary.CHECKPOINT]
    physical=primary.MotionFields(primary.HEIGHT,primary.WIDTH,primary.EXPOSURE_S,primary.READOUT_S)
    coord=row_batch([0],primary.HEIGHT,primary.HEIGHT,"cpu")
    scale=np.load(primary.LIB/"imu_scale.npy")
    cases=[]; hashes=[]
    with torch.inference_mode():
        for pair in subset:
            dirs=list((primary.SCOPE/"fork_confirmation_recordings").glob(f"exposure-restoration-state-*-{pair['seed']}/data"))
            if len(dirs)!=1: raise ValueError("Assigned seed unavailable")
            folder=dirs[0]
            hashes.append({name:primary.digest(folder/name) for name in ("trajectories.npz","metadata.json")})
            cases.append([(row,body,contexts(row,scale,body_model),raw) for row,body,_,raw in primary.prepare(pair,folder,body_model,scale)])
        ranks={a:[0]*len(ARMS) for a in ARMS}
        before=primary.cpu_snapshot()
        seeds=[]; snapshots=[]
        for k,(pair,case) in enumerate(zip(subset,cases,strict=True)):
            branches=[]
            for b,(row,body,policies,raw) in enumerate(case):
                branches.append(run_branch(k,b,raw,row,body,body_model,policies,physical,net,coord,ranks))
            seeds.append({"seed":pair["seed"],"terrain":pair["surface"],"inputs_sha256":hashes[k],"branches":branches})
            snapshots.append(primary.cpu_snapshot())
            print("timed",pair["seed"],flush=True)
    assert all(r==[48]*len(ARMS) for r in ranks.values())
    per,overall,differences,critical=summary(seeds)
    result={"scope":SPEC["scope"],"started_utc":started,"finished_utc":primary.utc(),
            "host":{"cpu":next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                               if x.startswith('model name')),"cores":sorted(os.sched_getaffinity(0)),"threads":torch.get_num_threads(),
                    "before_timing":before,"after_each_seed":snapshots,"torch":str(torch.__version__)},
            "registration_sha256":primary.digest(HERE/"registration.sha256"),"primary_registration_sha256":primary.digest(primary.SCOPE/"freeze.sha256"),
            "columns_ms":primary.COLUMNS,"position_counts":ranks,"per_seed_p95_ready_ms":per,"summary":overall,
            "paired_differences":differences,"simultaneous_multiplier":critical,"seeds":seeds}
    tmp=HERE/f".result.{os.getpid()}.json"
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    tmp.replace(HERE/"result.json")
    print(json.dumps({a:overall[a]["mean_within_seed_p95_ms"]["ready_to_out"] for a in ARMS}),flush=True)


if __name__=="__main__":
    main()
