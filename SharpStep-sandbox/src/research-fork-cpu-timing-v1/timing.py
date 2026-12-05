"""Supplementary CPU timing for a preassigned transfer subset. No quality scores are read or calculated."""
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
WORKSPACE = RUNS.parents[2]
SCOPE = RUNS / "research-scope-v1"
PREVIOUS = RUNS / "research-command-only-dev-v1"
sys.path[:0] = [str(SCOPE), str(PREVIOUS)]
from fork_quality import (BASELINE, BOTH, CHECKPOINT, CameraTrack, DATASETS, EXPOSURE_S, FPS, HEIGHT,
                          LIB, MotionFields, READOUT_S, SPAN, TRAIN, TargetScene, WIDTH, command_streams,
                          estimates, fit, load_models, load_rollouts, read, rgb_frames)
from run_pilot import A, B, body_pose, command_stream, control_inputs, predict_control, with_stance_stream
from model import row_batch
from sensor_replay import SensorCondition
from time_cpu import armed_weights, cpu_snapshot, one

C, D = "C_full_10Hz_20ms_wait0", "D_full_10Hz_20ms_wait25"
ARMS = (A, B, C, D)
COLUMNS = ("motion_estimator", "guidance_stack", "network_rgb_output", "compute_total", "packet_wait",
           "queue_wait", "ready_to_out", "first_row_open_to_out")


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(file, root):
    for line in Path(file).read_text().splitlines():
        expected, path = line.split("  ", 1)
        if digest(root / path) != expected:
            raise ValueError(f"Changed frozen input {path}")


def prepare(pair, folder, body_params, scale):
    metadata = read(folder/"metadata.json")
    surfaces={"flat":"flat mesh", "wave":"wave height field", "uneven":"random height field"}
    assert metadata["seed"] == pair["seed"] and metadata["surface"] == surfaces[pair["surface"]]
    canonical = read(next(RUNS.glob("exposure-restoration-state-flat-7401.*/data/metadata.json")))
    names = metadata["joint_names"]
    permutation = [names.index(name) for name in canonical["joint_names"]]
    assert len(set(permutation)) == len(names)
    first = np.ceil((pair["onset_s"] - 1e-8) * FPS) / FPS
    centers = first + np.arange(-2, 12) / FPS
    ready = centers + (EXPOSURE_S+READOUT_S)/2
    with np.load(folder/"trajectories.npz", allow_pickle=False) as data:
        times = data["time_s"]
        pos = data["camera_position_m"]
        before = times<pair["onset_s"]
        assert np.allclose(pos[0,before],pos[1,before],rtol=1e-5,atol=1e-5)
        prefix = pos[0,before]
        scene = TargetScene(prefix,[metadata["seed"],7123],"covered","cpu")
        scene.room[1,0] = float(prefix[-1,0]+.88)
        for i in range(2):
            track = CameraTrack(times,pos[i],data["camera_orientation_wxyz"][i])
            raw, _, _ = rgb_frames(track,scene,centers)
            row = {"time":times, "imu":data["imu"][i], "command":data["command"][i],
                   "foot_position":data["foot_position_b_m"][i], "force":data["contacts_n"][i],
                   "joint_target":data["joint_target_rad"][i][:,permutation],
                   "controller_dt":metadata["controller_dt_s"],"lever":np.asarray(metadata["camera_offset_m"]),
                   "center":centers,"ready":ready,**command_streams(data,i)}
            joints = row["joint_target_stream"]
            row["joint_target_stream"] = type(joints)(joints.signal[:,permutation],joints.measured_s,
                                                       joints.reported_s,joints.delivered_s)
            # Validate estimator equality against the frozen quality driver's pose outputs without reading scores.
            expected = estimates(row,body_params)
            row = with_stance_stream(row, {"rate_hz":100,"delay_ms":5})
            body = command_stream(row)
            imu = SensorCondition(10,20).stream(times,row["imu"],scale,np.random.default_rng(0))
            configs = {n:(imu,budget,armed_weights("10Hz_20ms",budget)) for n,budget in ((C,0),(D,25))}
            np.testing.assert_allclose(body_pose(body,centers,ready,row["lever"],body_params),
                                       expected["B"],atol=1e-7,rtol=1e-6)
            for arm, frozen in ((C,"C_nominal"),(D,"D_nominal")):
                stream,budget,parameters=configs[arm]
                for j in range(len(centers)):
                    inputs=control_inputs(row,stream,SPAN,budget,slice(j,j+1),only_mode=BOTH)
                    np.testing.assert_allclose(predict_control(BOTH,inputs,parameters)[0],expected[frozen][j],
                                               atol=1e-7,rtol=1e-6)
            yield row, body, configs, raw


def timed_branch(seed_order, branch, row, body, configs, raw, body_model, physical, net, row_coords, rank_counts):
    ready_ms = row["ready"]*1000
    branch_output = {}
    for repeat in range(2):
        states = {arm:deque(maxlen=3) for arm in ARMS}
        for warm in range(8):
            for arm in ARMS:
                one(raw[warm%2],warm%2,row,body,body_model,configs,arm,states[arm],physical,net,row_coords)
        states = {arm:deque(maxlen=3) for arm in ARMS}
        for j in (0,1):
            for arm in ARMS:
                one(raw[j],j,row,body,body_model,configs,arm,states[arm],physical,net,row_coords)
        rows_out = {arm:[] for arm in ARMS}
        finished = {arm:ready_ms[2] for arm in ARMS}
        for j in range(2,14):
            shift=(j-2+seed_order+branch)%4
            ordered=list(ARMS[shift:]+ARMS[:shift])
            if ((j-2)//4+seed_order+branch+repeat)%2: ordered.reverse()
            for rank,arm in enumerate(ordered):
                measurement,output=one(raw[j],j,row,body,body_model,configs,arm,states[arm],physical,net,row_coords)
                assert output.shape == (HEIGHT,WIDTH,3) and output.dtype==np.uint8
                rank_counts[arm][rank]+=1
                duration,wait=measurement[3:5]
                start=max(ready_ms[j]+wait,finished[arm])
                finished[arm]=start+duration
                latency=finished[arm]-ready_ms[j]
                measurement.extend([start-ready_ms[j]-wait,latency,latency+1000*(EXPOSURE_S+READOUT_S)])
                rows_out[arm].append(measurement)
        # A second replay consumes only scalar service, delivery and arrivals.
        for arm,seq in rows_out.items():
            backlog=0
            for j,values in enumerate(seq):
                motion,grid,net_ms,total,wait,queue,latency,optical=values
                assert abs(total-motion-grid-net_ms) < 1e-7
                if j:
                    backlog=max(0.,backlog-1000/FPS-wait)
                assert abs(backlog-queue)<1e-7
                backlog=total+wait+backlog
                assert abs(backlog-latency)<1e-7 and abs(optical-latency-30)<1e-7
            if arm in configs:
                stream,budget,_=configs[arm]
                expected=(stream.wait_for_sample(row["ready"][2:],budget)-row["ready"][2:])*1000
                np.testing.assert_allclose(expected,np.asarray(seq)[:,4],atol=1e-8)
        branch_output[str(repeat)]=rows_out
    return {"sha256_rgb_at_centers":[hashlib.sha256(img.tobytes()).hexdigest() for img in raw],
            "reference_s":row["center"].tolist(),"ready_s":row["ready"].tolist(),"repeats":branch_output}


def summarize(seeds):
    by_seed=[]
    for s in seeds:
        stats={}
        for arm in ARMS:
            a=np.concatenate([values[arm] for branch in s["branches"] for values in branch["repeats"].values()])
            stats[arm]={"p95_ms":np.percentile(a,95,axis=0).tolist(),"median_ms":np.median(a,axis=0).tolist(),
                        "deadline_misses":int(sum(a[:,6]>1000/FPS))}
        by_seed.append(stats)
    overall={arm:{**{metric:dict(zip(COLUMNS,np.mean([s[arm][metric] for s in by_seed],axis=0),strict=True))
                       for metric in ("p95_ms","median_ms")},
                  "deadline_misses":sum(s[arm]["deadline_misses"] for s in by_seed)} for arm in ARMS}
    groups=[[i for i,s in enumerate(seeds) if s["terrain"]==terrain] for terrain in ("flat","wave","uneven")]
    rng=np.random.default_rng(19583)
    picks=np.concatenate([rng.choice(g,size=(9999,len(g)),replace=True) for g in groups],axis=1)
    contrasts={}
    for ref in (C,D):
        delta=np.array([s[ref]["p95_ms"][6]-s[B]["p95_ms"][6] for s in by_seed])
        contrasts[ref]={"p95_ref_minus_B_ms":float(delta.mean()),
                        "descriptive_paired_95_interval_ms":np.percentile(delta[picks].mean(axis=1),[2.5,97.5]).tolist(),
                        "per_seed":delta.tolist()}
    return overall,contrasts,by_seed


def main():
    started=utc()
    verify(SCOPE/"freeze.sha256",WORKSPACE)
    verify(HERE/"registration.sha256",WORKSPACE)
    plan=read(SCOPE/"fork_confirmation_design.json")
    protocol=read(HERE/"protocol.json")
    subset=plan["pairs"][:9]
    assert [x["seed"] for x in subset]==protocol["expected_seeds"]
    assert set(Counter(x["surface"] for x in subset).values())=={3}
    assert set(os.sched_getaffinity(0))=={2,4,6}
    recordings=SCOPE/"fork_confirmation_recordings"
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    manifest=read(DATASETS[0]/"manifest.json")
    manifest["clips"]=[c for c in manifest["clips"] if c["split"]=="train"]
    assert {c["seed"] for c in manifest["clips"]}=={7401,7411,7421}
    body_model=fit(load_rollouts(DATASETS[0],RUNS,manifest,SPAN))
    net=load_models([CHECKPOINT],TRAIN/"models","cpu")[0][CHECKPOINT]
    phys=MotionFields(HEIGHT,WIDTH,EXPOSURE_S,READOUT_S)
    rows=row_batch([0],HEIGHT,HEIGHT,"cpu")
    scale=np.load(LIB/"imu_scale.npy")
    source,prepared=[],[]
    with torch.inference_mode():
        for pair in subset:
            dirs=list(recordings.glob(f"exposure-restoration-state-*-{pair['seed']}/data"))
            if len(dirs)!=1 or not (dirs[0]/"trajectories.npz").is_file():
                raise ValueError(f"Assigned seed missing {pair['seed']}")
            source.append({name:digest(dirs[0]/name) for name in ("trajectories.npz","metadata.json")})
            prepared.append(list(prepare(pair,dirs[0],body_model,scale)))
        rank={arm:[0]*4 for arm in ARMS}
        host_start=cpu_snapshot()
        host_snapshots=[]
        seeds=[]
        for k,pair in enumerate(subset):
            branches=[]
            for i,(row,body,configs,raw) in enumerate(prepared[k]):
                branches.append(timed_branch(k,i,row,body,configs,raw,body_model,phys,net,rows,rank))
            host_snapshots.append(cpu_snapshot())
            seeds.append({"seed":pair["seed"],"terrain":pair["surface"],"trace_sha256":source[k],"branches":branches})
            print("timed",pair["seed"],flush=True)
    assert all(c==[108]*4 for c in rank.values())
    overall,contrasts,per_seed=summarize(seeds)
    result={"scope":protocol["scope"],"started_utc":started,"finished_utc":utc(),
            "host":{"cpu":next(line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
                    "affinity":sorted(os.sched_getaffinity(0)),"platform":platform.platform(),"torch":str(torch.__version__),
                    "intraop":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),"before_timing":host_start,"after_each_seed":host_snapshots},
            "geometry":"frozen baseline PyTorch MotionFields","main_freeze_sha256":digest(SCOPE/"freeze.sha256"),
            "timing_registration_sha256":digest(HERE/"registration.sha256"),"columns_ms":COLUMNS,"counts_each_position":rank,
            "unique_rgb_times_scored":9*2*12,"measured_frames_per_arm_including_repeat":9*2*12*2,
            "summary":overall,"p95_contrasts":contrasts,"per_seed_statistics":per_seed,"seeds":seeds}
    temp=HERE/f".result.{os.getpid()}.json"
    temp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    temp.replace(HERE/"result.json")
    print(json.dumps(contrasts),flush=True)


if __name__=="__main__":
    main()
