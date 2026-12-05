"""Record the frozen CPU measures on the 8 technically complete members of the assigned 9."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE/"sensor_frontier")]
import timing as primary
import timing_family as extended


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",choices=("base","extended"),required=True)
    args=parser.parse_args()
    started=primary.utc()
    target=HERE if args.family=="base" else extended.HERE
    for p in (primary.SCOPE/"freeze.sha256",HERE/"registration.sha256",extended.HERE/"registration.sha256",HERE/"attrition.sha256"):
        primary.verify(p,primary.WORKSPACE)
    failures=primary.read(primary.SCOPE/"fork_recording_failures.json")
    failure=failures["218709"]
    assert failure["simulation_step"]==511 and len(set(failure["verified_log_sha256"]))==2
    plan=primary.read(primary.SCOPE/"fork_confirmation_design.json")
    allocated=plan["pairs"][:9]
    assert [x["seed"] for x in allocated]==primary.read(HERE/"protocol.json")["expected_seeds"]
    assert {p["seed"] for p in allocated if str(p["seed"]) in failures}=={218709}
    subset=[p for p in allocated if p["seed"]!=218709]
    assert len(subset)==8 and Counter(p["surface"] for p in subset)=={"wave":2,"flat":3,"uneven":3}
    assert set(os.sched_getaffinity(0))=={2,4,6}
    primary.cv2.setNumThreads(1); torch.set_num_threads(3); torch.set_num_interop_threads(1)
    train=primary.read(primary.DATASETS[0]/"manifest.json")
    train["clips"]=[c for c in train["clips"] if c["split"]=="train"]
    assert {c["seed"] for c in train["clips"]}=={7401,7411,7421}
    body_model=primary.fit(primary.load_rollouts(primary.DATASETS[0],primary.RUNS,train,primary.SPAN))
    net=primary.load_models([primary.CHECKPOINT],primary.TRAIN/"models","cpu")[0][primary.CHECKPOINT]
    physical=primary.MotionFields(primary.HEIGHT,primary.WIDTH,primary.EXPOSURE_S,primary.READOUT_S)
    coord=primary.row_batch([0],primary.HEIGHT,primary.HEIGHT,"cpu")
    scale=np.load(primary.LIB/"imu_scale.npy")
    records=primary.SCOPE/"fork_confirmation_recordings"
    arms=primary.ARMS if args.family=="base" else extended.ARMS
    prepared=[]; hashes=[]
    with torch.inference_mode():
        for pair in subset:
            dirs=list(records.glob(f"exposure-restoration-state-*-{pair['seed']}/data"))
            if len(dirs)!=1: raise ValueError(f"Missing assigned seed {pair['seed']}")
            hashes.append({n:primary.digest(dirs[0]/n) for n in ("trajectories.npz","metadata.json")})
            inputs=[]
            for row,body,configs,raw in primary.prepare(pair,dirs[0],body_model,scale):
                if args.family=="extended":
                    configs=extended.contexts(row,scale,body_model)
                inputs.append((row,body,configs,raw))
            prepared.append(inputs)
        ranks={a:[0]*len(arms) for a in arms}
        before=primary.cpu_snapshot(); snapshots=[]; seeds=[]
        for k,(pair,case) in enumerate(zip(subset,prepared,strict=True)):
            branches=[]
            for b,(row,body,configs,raw) in enumerate(case):
                if args.family=="base":
                    out=primary.timed_branch(k,b,row,body,configs,raw,body_model,physical,net,coord,ranks)
                else:
                    out=extended.run_branch(k,b,raw,row,body,body_model,configs,physical,net,coord,ranks)
                branches.append(out)
            seeds.append({"seed":pair["seed"],"terrain":pair["surface"],"inputs_sha256":hashes[k],"branches":branches})
            snapshots.append(primary.cpu_snapshot())
            print(args.family,"timed",pair["seed"],flush=True)
    n=len(subset)*2*2*12
    assert all(sum(c)==n for c in ranks.values())
    if args.family=="base":
        assert all(c==[n//4]*4 for c in ranks.values())
        overall,contrast,per=primary.summarize(seeds)
        result={"summary":overall,"p95_contrasts":contrast,"per_seed_statistics":per}
    else:
        # Retain the originally registered order. Losing one seed removes its observed order positions.
        assert all(max(c)-min(c)<=4 for c in ranks.values())
        per,overall,contrasts,critical=extended.summary(seeds)
        result={"summary":overall,"per_seed_p95_ready_ms":per,"paired_differences":contrasts,
                "simultaneous_multiplier":critical}
    result.update(scope=primary.read(target/"protocol.json")["scope"],started_utc=started,finished_utc=primary.utc(),
                  assigned_seed_count=9,completed_seed_count=8,excluded_seed=218709,exclusion=failure,
                  columns_ms=primary.COLUMNS,position_counts=ranks,unique_rgb_times_scored=n//2,
                  measured_frames_per_arm_including_repeat=n,seeds=seeds,
                  main_freeze_sha256=primary.digest(primary.SCOPE/"freeze.sha256"),
                  timing_registration_sha256=primary.digest(target/"registration.sha256"),
                  attrition_sha256=primary.digest(HERE/"attrition.sha256"),
                  host={"cpu":next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith("model name")),
                        "affinity":sorted(os.sched_getaffinity(0)),"threads":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),
                        "platform":platform.platform(),"torch":str(torch.__version__),"before_timing":before,"after_each_seed":snapshots})
    tmp=target/f".result.{os.getpid()}.json"
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    tmp.replace(target/"result.json")
    print(args.family,"complete",flush=True)


if __name__=="__main__":
    main()
