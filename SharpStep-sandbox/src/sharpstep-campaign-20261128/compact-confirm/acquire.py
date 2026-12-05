"""Native Go2 acquisition with a deterministic, explicitly censored prefix on physical reset."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"control_gs"))
import motions
from render import write_json

ORIGINAL=motions.CORPUS/"motion/provenance/record_corpus.py"
DESIGN=HERE/"design.json"
CORES=("0,1","2,3","4,5","6,7","16,17","20,21")

def record(spec,lane):
    key=spec["clip_id"]
    target=HERE/"outcomes"/(key+".json")
    if target.exists():
        return
    design=motions.read(DESIGN)
    scratch=Path(f"/tmp/sharpstep-compact-20261128-{lane}")
    def attempt(where,recorder):
        try:
            path=motions.run_isaac(DESIGN,key,where,motions.ISAAC,recorder)
            return path,None
        except subprocess.CalledProcessError:
            log=(where/f"seed-{spec['seed']}.log").read_text(errors="replace")
            hits=re.findall(r"RuntimeError: Unexpected reset at simulator step (\d+)",log)
            if not hits:
                raise
            return None,int(hits[-1])
    raw,step=attempt(scratch,ORIGINAL)
    status="complete"
    if step is None:
        duration=5.
    else:
        again,repeated=attempt(scratch/"repeat",ORIGINAL)
        report=dict(first=step,repeat=repeated,repeat_completed=again is not None)
        write_json(HERE/"resets"/(key+".json"),report)
        if repeated!=step:
            raise RuntimeError(f"Unreproduced native reset {key}: {report}")
        stop=step-1
        duration=stop/design["control_hz"]-design["warmup_s"]
        if duration<(design["frame_ids"][0]+.5)/design["fps"]+.01:
            write_json(target,dict(clip=key,status="zero_observations",eligible_frames=[],reset=report))
            return
        folder=HERE/"prefix-recorders"
        folder.mkdir(exist_ok=True)
        recorder=folder/f"{key}.py"
        code=ORIGINAL.read_text()
        for old,new in (("for step in range(steps):",f"for step in range({stop}):"),
                        ("ticks = np.arange(warm, steps * decimation + 1)",f"ticks = np.arange(warm, {stop} * decimation + 1)")):
            assert code.count(old)==1
            code=code.replace(old,new)
        recorder.write_text(code)
        raw,unexpected=attempt(scratch/"prefix",recorder)
        if unexpected is not None:
            raise RuntimeError(f"Unexpected earlier reset in {key}: {unexpected}")
        status="native_reset_prefix"
    data,details=motions.replay_physics(raw/"trajectory.npz",motions.read(raw/"metadata.json"),0,0.,duration)
    centers=data["reference_s"]
    data["reference_s"]=centers[centers+.01<=data["time_s"][-1]+1e-12]
    eligible=[i for i in design["frame_ids"] if i<len(data["reference_s"])]
    assert eligible
    details.update(motions.base_meta(key,spec["seed"],spec["surface"],spec["profile"]))
    details.update(status=status,scene_seed=spec["scene_seed"],split=spec["split"],initial_pose=spec["initial_pose"],
                   command_waypoints=spec["command_waypoints"],trajectory_group_id=spec["trajectory_group_id"])
    motions.write_clip(HERE/"motion",data,details)
    write_json(target,dict(clip=key,status=status,eligible_frames=eligible,last_s=float(data["time_s"][-1]),
                           reset_step=step,motion_sha256=motions.sha(HERE/"motion"/(key+".npz"))))


def run_lane(job):
    specs,lane=job
    failed=[]
    (HERE/"logs").mkdir(exist_ok=True)
    for spec in specs[lane::len(CORES)]:
        key=spec["clip_id"]
        if (HERE/"outcomes"/(key+".json")).is_file():
            continue
        with (HERE/"logs"/(key+".log")).open("a") as stream:
            proc=subprocess.run(["taskset","-c",CORES[lane],sys.executable,"-u","-B",str(HERE/"acquire.py"),
                                 "one",key,str(lane)],stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode:
            failed.append(key)
        print(key,proc.returncode,flush=True)
    return failed


if __name__=="__main__":
    all_specs=motions.read(DESIGN)["clips"]
    if sys.argv[1]=="one":
        record(next(s for s in all_specs if s["clip_id"]==sys.argv[2]),int(sys.argv[3]))
    else:
        limit=int(sys.argv[1])
        assert limit in (90,300,810)
        if limit!=90:
            prev={300:90,810:300}[limit]
            decision=motions.read(HERE/f"look-{prev}.json")
            assert decision["decision"]=="continue" and decision["next"]==limit
        subprocess.run(["sha256sum","--quiet","-c","physics.sha256"],cwd=HERE,check=True)
        with ThreadPoolExecutor(len(CORES)) as pool:
            failed=sum(pool.map(run_lane,[(all_specs[:limit],i) for i in range(len(CORES))]),[])
        if failed:
            raise RuntimeError(f"Missing assigned native outcomes {failed}")
