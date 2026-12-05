"""Run archived frozen evaluators on the new assignment, after checking every native prefix."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from response import capture
import observations
import evaluate
import conditioned


def enrolled(phase):
    assert phase=="fresh"
    groups=defaultdict(dict)
    for spec in capture.motion.read(HERE/"design.json")["clips"]:
        groups[spec["family"]][spec["branch"]]=spec
    assert len(groups)==36
    for family,specs in groups.items():
        assert set(specs)==set(capture.BRANCHES)
        yield phase,HERE,family,specs


def raw(job):
    phase,source,family,specs=job
    data={}
    for branch,v in specs.items():
        dest=source/"physical"/v["clip_id"]
        while not (dest/"finished.txt").exists():
            time.sleep(.5)
        s=capture.motion.load_streams(dest/"physics/trajectory.npz",0)
        receipt=capture.motion.packet(dest)
        b=receipt["packet"]["apply_sim_s"]
        assert receipt["sim_s"]<=b-.04+1e-12
        keep=s["time_s"]<=b-.005+1e-12
        for k in ("imu","joints","contacts_n","camera_position_m","camera_orientation_wxyz"):
            if k in data:
                np.testing.assert_array_equal(s[k][keep],data[k])
            else:
                data[k]=s[k][keep]
    return observations.run(job)


def extra():
    design=capture.motion.read(HERE/"design.json")
    key=design["repeat"]
    while not (HERE/"repeat"/key/"finished.txt").exists():
        time.sleep(.5)
    a,b=[capture.motion.load_streams(HERE/t/key/"physics/trajectory.npz",0) for t in ("physical","repeat")]
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    data,_=evaluate.load("fresh")
    conditioned.enrich("fresh",data)
    frozen=capture.motion.read(HERE.parent/"selection.json")["-20_55"]
    response=capture.motion.read(HERE.parent/"conditional-weights.json")["-20_55"]
    meta={s["family"]:s for s in design["families"]}
    rows=[]
    for family,g in data.items():
        vals=[conditioned.predict(r,frozen["selected"],frozen["model"],response) for r in g[-20,55]]
        rows.append((meta[family]["range"],vals))
    report={}
    for scope in ("all","nominal","changed"):
        v=[r for label,r in rows if scope=="all" or scope==label]
        draw=np.random.default_rng(381529).integers(len(v),size=(20000,len(v)))
        report[scope]={}
        for ps in ((1/3,1/3,1/3),(.8,.1,.1),(.2,.4,.4)):
            a=np.array([np.average([r["sensor"]-r["learned"] for r in fam],axis=0,weights=ps) for fam in v])
            report[scope][str(ps)]=dict(absolute_gain=a.mean(0).tolist(),ci=np.quantile(a[draw].mean(1),[.025,.975],axis=0).T.tolist())
    capture.motion.write(HERE/"prior-sensitivity.json",dict(repeated_array_equal=list(a.keys()) if isinstance(a,dict) else list(b),
                                                           assigned=36, results=report))


if __name__=="__main__":
    capture.jobs=enrolled
    with ProcessPoolExecutor(5) as pool:
        for key in pool.map(raw,enrolled("fresh")):
            print("validated",key,flush=True)
    evaluate.main("fresh")
    conditioned.main("fresh")
    extra()
