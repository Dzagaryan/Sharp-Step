import argparse
from pathlib import Path
import json
import sys
import hashlib

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OP=HERE.parent
ST=OP.parents[1]
sys.path[:0]=[str(OP),str(ST/"restoration"),str(ST)]
from imaging import geometry, PHYS
from evaluate_feature_tracks import reference_tracks, follow_tracks
cv2.setNumThreads(1)


def read(p):return json.loads(p.read_text())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def gather(clip):
    name=clip["clip_id"]
    path=OP/"images"/name
    schedule=read(OP/"scores"/(name+".json"))
    _,_,all_p,all_r,_=geometry(PHYS,clip)
    sl=slice(48,60)
    p,r=all_p[sl],all_r[sl]
    bank={key:np.load(path/(key+".npy"),mmap_mode="r")[sl] for key in ("sharp","photon2","photon8","depth")}
    uv,det,depth0=reference_tracks(cv2.cvtColor(bank["sharp"][0],cv2.COLOR_RGB2GRAY),bank["depth"],p,r,max_depth=1.)
    def gray(rgb):return [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb]
    kinds={"sharp":gray(bank["sharp"]),"photon8":gray(bank["photon8"])}
    for mode in ("S","P"):
        used=[f["ms_"+mode] for f in schedule["source"][sl]]
        kinds[mode]=gray([bank["photon"+str(k)][i] for i,k in enumerate(used)])
    mask=follow_tracks(kinds["sharp"],uv,2.)[0][-1] if len(depth0) else np.zeros(0,bool)
    win=next(w for w in schedule["windows"] if w["first"]==48)
    assert det==win["detected"] and len(depth0)==win["visible"] and np.sum(mask)==win["eligible"]
    pixel=np.rint(uv[0]).astype(int)
    ids=[f"{x},{y}" for x,y in pixel]
    assert len(ids)==len(set(ids))
    points={name:float(z) for name,z in zip(ids,depth0)}
    metrics={}
    for method,seq in kinds.items():
        if not mask.any():
            metrics[method]={};continue
        alive,errs=follow_tracks(seq,uv,2.)
        vals=np.clip(np.nan_to_num(errs[-1]/2.,nan=2.),0,2)
        metrics[method]={name:float(e) for name,e,valid in zip(ids,vals,mask) if valid}
        np.testing.assert_allclose(np.mean(list(metrics[method].values())),win["methods"][method]["epe"],atol=1e-9)
    return {"initial":(sha(bank["sharp"][0]),sha(bank["depth"][0]),sha(p[0]),sha(r[0])),
            "detected":int(det),"visible":points,"metrics":metrics}


def main():
    groups={}
    for c in read(PHYS/"design.json")["clips"]:
        groups.setdefault(c["family"],{})[c["branch"]]=gather(c)
    result={}
    for name,branches in groups.items():
        assert len({v["initial"] for v in branches.values()})==1
        eligible={k:set(v["metrics"]["sharp"]) for k,v in branches.items()}
        visible={k:set(v["visible"]) for k,v in branches.items()}
        shared=sorted(set.intersection(*eligible.values()))
        from itertools import combinations
        pairs={a+"/"+b:len(eligible[a]&eligible[b]) for a,b in combinations(sorted(eligible),2)}
        for ident in set.intersection(*visible.values()):
            assert len({v["visible"][ident] for v in branches.values()})==1
        means={branch:{k:(float(np.mean([byid[ident] for ident in shared])) if shared else None)
                       for k,byid in v["metrics"].items()} for branch,v in branches.items()}
        result[name]={"initial_hashes":branches["keep"]["initial"],"initial_corners":branches["keep"]["detected"],
                      "eligible_by_branch":{k:len(v) for k,v in eligible.items()},
                      "visible_all_three":len(set.intersection(*visible.values())),"eligible_all_three":len(shared),
                      "eligible_any_branch":len(set.union(*eligible.values())),"intersections":pairs,
                      "common_pixel_ids":shared,"epe_common":means}
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(main(),indent=2)+"\n")
