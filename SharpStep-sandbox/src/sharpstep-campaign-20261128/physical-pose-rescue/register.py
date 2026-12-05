"""Assign clock-only stereo windows prior to evaluating their images or pose outcomes."""
import hashlib,json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"physical-pose"))
from data import load,SLOTS
from octosense_replay import nearest


def main():
    routes={}
    for ride,step in (("calibration",.5),("holdout",4.0)):
        data,blocks,_=load(ride);lt=data["left_t"];rt=data["right_t"];t0=lt[0]
        exclusions=[]
        for b in blocks:
            ix=b.rgb_idx[0][SLOTS,1]
            for w in ix:exclusions.append([float(lt[w[0]]-.020),float(lt[w[-1]]+.020)])
            if ride=="holdout":
                exclusions.append([t0+b.start_s-.020,t0+b.start_s+16+.020])
        idx=np.arange(12)*10//3
        windows=[]
        for start in np.arange(.6,lt[-1]-t0-1.5,step):
            i=nearest(lt,t0+start)+1
            ids=i+idx
            a,b=float(lt[ids[0]]),float(lt[ids[-1]])
            if any(a<=right and b>=left for left,right in exclusions):continue
            r=int(nearest(rt,a))
            assert abs(a-rt[r])<.002 and (lt[ids][-1]-lt[ids][0])<.38
            assert not windows or windows[-1]["left_ids"][-1]<ids[0]
            full_old_interval=any(a>=t0+block.start_s and b<=t0+block.start_s+16 for block in blocks)
            windows.append(dict(id=len(windows),bin=min(7,int(8*start/(lt[-1]-t0))),start_nominal_s=float(start),
                                left_ids=ids.tolist(),right_id=r,left_s=lt[ids].tolist(),right_s=float(rt[r]),
                                within_previously_sampled_16s_block=bool(full_old_interval)))
        oldids=set(np.concatenate([b.rgb_idx[0][SLOTS,1].ravel() for b in blocks]))
        newids=[i for w in windows for i in w["left_ids"]]
        assert not oldids.intersection(newids) and len(newids)==len(set(newids))
        assert set(w["bin"] for w in windows)==set(range(8))
        routes[ride]=dict(grid_step_s=step,duration_s=float(lt[-1]-t0),count=len(windows),
                          entirely_new_source_frames=True,windows=windows)
    (HERE/"design.json").write_text(json.dumps(routes,indent=1)+"\n")


if __name__=="__main__":
    main()
