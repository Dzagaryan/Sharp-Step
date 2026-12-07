"""Audit shared worlds, scenes, camera clocks and conditioning across newly collected cohorts."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from study_data import HERE,PREVIOUS,save_json
from data import read
from independent_checks import main as stream_checks
from development_inputs import roles
from coldstart import padded

def audit():
    sets={}
    for name in ("prospective-1","prospective-2","maneuvers","rare-returns"):
        rows=read(HERE/name/"routes.json")
        if name=="maneuvers":
            partition=roles()
            for group,pop in partition.items():
                sets["maneuvers/"+group]=[r for r in rows if r["family"] in pop]
        else:sets[name]=rows
    old=[r for p in (PREVIOUS/"routes.json",PREVIOUS/"reversal/routes.json",PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") for r in read(p)]
    for key in ("seed","scene"):
        seen=set(r[key] for r in old)
        for group,rows in sets.items():
            current=set(r[key] for r in rows)
            if seen & current:raise ValueError((key,group,seen & current))
            seen.update(current)
    for name in ("prospective-2","maneuvers"):stream_checks(name)
    checks=[]
    for group,rows in sets.items():
        name=group.split("/")[0]
        if name=="rare-returns":continue
        for r in rows[::6]:
            root=HERE/name;route=r["key"];rec=padded(r)
            with np.load(root/"coldstart"/(route+".npz")) as e,np.load(root/"dataset"/route/"features.npz") as f:
                for j in (0,7,8,47,83,149):
                    sample=rec.frame((j+.5)/30,True,True)
                    for k in ("s","c","gyro"):
                        expected=e[k][j] if j<8 else f[k][j-8]
                        np.testing.assert_array_equal(expected,sample[k][0])
                    checks.append(dict(cohort=group,route=route,frame=j))
    save_json(HERE/"diagnostics/cohort-independence.json",dict(disjoint_world_seeds=True,disjoint_scene_seeds=True,
              cohort_sizes={k:dict(families=len({r["family"] for r in rows}),registered_routes=len(rows)) for k,rows in sets.items()},
              raw_packet_replays=len(checks),checked=checks))
    print("disjoint worlds and scenes;",len(checks),"bitwise causal replays")
if __name__=="__main__":audit()
