from pathlib import Path
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"temporal-network"))
from select_models import table,compare,describe

def main():
    specs=json.loads((HERE/"design.json").read_text())["clips"]
    units=[s["clip_id"] for s in specs]
    coverage={}
    for key in units:
        src=HERE/"images"/key
        manifest=json.loads((src/"complete.json").read_text())
        pts=[]
        for w in manifest["windows"]:
            with np.load(src/f"{w}.npz") as z:
                pts.append(int(z["n_all"]))
        coverage[key]=pts
    result=dict(assigned=len(units),windows=sum(map(len,coverage.values())),anchors=sum(sum(v) for v in coverage.values()),
        exceptions={k:v for k,v in coverage.items() if len(v)!=2},lights={})
    settings=json.loads((HERE/"methods.json").read_text())["selection"]
    for l in (50,200,1000):
        used,base=table(HERE/"development/confirmation",l)
        ids,net=table(HERE/"evaluation",l)
        ext,bm=table(HERE/"external/confirmation",l)
        assert used==ids==[k for k in units if coverage[k]] and ext==[k for k in units[:30] if coverage[k]]
        idx=[ids.index(k) for k in ext]
        out={}
        for name,k in settings[str(l)]["chosen"].items():
            ms,mode,tr=k.split("-")
            candidate=net[k]
            all_ext={m:v[idx] for m,v in base.items()}|bm
            out[name]=dict(method=k,value=describe(candidate),vs_classical=compare(candidate,base),
                vs_bm3d_and_classical=compare(candidate[idx],all_ext),
                vs_spatial=compare(candidate,{"spatial":net[f"{ms}-rgb-{tr}"]}),
                temporal=compare(net[f"{ms}-video-{tr}"],{"spatial":net[f"{ms}-rgb-{tr}"]}),
                gyro=compare(net[f"{ms}-motion-{tr}"],{"video":net[f"{ms}-video-{tr}"]}),
                matching=compare(net[f"{ms}-task-{tr}"],{"motion":net[f"{ms}-motion-{tr}"]}))
        result["lights"][l]=dict(chosen=out,means={k:describe(v) for k,v in (base|net).items()},
            ext_means={k:describe(v) for k,v in bm.items()})
    (HERE/"results.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")

if __name__=="__main__":
    main()
