from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
import select_models as sm

def load_complete(root,light,n):
    files=list(root.glob("*/"+str(light)+".json"))
    assert len(files)==n,(root,light,len(files))
    return sm.table(root,light)

def main():
    specs=sm.read(HERE/"design.json")["clips"]
    manifest=sm.read(HERE/"methods.json")
    ids=[s["clip_id"] for s in specs]
    windows={i:sm.read(HERE/"images"/i/"complete.json")["windows"] for i in ids}
    anchors=0
    for i,group in windows.items():
        for start in group:
            with np.load(HERE/"images"/i/f"{start}.npz") as z:
                anchors+=int(z["n_all"])
    top=dict(assignments=len(ids),available=sum(bool(w) for w in windows.values()),windows=sum(map(len,windows.values())),
             anchors=anchors,availability=windows,full={},external={})
    classical=HERE/"development/confirmation"
    for light in (50,200,1000):
        used,base=load_complete(classical,light,90)
        assert used==[k for k in ids if windows[k]]
        extids,extra=load_complete(HERE.parent/"variance-bm3d/confirmation",light,30)
        assert extids==[k for k in ids[:30] if windows[k]]
        sel=manifest["selection"][str(light)]["chosen"]
        methods=sm.families(base)
        top["full"][light]={"classical_rgb":{name:sm.compare(base[manifest["classical_rgb"]],b)
            for name,b in methods.items() if name!="all_classical"},"seeds":{}}
        top["external"][light]={}
        for seed in (841135,841136):
            checks,nets=load_complete(NET/"evaluation/confirmation"/str(seed),light,90)
            assert checks==used
            out={};external={}
            for name,m in sel.items():
                ms,mode,tr=m.split("-")
                v=nets[m]
                comparisons={g:sm.compare(v,b) for g,b in methods.items()}
                comparisons["spatial_network_equal"]=sm.compare(v,{"rgb":nets[f"{ms}-rgb-{tr}"]})
                ablations={a:sm.compare(nets[f"{ms}-{a}-{tr}"],{"comparator":nets[f"{ms}-{b}-{tr}"]})
                           for a,b in (("video","rgb"),("motion","video"),("task","motion"))}
                out[name]=dict(arm=m,value=sm.describe(v),comparisons=comparisons,ablations=ablations)
                loc=[used.index(i) for i in extids]
                all_comp={k:q[loc] for k,q in base.items()}|extra
                external[name]=dict(method=m,n=len(loc),vs_bm3d=sm.compare(v[loc],extra),
                    vs_all=sm.compare(v[loc],all_comp),vs_spatial=sm.compare(v[loc],
                    {"rgb":nets[f"{ms}-rgb-{tr}"][loc]}))
            top["full"][light]["seeds"][seed]=dict(chosen=out,values={m:sm.describe(v) for m,v in (base|nets).items()})
            top["external"][light][seed]=dict(comparisons=external,external_values={m:sm.describe(v) for m,v in extra.items()})
    (HERE/"results.json").write_text(json.dumps(top,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
