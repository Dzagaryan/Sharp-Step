from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/"twist-forecast"
sys.path.insert(0,str(ORIG))
s=importlib.util.spec_from_file_location("verified_source_forecast",ORIG/"evaluate.py")
base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
base.HERE=HERE

def cancelled(group,design):
    family=group["family"];root=HERE/"physical"
    spec=next(r for r in design["clips"] if r["family"]==family and r["branch"]=="cancel")
    mixed=next(r for r in design["clips"] if r["family"]==family and r["branch"]=="mixed")
    assert spec["packet"]==mixed["packet"]
    for part in ("physics/trajectory.npz","actor.npz"):
        with np.load(root/(family+"-base")/part) as a,np.load(root/(family+"-cancel")/part) as b:
            assert a.files==b.files
            assert all(np.array_equal(a[k],b[k]) for k in a.files),(family,part)
    log=json.loads((root/(family+"-cancel")/"wire.json").read_text())["events"]
    assert {e["kind"] for e in log}=={"issued","observer","motor"}
    for e in log:
        payload=bytes.fromhex(e["hex"]);assert hashlib.sha256(payload).hexdigest()==e["sha256"]
        assert json.loads(payload)==spec["packet"]
        assert e["sim_s"]<=group["apply"]-.02+1e-8
    return True

def ci(v):
    rng=np.random.default_rng(745001)
    ids=rng.integers(len(v),size=(12000,len(v)))
    return dict(mean=v.mean(0).tolist(),ci=np.quantile(v[ids].mean(1),[.025,.975],axis=0).tolist())

def main():
    torch.set_num_threads(1)
    d=json.loads((HERE/"design.json").read_text());groups=d["families"]
    source=[base.acquire(g,d) for g in groups]
    assert all(cancelled(g,d) for g in groups)
    x,y,prior,delta=map(np.stack,zip(*source));net,sc=base.load_sensor()
    estimate=base.estimate(x,prior,net,sc)
    assert np.max(abs(x[:,-1,-3:]-np.array([g["baseline"] for g in groups])))<1e-6
    with np.load(HERE/"response.npz") as f:
        w={k:f[k] for k in f}
    desc=base.state_descriptor(x);z=(desc-w["zm"])/w["zs"]
    common=estimate+w["cm"]+np.tensordot(z,w["cw"],axes=(1,0))
    slopes=w["bm"]+np.tensordot(z,w["bw"],axes=(1,0))
    targets=np.concatenate((y,y[:,:1]),axis=1)
    observed=np.concatenate((delta,delta[:,-1:]),axis=1)
    wrong=np.roll(np.roll(observed,1,axis=0),1,axis=1)
    def effects(d):
        return np.einsum("nbj,njhk->nbhk",d,slopes)
    command=effects(observed)
    methods=dict(state=estimate[:,None],analytic=prior[:,None],calibrated=common[:,None],
        conditioned=estimate[:,None]+command,linear=estimate[:,None]+np.einsum("nbj,jhk->nbhk",observed,w["bm"]),
        old_anchor=common[:,None]+command,irrelevant=estimate[:,None]+effects(wrong),opposite=estimate[:,None]+effects(-observed))
    err={k:base.errors(v,targets) for k,v in methods.items()}
    result={}
    for domain,mask in (("all",np.ones(len(groups),bool)),("nominal",np.array([g["split"]=="nominal" for g in groups])),
            ("shifted",np.array([g["split"]=="shifted" for g in groups]))):
        sec={}
        for name,ids in (("ordinary",range(8)),("axes",range(1,7)),("forward",(1,2)),("lateral",(3,4)),
                ("yaw",(5,6)),("mixed",(7,)),("veto",(8,)),("unchanged",(0,))):
            va={k:v[mask][:,ids].mean(1) for k,v in err.items()}
            pair={k:ci(v-va["conditioned"]) for k,v in va.items() if k!="conditioned"}
            sec[name]=dict(means={k:v.mean(0).tolist() for k,v in va.items()},gains=pair)
        a=err["state"][mask,7]-err["conditioned"][mask,7]
        b=err["state"][mask,8]-err["conditioned"][mask,8]
        sec["mixed_execution_probability"]={str(p):ci(p*a+(1-p)*b) for p in (0.,.25,.5,.75,.9,1.)}
        result[domain]=sec
    rep={}
    for key in d["repeats"]:
        for nm in ("actor.npz","physics/trajectory.npz"):
            with np.load(HERE/"physical"/key/nm) as a,np.load(HERE/"repeat"/key/nm) as b:
                rep[key+"/"+nm]=all(np.array_equal(a[k],b[k]) for k in a)
    assert all(rep.values())
    (HERE/"results.json").write_text(json.dumps(dict(columns=["translation_mm","rotation_deg","px_0.6","px_1","px_3","px_8"],
        horizons_ms=[20,55,100,160],n=len(groups),verified_cancelled=len(groups),repeat=rep,groups=result),indent=1)+"\n")
    np.savez(HERE/"predictions.npz",sensor_history=x,prior=prior,truth=targets,observed=observed,**methods)
if __name__=="__main__":
    main()
