"""Fix comparisons, parameter hashes, examples and gates using validation alone."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from envrun import ROOT,OLD
from fit_study import where,method,build_model,SEEDS,config
from bank import Bank
from data import dump,read

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def ck(arch,arm):return arch+"-"+arm
def grid(selected):
    primary={arm:ck(arch,arm) for arm,arch in selected.items()}
    models=set(primary.values())
    for arm,arch in selected.items():
        for other in "ABCD":models.add(ck(arch,other))
    for arch,arms in (("trust","CD"),("temporal","ABD"),("nominal","CD"),
                      ("inverse","AB"),("consistency","AB"),("no_delta","D")):
        models.update(ck(arch,arm) for arm in arms)
    models.update(("oracle-B","inverse_oracle-B","consistency_oracle-B"))
    return primary,sorted(models)

@torch.inference_mode()
def mean_gate(arch,seed,val):
    model=build_model(arch).cuda().eval()
    model.load_state_dict(torch.load(where(arch,"D",seed)/"best.pt",map_location="cpu",weights_only=True))
    values=[]
    def capture(mod,inp,out):values.append(out.sigmoid().cpu())
    hook=model.gate.register_forward_hook(capture)
    for start in range(0,len(val.hard),4):
        args,_=val.batch([(i,j,0,0) for i,j in val.hard[start:start+4]],"D",method(arch))
        model(*args)
    hook.remove()
    return torch.cat(values).mean(0).tolist()

def main():
    config()
    src=read(ROOT/"selection-expanded.json")
    sel=src["selected"]
    primary,models=grid(sel)
    registry={}
    for m in models:
        arch,arm=m.split("-")
        registry[m]={str(seed):sha(where(arch,arm,seed)/"best.pt") for seed in SEEDS}
    gate_arch="trust"
    val=Bank("validation")
    gates={str(seed):mean_gate(gate_arch,seed,val) for seed in SEEDS}
    conditions={
        "both_off":["off","off",None],"pose_only":["on","off",None],"direct_only":["off","on",None],
        **{v:[v,v,None] for v in ("body","target","plan","no_body","no_target","no_plan")},
        "late":["on","on","late"],"donor":["on","on","donor"],
        "donor_plan":["plan","plan","donor"],"late_plan":["plan","plan","late"]}
    for source in ("body","target","plan"):
        conditions[source+"_pose"]=[source,"off",None]
        conditions[source+"_direct"]=["off",source,None]
    older=read(OLD/"selection.json")
    papers=ROOT/"literature.txt"
    scripts=["protocol.txt","fit_study.py","expand_search.py","inverse_model.py","consistency_model.py","deepblind.py","motion.py","bank.py","interventions.py","evaluate_study.py","fixed_conditions.py","summary_stats.py","deploy.py","lock_selection.py","acquire.py","reversal.py","build_fresh.py","complete_stream.py","coldstart.py","geometry_study.py"]
    sensor_pool={primary[a]:src["mean_validation"][sel[a]][a] for a in "BC"}
    archived_val=read(ROOT/"historical"/"strong-validation.json")["mse"]
    sensor_pool.update({k:archived_val[k] for k in ("blind-a2-w16","blind-a3-w16")})
    best_sensor_pipeline=min(sensor_pool,key=sensor_pool.get)
    manifest=dict(selected=sel,primary=primary,models=models,seeds=list(SEEDS),validation=src["mean_validation"],checkpoint_hashes=registry,
        best_sensor_pipeline=best_sensor_pipeline,sensor_pool=sensor_pool,
        gate_arch=gate_arch,gates=gates,conditions=conditions,cohorts=["fresh","reversal"],older={f"blind-a{n}-w16":older["candidates"][f"blind-a{n}-w16"]["sha256"] for n in range(1,5)},
        sources={s:sha(ROOT/s) for s in scripts},predictors={p.name:sha(p) for p in (ROOT/"predictors").glob("*.pt")},
        example_rule="First three sorted fresh families, strongest posthistory turn frame in each; central crop 112 x 88.",
        timing_rule="single frame, online delivered prefix -> RGB8 CPU, 36 temporally spaced primary frames, warmup 4, report median",
        primary_estimand="seed-average then family-balanced MSE, paired 20000-draw bootstrap of families; no seed ensembling; separate matched-family comparisons")
    file=ROOT/"freeze.json"
    if file.exists():assert read(file)==manifest
    else:dump(file,manifest)
    print("locked",primary,flush=True)
if __name__=="__main__":main()
