"""Family-paired inference; seed variation and route-level data are retained."""
import csv
import json
from pathlib import Path
import numpy as np
from envrun import ROOT,OLD
from data import dump,read

def save_rows(path,rows):
    if not rows:return
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def summarize(split,lock):
    folder=ROOT/"scores"/split
    output=ROOT/"results"/split;output.mkdir(parents=True,exist_ok=True)
    family_rows=[];seed_rows=[];group_rows=[];effects=[];frames=None
    metrics={}
    master=lock["primary"]
    for path in sorted(folder.glob("*.csv")):
        name,seed,label=path.stem.split(".")
        branch=(name,label)
        with path.open() as f:rows=list(csv.DictReader(f))
        keys=[(r["route"],int(r["frame"])) for r in rows]
        if frames is None:
            frames=keys
            routes=read((ROOT/"reversal" if split=="reversal" else ROOT)/"routes.json")
            expected=[(r["key"],j) for r in routes for j in r["ids"]]
            assert keys==expected and len(keys)==len(set(keys))
            families=np.array([r["family"] for r in rows]);names=np.unique(families)
            kinds=np.array([r["kind"] for r in rows])
            route_keys=np.array([k[0] for k in keys])
            strong=np.array([int(r["strong"])==1 for r in rows])
            change=np.array([int(r["change"])==1 for r in rows])
            groups={"strong":strong,"all":np.ones_like(strong),"quiet":~strong,"change":change,"strong_change":strong&change}
            groups.update({"strong_"+k:strong&(kinds==k) for k in np.unique(kinds)})
            family_masks={g:[(families==n)&v for n in names if np.any((families==n)&v)] for g,v in groups.items()}
            for g,G in groups.items():
                group_rows.append(dict(group=g,frames=int(G.sum()),routes=len(set(route_keys[G])),families=len(set(families[G]))))
        assert keys==frames
        vals=np.asarray([[float(r[k]) if r[k] else np.nan for k in ("mse","psnr","ssim")] for r in rows])
        for group,masks in family_masks.items():
            if not masks:continue
            av=np.stack([vals[mask].mean(0) for mask in masks])
            metrics.setdefault((branch,group),{})[seed]=av
            for mask,raw in zip(masks,av):
                family_rows.append(dict(model=name,seed=seed,condition=label,group=group,family=families[mask][0],frames=int(mask.sum()),mse=raw[0],psnr=raw[1],ssim=raw[2]))
            m=av.mean(0)
            seed_rows.append(dict(model=name,seed=seed,condition=label,group=group,mse=m[0],psnr=m[1],ssim=m[2]))
    def aggregate(key,group):
        seeds=metrics[key,group]
        expected={"0"} if key[0] in lock["older"] else {str(s) for s in lock["seeds"]}
        assert set(seeds)==expected,(key,group,set(seeds))
        return np.stack([seeds[k] for k in sorted(seeds)]).mean(0)
    main=[]
    rng=np.random.default_rng(128886)
    boot={g:rng.integers(len(v),size=(20000,len(v))) for g,v in family_masks.items() if v}
    for (branch,g),seeds in metrics.items():
        av=aggregate(branch,g)
        m=av.mean(0)
        main.append(dict(model=branch[0],condition=branch[1],group=g,mse=m[0],psnr=m[1],ssim=m[2],seeds=len(seeds)))
    native=lambda name:(name,"native")
    pairs={}
    for new,old in (("C","A"),("D","C"),("B","A"),("C","B")):
        pairs["strongest_"+new+"_vs_"+old]=native(master[new]),native(master[old])
        arch=master[new].split("-")[0]
        pairs["matched_"+new+"_vs_"+old]=native(master[new]),native(arch+"-"+old)
    for arch in sorted({m.split("-")[0] for m in lock["models"] if m.endswith("-D")}):
        for new,old in (("C","A"),("D","C"),("B","A"),("C","B")):
            if {arch+"-"+new,arch+"-"+old}.issubset(lock["models"]):
                pairs[arch+"_"+new+"_vs_"+old]=native(arch+"-"+new),native(arch+"-"+old)
    winner=master["D"]
    pairs["D_vs_best_sensor_pipeline"]=native(winner),native(lock["best_sensor_pipeline"])
    for arm in "BC":
        pairs[arm+"_right_vs_foreign_sensors"]=native(master[arm]),(master[arm],"donor_sensors")
    for tag in lock["conditions"]:
        pairs["true_vs_"+tag]=native(winner),(winner,tag)
    for tag in ("pose_only","direct_only","body","target","plan"):
        pairs[tag+"_vs_off"]=(winner,tag),(winner,"both_off")
    for source in ("body","target","plan"):
        for channel in ("pose","direct"):
            tag=source+"_"+channel
            pairs[tag+"_vs_off"]=(winner,tag),(winner,"both_off")
    for tag in ("late_plan","donor_plan"):
        pairs["plan_vs_"+tag]=(winner,"plan"),(winner,tag)
    pairs["nominal_vs_feature"]=(native("nominal-D"),native("trust-D"))
    pairs["joint_discrepancy"]=(native("temporal-D"),native("no_delta-D"))
    pairs["consistency_oracle_vs_sensor"]=(native("consistency_oracle-B"),native("consistency-B"))
    pairs["consistency_oracle_vs_rgb"]=(native("consistency_oracle-B"),native("consistency-A"))
    pairs.update(trust_vs_temporal=(native("trust-D"),native("temporal-D")),
            adaptive_vs_constant=(native("trust-D"),("trust-D","mean_gate")),
            stress_trust_vs_temporal=(("trust-D","stress"),("temporal-D","stress")),
            stress_adaptive_vs_constant=(("trust-D","stress"),("trust-D","stress_mean_gate")),
            oracle_vs_sensor=(native("oracle-B"),native("temporal-B")),
            inverse_oracle_vs_sensor=(native("inverse_oracle-B"),native("inverse-B")),
            oracle_vs_rgb=(native("oracle-B"),native("temporal-A")),
            inverse_oracle_vs_rgb=(native("inverse_oracle-B"),native("inverse-A")))
    for idx,arm in enumerate("ABCD",1):
        pairs["new_"+arm+"_vs_old_"+arm]=native(master[arm]),native(f"blind-a{idx}-w16")
    gains_by_seed=[]
    for group,idx in boot.items():
        for label,(new,old) in pairs.items():
            x,y=[aggregate(k,group)[:,0] for k in (new,old)]
            gain=100*(1-x.mean()/y.mean())
            lo,hi=np.percentile(100*(1-x[idx].mean(1)/y[idx].mean(1)),[2.5,97.5])
            effects.append(dict(comparison=label,group=group,new="/".join(new),reference="/".join(old),mse_new=x.mean(),mse_ref=y.mean(),gain=gain,low=lo,high=hi))
            for seed in lock["seeds"]:
                ix=lambda name:metrics[name,group]["0" if name[0] in lock["older"] else str(seed)][:,0].mean()
                gains_by_seed.append(dict(comparison=label,group=group,seed=seed,gain=100*(1-ix(new)/ix(old))))
    for filename,rows in (("groups",group_rows),("main",main),("gains",effects),("gains-by-seed",gains_by_seed),("family-means",family_rows),("seed-means",seed_rows)):
        save_rows(output/(filename+".csv"),rows)
    print(split,group_rows,flush=True)
if __name__=="__main__":
    lock=read(ROOT/"freeze.json")
    for split in lock["cohorts"]:summarize(split,lock)
