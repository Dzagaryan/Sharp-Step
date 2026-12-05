"""Audit features against wire replay, group isolation, cold-start and geometry selection."""
import hashlib
from pathlib import Path
import numpy as np
from envrun import ROOT,OLD
from bank import Bank,source_for
from data import read,dump,source,baseline,fast
from pipeline import Recording
from interventions import record,attach

def main():
    report={}
    older=read(OLD/"routes.json")
    sets=[{r["seed"] for r in older if r["split"]==s} for s in ("train","validation","test","legacy")]
    for split in ("fresh","reversal"):
        folder=source_for(split);bank=Bank(split);attach(bank,split)
        unique={r.r["seed"] for r in bank.routes}
        assert all(unique.isdisjoint(group) for group in sets)
        sets.append(unique)
        check=0;worst={k:0. for k in ("s","c","gyro")}
        normal_count=0;max_cold=0.;cold_strong=0
        early_change=late_change=0;mismatch=0;floors={}
        for r in bank.routes:
            row=r.r;f=Path(row["motion"])
            rec=record(row);sensor_only=Recording(f,None,False)
            delayed=r.observations("late")[1]
            for j,i in enumerate(row["ids"]):
                center=(i+.5)/30;obs=rec.frame(center,True,True)
                for k,arr in (("s",r.s),("c",r.c),("gyro",r.g)):
                    err=float(np.abs(obs[k][0]-arr[j]).max())
                    worst[k]=max(worst[k],err)
                if j%19==0:
                    plain=sensor_only.frame(center,False,True)
                    assert np.array_equal(plain["s"],obs["s"]) and np.array_equal(plain["gyro"],obs["gyro"])
                    check+=1
                normal_count+=int(not np.any(obs["c"][0]!=delayed[j]))
                if np.any(obs["c"][0]!=delayed[j]):
                    assert center+.01+1e-12>=rec.event["sim_s"]
                    late_change+=1
                if np.any(obs["c"][0]!=r.observations("donor")[1][j]):mismatch+=1
            g=read(r.folder/"complete.json")
            if g.get("floor_lowered_m",0):floors[row["key"]]=g["floor_lowered_m"]
            with np.load(folder/"coldstart"/(row["key"]+".npz")) as z:
                cold_strong+=int(np.sum(z["strength"]>=4.37))
                max_cold=max(max_cold,float(z["strength"].max()))
            truth=fast.truth(source(row),(np.asarray(row["ids"])+.5)/30)
            np.testing.assert_allclose(r.truth,truth,atol=2e-7,rtol=0)
        assert not any(worst.values()) and late_change>0 and mismatch>0 and check>0
        report[split]=dict(routes=len(bank.routes),families=len(unique),frames=len(bank.keys),strong=len(bank.hard),cold_max=max_cold,cold_strong=cold_strong,
                           max_prefix_error=worst,sensor_only_checks=check,unchanged_after_delay=normal_count,changed_after_delay=late_change,changed_donor=mismatch,
                           floor_shift_m=floors)
    train=Bank("train");strength=np.concatenate([r.strength for r in train.routes])
    report["training"]=dict(frames=len(strength),strong=len(train.hard),percentile80=float(np.percentile(strength,80)))
    dump(ROOT/"input-audit.json",report)
    print(report,flush=True)
if __name__=="__main__":main()
