"""Generate counterfactual delivered prefixes without altering physical execution."""
import copy
from pathlib import Path
import numpy as np
from envrun import ROOT,OLD
from bank import source_for
from pipeline import Recording
from data import read,dump,HISTORY_KEYS

def record(row):
    motion=Path(row["motion"])
    return Recording(motion,motion.parents[1]/"wire.json",True)

def prepare(split):
    rows=[r for r in read(source_for(split)/"routes.json") if r["split"]==split]
    records={r["key"]:record(r) for r in rows}
    metadata={}
    out=ROOT/"interventions"/split
    out.mkdir(exist_ok=True,parents=True)
    for r in rows:
        rec=records[r["key"]]
        yaw=rec.event["packet"]["yaw_rad_s"]
        candidates=[q for q in rows if q["family"]!=r["family"] and q["kind"]==r["kind"]]
        if yaw:candidates=[q for q in candidates if records[q["key"]].event["packet"]["yaw_rad_s"]*yaw<0]
        def similarity(q):
            other=records[q["key"]]
            v=np.max(np.abs(rec.z["body_command_m_s_rad_s"][:,0]))
            v2=np.max(np.abs(other.z["body_command_m_s_rad_s"][:,0]))
            return abs(abs(yaw)-abs(other.event["packet"]["yaw_rad_s"]))+abs(v-v2)
        donor=min(candidates,key=similarity)
        filename=out/(r["key"]+".npz")
        metadata[r["key"]]=dict(donor=donor["key"],amplitude_distance=float(similarity(donor)))
        if filename.exists():continue
        late=copy.deepcopy(rec)
        late.event["sim_s"]+=.25
        stress=copy.deepcopy(rec)
        noise=np.random.default_rng(r["seed"])
        for group,keys,delay in (("imu",("imu",),.020),("proprioception",HISTORY_KEYS[1:],.030)):
            avail=group+"_available_s"
            keep=np.arange(len(stress.z[avail]))%4!=3
            for key in (*keys,avail,group+"_measured_s"):stress.z[key]=stress.z[key][keep].copy()
            stress.z[avail]+=delay
        stress.z["imu"]+=noise.normal(size=stress.z["imu"].shape)*np.array([.04]*3+[.25]*3)
        dest={}
        for name,source in (("late",late),("donor",records[donor["key"]]),("stress",stress)):
            ins=[source.frame((i+.5)/30,True,True) for i in r["ids"]]
            if name=="stress":
                for k in ("s","gyro"):dest[name+"_"+k]=np.concatenate([obs[k] for obs in ins])
            else:dest[name+"_c"]=np.concatenate([obs["c"] for obs in ins])
        tmp=filename.with_suffix(".tmp.npz")
        np.savez(tmp,**dest)
        tmp.replace(filename)
    dump(out/"donors.json",metadata)

def attach(bank,split):
    donors=read(ROOT/"interventions"/split/"donors.json")
    by_key={r.r["key"]:r for r in bank.routes}
    for r in bank.routes:
        with np.load(ROOT/"interventions"/split/(r.r["key"]+".npz")) as f:
            r.altered={"late":(r.s,f["late_c"],r.g),"donor":(r.s,f["donor_c"],r.g),
                       "stress":(f["stress_s"],r.c,f["stress_gyro"])}
        other=by_key[donors[r.r["key"]]["donor"]]
        assert other.r["ids"]==r.r["ids"] and other.r["family"]!=r.r["family"]
        r.altered["donor_sensors"]=(other.s,r.c,other.g)
        assert np.array_equal(r.c[:,:,:17],r.altered["late"][1][:,:,:17])
if __name__=="__main__":
    import sys
    prepare(sys.argv[1])
