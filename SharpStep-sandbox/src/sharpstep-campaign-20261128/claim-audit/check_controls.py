"""Probe how much of the frozen forecast improvement is timing, signed category or precise magnitude."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
FC=HERE.parent/"forecast-confirm"
sys.path.insert(0,str(FC))
from evaluate import motion,pose_curve,compare_geometry,subposes,get_receipt

def main():
    anchor=json.loads((FC/"design.json").read_text())
    with (FC/"frames.csv").open() as f:
        old={(r["clip"],int(r["frame"]),r["phase"],r["mode"]):float(r["w2_mse"]) for r in csv.DictReader(f)}
    heads=motion.load_heads()
    offsets=((np.arange(48)+.5)/48-.5)*.02
    records=[]
    for spec in anchor["clips"]:
        directory=FC/"physical"/spec["clip_id"]
        seg=motion.load_streams(directory/"physics/trajectory.npz",0)
        rec=get_receipt(directory)
        fids=np.array([spec["first_frame"],spec["first_frame"]+1])
        centers=(fids+.5)/30
        ref=pose_curve(seg,centers,offsets)
        for phase in ("pre","close"):
            cut=motion.cutoffs(centers,phase)
            ready=motion.features(seg,centers,cut,"fast")
            base,response,gain=heads["fast",phase]
            sensor=motion.sensor(ready,base,gain)
            paths={"sensor":sensor}
            value=float(rec["packet"]["yaw_rad_s"])
            for name,v in (("plan",value),("time_neutral",0.),("signed_category",.77*np.sign(value))):
                substitution=dict(rec,packet=dict(rec["packet"],yaw_rad_s=v))
                paths[name]=sensor+motion.evaluate_head(motion.plan_features(centers,cut,ready[2],substitution),response)
            for j,frame in enumerate(fids):
                row=dict(family=spec["family"],clip=spec["clip_id"],branch=spec["branch"],frame=int(frame),position=j+1,
                         phase=phase,yaw=value)
                for name,path in paths.items():
                    score=compare_geometry(subposes(path[j],offsets),ref[j])["w2_mse"]
                    row[name]=score
                    if name in ("sensor","plan"):
                        np.testing.assert_allclose(score,old[spec["clip_id"],int(frame),phase,name],rtol=1e-8,atol=1e-12)
                records.append(row)
    with (HERE/"controls.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    summary={}
    for phase in ("pre","close"):
        rows=[r for r in records if r['phase']==phase]
        fam=sorted({r['family'] for r in rows})
        assert len(fam)==18 and len(rows)==108
        scores={m:np.array([np.sqrt(np.mean([r[m] for r in rows if r['family']==k])) for k in fam])
                for m in ("sensor","plan","time_neutral","signed_category")}
        c={}
        for a,b in (("sensor","plan"),("sensor","time_neutral"),("time_neutral","plan"),
                    ("signed_category","plan"),("sensor","signed_category")):
            d=scores[a]-scores[b]
            h=t.ppf(.975,17)*d.std(ddof=1)/np.sqrt(18)
            c[a+"-minus-"+b]=dict(mean=float(d.mean()),ci95=[float(d.mean()-h),float(d.mean()+h)],
                                  wins=int((d>0).sum()),family_values=d.tolist())
        summary[phase]=dict(mean={m:float(v.mean()) for m,v in scores.items()},contrasts=c)
    (HERE/"controls.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":main()
