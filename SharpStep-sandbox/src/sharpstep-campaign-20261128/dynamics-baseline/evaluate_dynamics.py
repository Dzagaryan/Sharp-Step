"""Score each frozen model on the same 63 rays and paired true or substituted command receipts."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from dynamics import HERE,CAMP,motion,pack_inputs,corrections
FC=CAMP/"forecast-confirm"
sys.path.insert(0,str(FC))
from evaluate import get_receipt,pose_curve,compare_geometry,subposes

def score(family,specs,weights,heads,archive):
    path=HERE/"families"/f"{family}.csv"
    rows=[]
    receipts=[get_receipt(FC/"physical"/s["clip_id"]) for s in specs]
    offsets=((np.arange(48)+.5)/48-.5)*.02
    for j,spec in enumerate(specs):
        name=spec["clip_id"]
        st=motion.load_streams(FC/"physical"/name/"physics/trajectory.npz",0)
        ids=np.array([spec["first_frame"],spec["first_frame"]+1])
        centers=(ids+.5)/30
        gt=pose_curve(st,centers,offsets)
        truth=motion.truth(st,centers)
        for phase in ("pre","close"):
            cut=motion.cutoffs(centers,phase)
            obs=motion.features(st,centers,cut,"fast")
            base,reply,gains=heads["fast",phase]
            s=motion.sensor(obs,base,gains)
            gyro=obs[1]
            full=motion.evaluate_head(motion.plan_features(centers,cut,obs[2],receipts[j]),reply)
            f_yaw=np.zeros_like(full);f_yaw[:,:,5]=full[:,:,5]
            f_rot=np.zeros_like(full);f_rot[:,:,3:]=full[:,:,3:]
            f_trans=np.zeros_like(full);f_trans[:,:,:3]=full[:,:,:3]
            paths=dict(sensor=s,gyro=gyro,original=s+full,original_yaw=s+f_yaw,
                       original_rotation=s+f_rot,original_translation=s+f_trans)
            wrongs=[r["packet"] for k,r in enumerate(receipts) if k!=j]
            for kind,payload in zip(("correct","wrong1","wrong2","late"),
                                    (receipts[j]["packet"],*wrongs,receipts[j]["packet"]),strict=True):
                rec=dict(receipts[j],packet=payload)
                if kind=="late":rec["sim_s"]=float(cut.max()+1.)
                data=pack_inputs(centers,cut,obs[2],rec)
                add=corrections(data,weights)
                if kind=="late":
                    for d in add.values():np.testing.assert_array_equal(d,np.zeros_like(d))
                    continue
                suffix="" if kind=="correct" else "_"+kind
                for key,v in add.items():
                    paths["sensor_"+key+suffix]=s+v
                    if key in ("fopdt","fir_pose"):paths["gyro_"+key+suffix]=gyro+v
            for idx,frame in enumerate(ids):
                for method,estimate in paths.items():
                    curve=subposes(estimate[idx],offsets)
                    errors=compare_geometry(curve,gt[idx])
                    if method in ("sensor","original"):
                        ref=archive[(name,int(frame),phase,"sensor" if method=="sensor" else "plan")]
                        for field in ("w2_mse","centroid_mse"):np.testing.assert_allclose(errors[field],ref[field],rtol=1e-8,atol=1e-12)
                    axis=np.mean((estimate[idx]-truth[idx])**2,axis=0)
                    rows.append(dict(family=family,clip=name,branch=spec["branch"],position=idx+1,frame=int(frame),
                                     phase=phase,method=method,w2_mse=errors["w2_mse"],
                                     centered_mse=max(0.,errors["w2_mse"]-errors["centroid_mse"]),
                                     **dict(zip(("x","y","z","roll","pitch","yaw"),axis))))
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print("family",family,flush=True)

def main():
    with (FC/"frames.csv").open() as f:
        archive={(r["clip"],int(r["frame"]),r["phase"],r["mode"]):
                 {k:float(r[k]) for k in ("w2_mse","centroid_mse")} for r in csv.DictReader(f)}
    heads=motion.load_heads()
    weights=motion.read(HERE/"development.json")
    study=motion.read(FC/"design.json")
    for j,f in enumerate(study["families"],1):
        if not sys.argv[1:] or str(j) in sys.argv[1:]:
            name=f["family"]
            score(name,[r for r in study["clips"] if r["family"]==name],weights,heads,archive)

if __name__=="__main__":main()
