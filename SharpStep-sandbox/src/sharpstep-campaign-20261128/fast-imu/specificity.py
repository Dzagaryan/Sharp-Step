"""Keep the received timestamp but substitute the requested yaw from either sibling."""
import csv
import pickle

import numpy as np
from motion import (HERE, TEST, PORTS, PHASES, cutoffs, evaluate_head, features, load_heads,
                    load_streams, packet, plan_features, read, sensor, write)
from score import (TRAINING, apply, compare_geometry, dataframe, describe, metrics, models,
                   relative, subposes)


def main():
    with (HERE/"frames.csv").open() as f:
        official = {(r["clip"],int(r["frame"]),r["profile"],r["phase"]):r
                    for r in csv.DictReader(f) if r["mode"]=="plan"}
    heads = load_heads()
    net = models()["rapid"]
    with (TRAINING/"strength.pkl").open("rb") as f:
        reg = pickle.load(f)["rapid"]
    rows = []
    clips = read(TEST/"design.json")["clips"]
    for spec in clips:
        clip,fam = spec["clip_id"],spec["family"]
        siblings = [s for s in clips if s["family"]==fam]
        directory = TEST/"physical"/clip
        rec = packet(directory)
        data = load_streams(directory/"physics/trajectory.npz",0)
        src = read(TEST/"scores"/f"{clip}.json")["rows"]
        centers = np.array([v["center"] for v in src])
        with np.load(directory/"shutter-poses.npz") as z,np.load(TEST/"images"/f"{clip}.npz") as bank:
            for pr,ph in heads:
                cut = cutoffs(centers,ph)
                ready = features(data,centers,cut,pr)
                base,response,gains = heads[pr,ph]
                prior = sensor(ready,base,gains)
                for other in siblings:
                    from_wire = packet(TEST/"physical"/other["clip_id"])
                    for k in ("apply_sim_s","end_sim_s","issued_sim_s","plan_id"):
                        assert rec["packet"][k]==from_wire["packet"][k]
                    changed = dict(rec,packet=dict(rec["packet"],yaw_rad_s=from_wire["packet"]["yaw_rad_s"]))
                    delta = evaluate_head(plan_features(centers,cut,ready[2],changed),response)
                    for i,r in enumerate(src):
                        fid=r["frame"]
                        pose=prior[i]+delta[i]
                        out=apply(net,reg,bank[f"raw_{fid}_20"],pose,True)
                        psnr,ssim=metrics(out,bank[f"sharp_{fid}"])
                        path = subposes(pose,z["times_ms20"][fid]-centers[i])
                        w2=compare_geometry(path,relative(z,20,fid))["w2_mse"]
                        correct = other["clip_id"]==clip
                        if correct:
                            orig=official[clip,fid,pr,ph]
                            np.testing.assert_allclose([psnr,w2],[float(orig["psnr"]),float(orig["w2_mse"])],atol=1e-12,rtol=0)
                        rows.append(dict(family=fam,clip=clip,frame=fid,index=i+1,profile=pr,phase=ph,
                                         truth_branch=spec["branch"],packet_branch=other["branch"],correct=correct,
                                         psnr=psnr,ssim=ssim,w2_mse=w2))
        print(clip,flush=True)
    assert len(rows)==54*4*3
    dataframe(HERE/"specificity.csv",rows)
    summary={}
    for index in ("all",1,2):
        cells={}
        for pr in PORTS:
            for ph in PHASES:
                sel=[r for r in rows if r["profile"]==pr and r["phase"]==ph and (index=="all" or r["index"]==index)]
                variants={}
                for m in ("psnr","ssim","w2_mse"):
                    fns=np.sqrt if m=="w2_mse" else np.asarray
                    values=[fns([np.mean([r[m] for r in sel if r["family"]==f and r["correct"]==ok])
                                   for f in sorted({r["family"] for r in sel})]) for ok in (True,False)]
                    variants[m]=dict(correct=float(values[0].mean()),wrong=float(values[1].mean()),
                                     gain=describe((values[0]-values[1])*(-1 if m=="w2_mse" else 1)))
                cells[pr+"-"+ph]=variants
        summary[str(index)]=cells
    write(HERE/"specificity.json",summary)


if __name__=="__main__":
    main()
