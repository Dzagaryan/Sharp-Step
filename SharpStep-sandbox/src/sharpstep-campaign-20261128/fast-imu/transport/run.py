"""Train three additional profiles and score a crossed rate-by-transport grid."""
import csv
from pathlib import Path
import pickle
import sys
import numpy as np

DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
import motion
from score import TRAINING, apply, compare_geometry, dataframe, describe, metrics, models, relative, subposes


def main():
    original_heads=motion.load_heads()
    old_profiles=dict(motion.PORTS)
    new_profiles={"slow0":(20,0.),"fast20":(1,.020),"fast5":(1,.005)}
    motion.HERE=DIR
    motion.PORTS=new_profiles
    motion.train()
    heads={**motion.load_heads(),**original_heads}
    motion.PORTS={**old_profiles,**new_profiles}
    with (DIR.parent/"frames.csv").open() as f:
        reference={(r["clip"],int(r["frame"]),r["profile"],r["phase"],r["mode"]):r for r in csv.DictReader(f)}
    net=models()["rapid"]
    with (TRAINING/"strength.pkl").open("rb") as f:
        reg=pickle.load(f)["rapid"]
    rows=[]
    for spec in motion.read(motion.TEST/"design.json")["clips"]:
        clip=spec["clip_id"]
        folder=motion.TEST/"physical"/clip
        data=motion.load_streams(folder/"physics/trajectory.npz",0)
        src=motion.read(motion.TEST/"scores"/f"{clip}.json")["rows"]
        c=np.array([r["center"] for r in src])
        receipt=motion.packet(folder)
        with np.load(motion.TEST/"images"/f"{clip}.npz") as images,np.load(folder/"shutter-poses.npz") as poses:
            for (pr,ph),(base,plan,gain) in heads.items():
                cut=motion.cutoffs(c,ph)
                inputs=motion.features(data,c,cut,pr)
                s=motion.sensor(inputs,base,gain)
                hp=s+motion.evaluate_head(motion.plan_features(c,cut,inputs[2],receipt),plan)
                stride,lag=motion.PORTS[pr]
                for j,r in enumerate(src):
                    fid=r["frame"]
                    actual=relative(poses,20,fid)
                    delta=poses["times_ms20"][fid]-c[j]
                    for mode,tr in [("sensor",s[j]),("plan",hp[j])]:
                        img=apply(net,reg,images[f"raw_{fid}_20"],tr,True)
                        p,ssim=metrics(img,images[f"sharp_{fid}"])
                        w2=compare_geometry(subposes(tr,delta),actual)["w2_mse"]
                        if pr in old_profiles:
                            prev=reference[clip,fid,pr,ph,mode]
                            np.testing.assert_allclose([p,ssim,w2],[float(prev[x]) for x in ("psnr","ssim","w2_mse")],atol=1e-10)
                        rows.append(dict(family=spec["family"],clip=clip,frame=fid,position=j+1,hz=200//stride,
                                         lag_ms=round(lag*1000),phase=ph,mode=mode,psnr=p,ssim=ssim,w2_mse=w2))
        print(clip,flush=True)
    dataframe(DIR/"frames.csv",rows)
    report={}
    group=sorted({r["family"] for r in rows})
    for hz,ms in [(10,20),(10,0),(200,20),(200,5),(200,0)]:
        for ph in motion.PHASES:
            sel=[r for r in rows if (r["hz"],r["lag_ms"],r["phase"])==(hz,ms,ph)]
            cell={}
            for metric in ("psnr","ssim","w2_mse"):
                fn=np.sqrt if metric=="w2_mse" else np.asarray
                means={mode:fn([np.mean([r[metric] for r in sel if r["family"]==g and r["mode"]==mode]) for g in group])
                       for mode in ("sensor","plan")}
                sign=-1 if metric=="w2_mse" else 1
                cell[metric]={"sensor":float(means["sensor"].mean()),"plan":float(means["plan"].mean()),
                     "gain":describe(sign*(means["plan"]-means["sensor"])),
                     "family_gain":(sign*(means["plan"]-means["sensor"])).tolist()}
            report[f"{hz}-{ms}-{ph}"]=cell
    contrast={}
    for ph in motion.PHASES:
        for a,b in [("200-0","10-0"),("200-20","10-20"),("200-0","200-20"),("10-0","10-20")]:
            contrast[f"{a}_minus_{b}_{ph}"]={metric:describe(np.array(report[f"{a}-{ph}"][metric]["family_gain"])-
                                                                       report[f"{b}-{ph}"][metric]["family_gain"])
                                                   for metric in ("psnr","w2_mse","ssim")}
    motion.write(DIR/"results.json",dict(cells=report,paired_differences=contrast,
                                         verified_primary_rows=54*2*2*2,total_rows=len(rows)))


if __name__=="__main__":
    main()
