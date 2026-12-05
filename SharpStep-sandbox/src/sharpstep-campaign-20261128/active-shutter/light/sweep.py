"""Change photon budget while preserving native exposure integrals and timestamps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import policy
from policy import motion
sys.path.insert(0,str(motion.RUNS/"north-star-fast-turn-preview-optics-dev-v1"))
from imaging import geometry,render,kernel,fast_sharp,TileNoise,filter_rgb_exact

LIGHTS=(50,200,1000)


def work(job):
    phase,spec=job
    cv2.setNumThreads(1)
    dev=phase=="train"
    root=motion.DEV if dev else motion.TEST
    clip=spec["clip_id"]
    frames=sorted(set(range(9,150,10))|set(range(48,60))) if dev else [r["frame"] for r in motion.read(root/"scores"/f"{clip}.json")["rows"]]
    start=48 if dev else spec["first_frame"]
    pose,allcenters,pp,rr,view=geometry(root,spec)
    centers=allcenters[frames]
    view.call=fast_sharp()
    folder=root/"physical"/clip
    data=motion.load_streams(folder/"physics/trajectory.npz",0)
    scores=policy.forecast(data,centers,motion.packet(folder),motion.load_heads()["fast","pre"])
    if dev:
        bank={k:np.load(policy.DEV_IMAGES/clip/f"{k}.npy",mmap_mode="r") for k in ("sharp","photon8","photon20")}
    else:
        bank=np.load(root/"images"/f"{clip}.npz")
    noises={light:TileNoise(spec["scene_seed"],light,"serial",pin=False) for light in LIGHTS}
    rows=[]
    for j,f in enumerate(frames):
        view.paint(pp[f],rr[f])
        sharp=render.to_uint8(view.linear.astype("f8"))
        archived_sharp=bank["sharp"][f] if dev else bank[f"sharp_{f}"]
        np.testing.assert_array_equal(sharp,archived_sharp)
        record=dict(family=spec["family"],clip=clip,frame=f,position=f-start+1)
        record.update({k:float(v[j]) for k,v in scores.items()})
        variants={light:dict(record,light=light) for light in LIGHTS}
        for ms in (8,20):
            ts,_=render.quadrature(allcenters[f:f+1],ms,48)
            xyz,rot=pose(ts[0])
            linear=kernel(view,xyz,rot)
            for light,noise in noises.items():
                noise.prepare(f,ms)
                img=filter_rgb_exact(noise.acquire(linear,f,ms),light,ms)
                if light==1000:
                    expected=bank[f"photon{ms}"][f] if dev else bank[f"photon_{f}_{ms}"]
                    np.testing.assert_array_equal(img,expected)
                for k,v in policy.image_metrics(img,sharp).items():
                    variants[light][f"{k}{ms}"]=v
                variants[light][f"photon{ms}_sha256"]=hashlib.sha256(img.tobytes()).hexdigest()
        rows.extend(variants.values())
    for noise in noises.values():noise.close()
    if not dev:bank.close()
    return rows


def fit(rows):
    return {m:policy.threshold(rows,m) for m in policy.METHODS}


def main(phase):
    root=motion.DEV if phase=="train" else motion.TEST
    jobs=[(phase,s) for s in motion.read(root/"design.json")["clips"]]
    allrows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for batch in pool.map(work,jobs):
            allrows.extend(batch)
            print(phase,batch[0]["clip"],flush=True)
    if phase=="train":
        trained={}
        report={}
        for light in LIGHTS:
            rows=[r for r in allrows if r["light"]==light]
            trained[str(light)]=fit(rows)
            res=policy.summarize(rows,trained[str(light)])
            cross={}
            for fam in res["families"]:
                tr=[r for r in rows if r["family"]!=fam]
                selected=[r for r in rows if r["family"]==fam]
                thr=fit(tr)
                decisions=[policy.choices(r,thr) for r in selected]
                cross[fam]={k:float(np.mean([r[f"psnr{d[k]}"] for r,d in zip(selected,decisions)])) for k in decisions[0]}
            report[str(light)]={"all":res,"leave_one_family_out_psnr":cross}
        motion.write(HERE/"thresholds.json",trained)
        motion.write(HERE/"train.json",report)
    else:
        trained=motion.read(HERE/"thresholds.json")
        result={}
        for light in LIGHTS:
            rows=[r for r in allrows if r["light"]==light]
            assert len(rows)==54
            thr=trained[str(light)]
            result[str(light)]={scope:policy.summarize(sel,thr) for scope,sel in
                                [("all",rows),("first",[r for r in rows if r["position"]==1]),
                                 ("second",[r for r in rows if r["position"]==2])]}
        motion.write(HERE/"results.json",result)
    policy.dataframe(HERE/(phase+".csv"),allrows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["train","test"])
    main(p.parse_args().phase)
