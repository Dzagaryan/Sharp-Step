"""A paired noisy-GS20 training experiment on the order of filtering and inversion."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
RUNS = CAMPAIGN.parent
BASE = RUNS / "gs20-estimated-motion-training-v1"
FRESH = CAMPAIGN / "rgb-confirm"
sys.path.insert(0, str(BASE))
from study import ARCHIVE, cal, ex, images, load_model, split_ids, training_bank, write_json
sys.path.insert(0, str(RUNS / "north-star-motion-dev-v1"))
import sealed_inputs

SEED, STEPS = 36941, 300
TRAIN_TAGS = ("raw_guided", "first_guided", "raw_blind", "first_blind")
GRID = (0., .25, .5, .75, 1.)


def sensor_noise(rng, rgb):
    electrons = rng.poisson(rgb.astype("f4")*(2500/255)) + rng.normal(0.,3.,rgb.shape)
    return np.clip(np.rint(electrons*(255/2500)),0,255).astype("u1")


def train():
    patches, ref, guides, fast = training_bank()
    assert len(patches)==8000
    logs={}
    for tag in TRAIN_TAGS:
        blind=tag.endswith("blind")
        net=load_model(ARCHIVE/"rapid_blind.pt" if blind else BASE/"mixed-6119.pt").train()
        torch.manual_seed(SEED)
        rng=np.random.default_rng(SEED)
        opt=torch.optim.Adam(net.parameters(),lr=.0004)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
        losses=[]
        checks=hashlib.sha256()
        for _ in range(STEPS):
            ix=rng.integers(len(patches),size=ex.BATCH)
            ix[:ex.BATCH//2]=rng.choice(fast,ex.BATCH//2)
            source=rng.integers(1,3,ex.BATCH)
            noisy=sensor_noise(rng,patches[ix])
            checks.update(ix.tobytes()+source.tobytes()+noisy.tobytes())
            received=np.stack([cal.base_rgb(a,True) for a in noisy]) if tag.startswith("first") else noisy
            trajectory=guides[ix,source]
            if blind:
                trajectory=np.zeros_like(trajectory)
            pred=net(ex.inputs(received),torch.from_numpy(trajectory),torch.full((ex.BATCH,1,1),.02))
            d=(pred-ex.inputs(ref[ix]))[:,:,ex.MARGIN:-ex.MARGIN,ex.MARGIN:-ex.MARGIN]
            loss=d.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.item())
        torch.save(net.eval().state_dict(),HERE/f"{tag}.pt")
        logs[tag]=dict(batch_sha256=checks.hexdigest(),loss_first50=np.mean(losses[:50]),loss_last50=np.mean(losses[-50:]))
        print("trained",tag,flush=True)
    assert len({x["batch_sha256"] for x in logs.values()})==1
    write_json(HERE/"train.json",logs)


def cases(split):
    if split=="validation":
        for clip in split_ids("validation"):
            raw,sharp=images(clip)
            poses=ex.load_poses(clip,False)[0]
            for i in range(5,150,10):
                img=sensor_noise(np.random.default_rng([58788,int(clip),i]),raw[i])
                yield clip,i,img,sharp[i],poses["S_joint"][i],poses["C_joint"][i],None
        return
    repair=FRESH/"clearance-repair"
    affected=json.loads((repair/"affected.json").read_text())
    design=json.loads((FRESH/"design.json").read_text())
    sealed_inputs.PACKAGE=FRESH
    for spec in design["clips"]:
        clip=spec["clip_id"]
        root=repair if clip in affected else FRESH
        score={r["i"]:r["metrics"] for r in json.loads((root/"scores"/f"{clip}.json").read_text()) if r["noisy"]}
        poses=sealed_inputs.prepare(clip)
        with np.load(root/"frames"/f"{clip}.npz") as z:
            fid,noise,ref=(z[k] for k in ("frame_id","raw_noisy","sharp"))
        lookup={int(f):j for j,f in enumerate(fid)}
        for f in design["frame_ids"]:
            j=lookup[f]
            yield clip,f,noise[j],ref[j],poses["S_joint"][f],poses["C_joint"][f],score[f]


def mix(base,proposal,alpha):
    if alpha==0:
        return base
    if alpha==1:
        return proposal
    return np.rint(base.astype("f4")+alpha*(proposal.astype("f4")-base)).astype("u1")


def mse_psnr(img,target):
    mse=np.mean((img.astype("f8")-target)**2)
    return 10*np.log10(255**2/mse)


def proposals(nets,raw,photon,s,c):
    for tag,net in nets.items():
        img=photon if tag.startswith("first") else raw
        if tag.endswith("blind"):
            yield tag,ex.restore(net,img,0*c,.02)
        else:
            for source,poses in (("S",s),("C",c)):
                yield tag+"_"+source,ex.restore(net,img,poses,.02)


def evaluate(split):
    nets={tag:load_model(HERE/f"{tag}.pt") for tag in TRAIN_TAGS}
    rows=[]
    scores={}
    if split=="transfer":
        selected=json.loads((HERE/"validation.json").read_text())["alpha"]
    for clip,i,raw,target,s,c,older in cases(split):
        photon=cal.base_rgb(raw,True)
        if split=="validation":
            for tag,p in proposals(nets,raw,photon,s,c):
                scores.setdefault(tag,[]).append([mse_psnr(mix(photon,p,a),target) for a in GRID])
        else:
            assert abs(mse_psnr(photon,target)-older["photon"]["psnr"])<1e-9
            values={k:older[key] for k,key in (("photon","photon"),("raw","raw"),("archived_C","c_aware"),
                                                ("archived_S","s_aware_gate4"),("archived_blind","blind_aware"))}
            for tag,p in proposals(nets,raw,photon,s,c):
                adjusted=mix(photon,p,selected[tag])
                d=(adjusted.astype("f8")-target)**2
                psnr,ssim=ex.metrics(adjusted,target)
                values[tag]=dict(psnr=psnr,ssim=ssim,crop8=mse_psnr(adjusted[8:-8,8:-8],target[8:-8,8:-8]),
                                 sse=float(d.sum()),n=d.size)
                values[tag]["full_proposal_psnr"]=mse_psnr(p,target)
            rows.append(dict(clip=clip,frame=i,metrics=values))
    if split=="validation":
        assert all(len(v)==150 for v in scores.values())
        means={k:np.mean(v,axis=0).tolist() for k,v in scores.items()}
        selected={k:GRID[int(np.argmax(vals))] for k,vals in means.items()}
        write_json(HERE/"validation.json",dict(grid=GRID,mean_psnr=means,alpha=selected))
        print("validation",selected,flush=True)
    else:
        assert len(rows)==225 and len({r["clip"] for r in rows})==15
        write_json(HERE/"frames.json",rows)
        summarize(rows)


def summarize(rows):
    clips=sorted({v["clip"] for v in rows})
    reference=rows[0]["metrics"]
    routes={}
    for c in clips:
        items=[r["metrics"] for r in rows if r["clip"]==c]
        routes[c]={}
        for k in reference:
            all_m=[v[k] for v in items]
            d={field:float(np.mean([m[field] for m in all_m])) for field in ("psnr","ssim","crop8")}
            d["pooled_psnr"]=float(10*np.log10(255**2*sum(m["n"] for m in all_m)/sum(m["sse"] for m in all_m)))
            if "full_proposal_psnr" in all_m[0]:
                d["full_proposal_psnr"]=float(np.mean([m["full_proposal_psnr"] for m in all_m]))
            routes[c][k]=d
    pair_names=[("first_guided_C",k) for k in ("raw_guided_C","photon","first_blind","archived_C",
                                                 "archived_blind","first_guided_S")]
    pair_names.extend([("raw_guided_C","photon"),("raw_guided_C","raw_blind"),("first_blind","raw_blind"),
                       ("first_blind","photon"),("raw_blind","photon")])
    results={}
    for a,b in pair_names:
        contrasts={}
        for metric in routes[clips[0]][a].keys() & routes[clips[0]][b].keys():
            av,bv=[np.array([routes[c][k][metric] for c in clips]) for k in (a,b)]
            d=av-bv
            half=t.ppf(.975,len(clips)-1)*d.std(ddof=1)/np.sqrt(len(clips))
            contrasts[metric]=dict(left=float(av.mean()),right=float(bv.mean()),delta=float(d.mean()),
                                   ci95=[d.mean()-half,d.mean()+half],positives=int((d>0).sum()))
        results[f"{a}_minus_{b}"]=contrasts
    write_json(HERE/"results.json",dict(routes=routes,contrasts=results))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("phase",choices=["train","validation","transfer"])
    phase=arg.parse_args().phase
    train() if phase=="train" else evaluate(phase)
