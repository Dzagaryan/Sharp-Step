"""Evaluate frozen Photon-first decoders with controller/IMU inputs and truth."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
from issued import HERE, command_streams, motion, predict

sys.path.insert(0,str(HERE.parent/"photon-first"))
from oracle_noise import choose
from experiment_noise import FRESH, HERE as FIRST, cal, cases, ex, load_model, mix
from restoration_gs import true_poses
sys.path.insert(0,str(HERE.parent/"forecast-confirm"))
from verify import w2


def metrics(img, sharp):
    db, ssim = ex.metrics(img,sharp)
    sq = (img.astype("f8")-sharp)**2
    return dict(psnr=db,ssim=ssim,mse=float(sq.mean()),
                crop8=float(10*np.log10(255**2/sq[8:-8,8:-8].mean())))


def describe(delta):
    vals = np.array(delta)
    mean = vals.mean()
    half = vals.std(ddof=1)*t.ppf(.975,len(vals)-1)/np.sqrt(len(vals))
    return dict(delta=mean,ci95=[mean-half,mean+half],positive_routes=int(sum(vals>0)))


def summarize(rows):
    routes = sorted({r["clip"] for r in rows})
    labels = sorted({r["mode"] for r in rows})
    table = {}; means = {}
    for group in routes:
        table[group]={}
        for label in labels:
            data = [r for r in rows if r["clip"]==group and r["mode"]==label]
            if "psnr" not in data[0]:
                raise ValueError(label)
            values={k:np.mean([r[k] for r in data]) for k in ("psnr","crop8","ssim","mse")}
            values["pooled"]=10*np.log10(255**2/values["mse"])
            if data[0]["w2_sq"] is not None:
                values["w2_rmse"]=np.sqrt(np.mean([r["w2_sq"] for r in data]))
            if data[0]["fraction"] is not None:
                values["fraction"]=np.mean([r["fraction"] for r in data])
            table[group][label]=values
    for label in labels:
        means[label]={k:np.mean([table[g][label][k] for g in routes]) for k in table[routes[0]][label]}
    paired={}
    for label in labels:
        for ref in labels:
            if label==ref:
                continue
            ma, mb=means[label],means[ref]
            paired[f"{label}-{ref}"]={k:describe([table[g][label][k]-table[g][ref][k] for g in routes])
                                      for k in ma.keys()&mb.keys() if k!="fraction"}
    return dict(routes=table,mean=means,contrasts=paired)


def main():
    assert all(motion.read(FIRST/"validation.json")["alpha"][k]==.5 for k in ("first_guided_C","first_guided_S","first_blind"))
    guided, blind = [load_model(FIRST/(k+".pt")) for k in ("first_guided","first_blind")]
    legacy={(r["clip"],r["frame"]):r["metrics"] for r in motion.read(FIRST/"oracle-frames.json")}
    weights = dict(np.load(HERE/"matched-weights.npz"))
    ids = np.array(motion.read(FRESH/"design.json")["frame_ids"])
    cache={}; rows=[]; maxdiff=0.; eligible_count=0
    for clip,frame,raw,sharp,old_s,old_c,old in cases("transfer"):
        if clip not in cache:
            path=FRESH/"motion"/(clip+".npz")
            data=motion.load_streams(path)
            streams=command_streams(path)
            with np.load(path) as z:
                centers=z["reference_s"][ids]
                true=true_poses(z)[0][ids]
            assert np.max(abs(true-motion.truth(data,centers)))<1e-6
            poses={}; eligible={}
            for phase in motion.PHASES:
                pp,valid=predict(data,streams,centers,phase,weights)
                poses.update({phase+"_"+k:p for k,p in pp.items()})
                eligible[phase]=valid
            assert np.array_equal(eligible["pre"],eligible["close"]) and eligible["close"].sum()==14
            cache[clip]=(poses,true,eligible["close"])
        poses,true,valid=cache[clip]
        ix=int(np.flatnonzero(ids==frame)[0])
        eligible_count+=int(valid[ix])
        rays={k:v[ix] for k,v in poses.items()}
        rays.update(old_s=old_s,old_c=old_c,truth=true[ix])
        photon=cal.base_rgb(raw,True)
        imgs={"photon":photon,"blind":mix(photon,ex.restore(blind,photon,0*old_c,.02),.5)}
        for k,p in rays.items():
            imgs[k]=mix(photon,ex.restore(guided,photon,p,.02),.5)
        imgs["issued_tile"],fraction=choose(imgs["blind"],imgs["close_issued"],sharp,32)
        imgs["truth_tile"],true_frac=choose(imgs["blind"],imgs["truth"],sharp,32)
        for name,img in imgs.items():
            mm=metrics(img,sharp)
            if name in ("old_s","old_c","blind","truth","truth_tile","photon"):
                check=old["photon"] if name=="photon" else legacy[clip,frame][{"old_s":"S","old_c":"C"}.get(name,name)]
                err=abs(check["psnr"]-mm["psnr"]); maxdiff=max(maxdiff,err)
                assert err<1e-9,(clip,frame,name,err)
            geometr=w2(rays[name],true[ix]) if name in rays else None
            frac={"issued_tile":fraction,"truth_tile":true_frac}.get(name)
            rows.append(dict(clip=clip,frame=frame,history=bool(valid[ix]),mode=name,
                             **mm,w2_sq=geometr,fraction=frac))
        if frame==ids[-1]:
            print("scored",clip,flush=True)
    assert eligible_count==210 and len(rows)==225*13
    with (HERE/"frames.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    all_rows=summarize(rows)
    eligible=summarize([r for r in rows if r["history"]])
    stats=all_rows["mean"]
    fraction={k:(stats[k]["psnr"]-stats["old_c"]["psnr"])/(stats["truth"]["psnr"]-stats["old_c"]["psnr"])
              for k in ("close_gyro","close_s","close_issued","pre_issued")}
    motion.write(HERE/"results.json",dict(all=all_rows,complete=eligible,oracle_gap_fraction=fraction,
                                          n_frames=225,complete_frames=eligible_count,max_archive_error=maxdiff))


if __name__=="__main__":
    main()
