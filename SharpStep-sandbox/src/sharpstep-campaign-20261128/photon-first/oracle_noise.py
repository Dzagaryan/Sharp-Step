"""Separate errors in the window trajectory from limitations of a local RGB decoder."""
import json
import numpy as np
from scipy.stats import t
from experiment_noise import FRESH,HERE,cal,cases,ex,load_model,mix,write_json
from restoration_gs import true_poses


def choose(base,other,target,size):
    h,w=base.shape[:2]
    error=(other.astype("f8")-target)**2 - (base.astype("f8")-target)**2
    totals=error.sum(2)
    blocks=np.add.reduceat(np.add.reduceat(totals,np.arange(0,h,size),axis=0),np.arange(0,w,size),axis=1)
    mask=blocks<0
    pixels=mask.repeat(size,axis=0).repeat(size,axis=1)[:h,:w]
    out=np.where(pixels[...,None],other,base)
    assert np.mean((out.astype("f8")-target)**2)<=np.mean((base.astype("f8")-target)**2)+1e-9
    return out,float(pixels.mean())


def main():
    guided=load_model(HERE/"first_guided.pt"); blind=load_model(HERE/"first_blind.pt")
    validation=json.loads((HERE/"validation.json").read_text())["alpha"]
    assert all(validation[k]==.5 for k in ("first_guided_C","first_guided_S","first_blind"))
    measured={(r["clip"],r["frame"]):r["metrics"] for r in json.loads((HERE/"frames.json").read_text())}
    rows=[]; last=None
    for clip,i,raw,ref,s,c,_ in cases("transfer"):
        if clip!=last:
            with np.load(FRESH/"motion"/f"{clip}.npz") as z:
                truth=true_poses(z)[0]
            last=clip
        photon=cal.base_rgb(raw,True)
        preds={"blind":mix(photon,ex.restore(blind,photon,0*c,.02),.5)}
        for name,pose in (("C",c),("S",s),("zero",0*c),("truth",truth[i]),("wrong",truth[(i+75)%150])):
            preds[name]=mix(photon,ex.restore(guided,photon,pose,.02),.5)
        fractions={}
        for name in ("C","truth"):
            for mode,tile in (("frame",384),("tile",32)):
                key=name+"_"+mode
                preds[key],fractions[key]=choose(preds["blind"],preds[name],ref,tile)
        metrics={}
        for k,img in preds.items():
            db,ssim=ex.metrics(img,ref)
            metrics[k]=dict(psnr=db,ssim=ssim,mse=float(np.mean((img.astype("f8")-ref)**2)))
        for name,key in (("blind","first_blind"),("C","first_guided_C"),("S","first_guided_S")):
            assert abs(metrics[name]["psnr"]-measured[(clip,i)][key]["psnr"])<1e-9
        rows.append(dict(clip=clip,frame=i,fraction_guided=fractions,metrics=metrics))
    assert len(rows)==225
    write_json(HERE/"oracle-frames.json",rows)
    groups=sorted({r["clip"] for r in rows})
    means={}
    for g in groups:
        subset=[r for r in rows if r["clip"]==g]
        means[g]={}
        for k in rows[0]["metrics"]:
            n=[r["metrics"][k] for r in subset]
            means[g][k]={m:float(np.mean([x[m] for x in n])) for m in ("psnr","ssim","mse")}
            means[g][k]["pooled"]=float(10*np.log10(255**2/means[g][k]["mse"]))
    out={}
    for a,b in (("truth","C"),("truth","wrong"),("truth","zero"),("truth","blind"),("zero","blind"),
                ("C_frame","blind"),("C_tile","blind"),("truth_frame","blind"),("truth_tile","blind")):
        stats={}
        for m in ("psnr","pooled","ssim"):
            v=np.array([means[g][a][m]-means[g][b][m] for g in groups])
            half=t.ppf(.975,len(groups)-1)*v.std(ddof=1)/np.sqrt(len(groups))
            stats[m]=dict(delta=v.mean(),ci95=[v.mean()-half,v.mean()+half],positive_routes=int((v>0).sum()))
        out[a+"-"+b]=stats
    fractions={k:float(np.mean([v["fraction_guided"][k] for v in rows])) for k in rows[0]["fraction_guided"]}
    write_json(HERE/"oracle-results.json",dict(routes=means,comparisons=out,pixel_fraction_guided=fractions))


if __name__=="__main__":
    main()
