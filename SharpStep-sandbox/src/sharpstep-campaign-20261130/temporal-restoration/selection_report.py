from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def table(phase,light):
    bank={}
    for path in sorted((HERE/"development"/phase).glob("*/"+str(light)+".json")):
        windows=read(path)["windows"]
        if not windows:
            continue
        for method in next(iter(windows.values())):
            for tr in ("standard","gaussian"):
                vals=[]
                for row in windows.values():
                    rec=row[method]
                    v=rec["tracks"][tr]["all"]
                    vals.append([*rec["rgb"]["db"],v["epe"],v["ret"]])
                bank.setdefault(method+"-"+tr,[]).append(np.mean(vals,axis=0))
    assert all(len(v)=={"train":30,"val":15}[phase] for v in bank.values())
    return {m:np.array(v) for m,v in bank.items()}


def control(keys,means):
    return dict(rgb=max(keys,key=lambda m:means[m][0]),track=min(keys,key=lambda m:means[m][2]),
                retention=max(keys,key=lambda m:means[m][3]))


def main(phase):
    saved=HERE/"selection.json"
    choices={} if phase=="train" else read(saved)
    scores={}
    for light in (50,200,1000):
        bank=table(phase,light)
        means={k:v.mean(0) for k,v in bank.items()}
        singles=[k for k in bank if "-single-" in k]
        pairs=[k for k in bank if "-pair-" in k]
        if phase=="train":
            base=control(singles,means)
            simple=control(singles+pairs,means)
            rgb=means[base["rgb"]]
            ret=means[base["retention"]][3]
            # Require both NI image guards for selecting a functional output.
            eligible=[k for k,v in means.items() if np.all(v[:2]>=rgb[:2]-.10) and v[3]>=ret-3]
            if not eligible:
                eligible=[base["track"]]
            good=min(eligible,key=lambda k:means[k][2])
            # Sensitivity with a short shutter (at most 8 ms), alongside separate eligibility checks.
            short=[k for k in bank if int(k.split("-")[0])<=8]
            choices[str(light)]=dict(single=base,pair=simple,joint=good,rgb=max(bank,key=lambda k:means[k][0]),
                                    short_rgb=max(short,key=lambda k:means[k][0]),short_track=min(short,key=lambda k:means[k][2]))
        sel=choices[str(light)]
        ans={}
        refs={"single":singles,"pair":singles+pairs}
        for k in ("joint","rgb","short_rgb","short_track"):
            m=sel[k]; n=len(bank[m])
            draw=np.random.default_rng(29112071).integers(n,size=(12000,n))
            obs={}
            for group,keys in refs.items():
                # Compare to the strongest available arm per metric. Bootstrap means
                # then minimize, including choice uncertainty and correlated competitors.
                delta=np.stack([(bank[m]-bank[b])*[1,1,-1,1] for b in keys],axis=1)
                bs=np.vstack([delta[idx].mean(1).min(1) for idx in np.array_split(draw,12)])
                obs[group]=dict(worst=delta.mean(0).min(0).tolist(),ci=np.quantile(bs,[.025,.975],axis=0).T.tolist())
            ans[k]=dict(arm=m,mean=means[m].tolist(),comparisons=obs)
        scores[str(light)]=dict(means={k:v.tolist() for k,v in means.items()},choices=ans)
        print(light,[(k,a["arm"],np.round(a["comparisons"]["single"]["worst"],3)) for k,a in ans.items()])
    if phase=="train":
        saved.write_text(json.dumps(choices,indent=1)+"\n")
    (HERE/(phase+"-results.json")).write_text(json.dumps(scores,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1])
