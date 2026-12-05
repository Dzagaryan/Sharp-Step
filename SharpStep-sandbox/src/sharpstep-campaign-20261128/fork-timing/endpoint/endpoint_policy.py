"""Train matched pre-acquisition selectors and score both finite observation windows."""
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from selector import PENALTIES,bound_actions,choose,describe,dump,fit,picked


def load(split):
    groups={}
    for path in sorted((HERE/"measurements"/split).glob("*.npz")):
        with np.load(path) as z:
            groups[path.stem]=dict(z)
    assert len(groups)=={"train":12,"test":18}[split]
    return groups


def train():
    groups=load("train")
    all_weights={}
    selection={}
    for n in (3,12):
        for d in groups.values():
            d["correct"]=-d["epe"+str(n)]
        for mode in ("sensor","command"):
            cmd=mode=="command"
            scores=[]
            for penalty in PENALTIES:
                vals=[]
                for k,g in groups.items():
                    weights=fit([v for other,v in groups.items() if other!=k],cmd,penalty)
                    vals.append(picked(g["correct"],choose(g,cmd,weights)).mean())
                scores.append(float(np.mean(vals)))
            best=PENALTIES[int(np.argmax(scores))]
            key=mode+str(n)
            selection[key]=dict(grid=PENALTIES,held_out_negative_epe=scores,penalty=best)
            for name,v in fit(groups.values(),cmd,best).items():
                all_weights[key+"_"+name]=v
    np.savez(HERE/"models.npz",**all_weights)
    dump(HERE/"validation.json",selection)


def evaluate():
    groups=load("test")
    with np.load(HERE/"models.npz") as z:
        weights=dict(z)
    rows={}
    all_decisions={}
    for k,g in groups.items():
        choices={name:np.full((3,8),i) for i,name in enumerate(("early","middle","late"))}
        for n in (3,12):
            for mode in ("sensor","command"):
                key=mode+str(n)
                w={m:weights[key+"_"+m] for m in ("mean","scale","weights","bias")}
                choices[key]=choose(g,mode=="command",w)
                if mode=="command":
                    for sh in (1,2):
                        choices[key+"wrong"+str(sh)]=choose(g,True,w,shift=sh)
                else:
                    np.testing.assert_array_equal(choices[key],np.broadcast_to(choices[key][0],(3,8)))
            for split in ("cross","seen"):
                for kind in ("common","branch"):
                    choices[split+kind+str(n)]=bound_actions(-g["epe"+str(n)],kind=="common",split=="cross")
        rows[k]={}
        for arm,idx in choices.items():
            rows[k][arm]={}
            for n in (3,12):
                for m in ("epe","held","valid","n"):
                    name=m+str(n)
                    rows[k][arm][name]=float(picked(g[name],idx).mean())
            rows[k][arm]["single_psnr"]=float(picked(g["psnr"],idx).mean())
            rows[k][arm]["choice_count"]=np.bincount(idx.ravel(),minlength=3).tolist()
        for n in (3,12):
            a="command"+str(n)
            rows[k][a+"wrong"]={m:.5*(rows[k][a+"wrong1"][m]+rows[k][a+"wrong2"][m])
                                for m in rows[k][a] if m!="choice_count"}
        all_decisions[k]={a:v.tolist() for a,v in choices.items()}
    pairs=[("command12","sensor12"),("command12","command12wrong"),("command3","sensor3"),
           ("command12","command3"),("sensor12","sensor3")]
    for n in (3,12):
        for phase in ("early","middle","late"):
            pairs.append(("command"+str(n),phase))
        for how in ("cross","seen"):
            pairs.extend([(how+"branch"+str(n),how+"common"+str(n)),(how+"branch"+str(n),"sensor"+str(n))])
    contrasts={}
    for a,b in pairs:
        contrasts[a+"-"+b]={}
        for name in ("epe3","held3","epe12","held12","single_psnr"):
            sign=-1 if name.startswith("epe") else 1
            contrasts[a+"-"+b][name]=describe([sign*(v[a][name]-v[b][name]) for v in rows.values()])
    dump(HERE/"results.json",dict(families=rows,contrasts_gain=contrasts))
    dump(HERE/"decisions.json",all_decisions)


if __name__=="__main__":
    if sys.argv[1]=="train":
        train()
    elif sys.argv[1]=="test":
        evaluate()
    else:
        raise ValueError(sys.argv[1])
