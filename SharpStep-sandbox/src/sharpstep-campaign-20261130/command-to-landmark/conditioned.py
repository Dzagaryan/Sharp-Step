"""Compare a received future request with the conditional action prior available at the same tick."""
import argparse
import numpy as np
from response import HERE, capture
from observations import OFFSETS, angular, extra_yaw
from evaluate import load, train


def enrich(phase, data):
    for _,src,fam,specs in capture.jobs(phase):
        with np.load(HERE/"data"/phase/(fam+".npz")) as z:
            for (ms,dt), rows in data[fam].items():
                for r,branch in zip(rows,capture.BRANCHES):
                    p=f"{branch}_{ms}_{dt}_"
                    spec=specs[branch]
                    rec=capture.motion.packet(src/"physical"/spec["clip_id"])
                    q=rec["packet"]
                    cut, now, applied=map(float,(z[p+"cut"],z[p+"latest_source"],z[p+"actual_yaw"]))
                    end=cut+dt/1000
                    if ms>=0 or rec["sim_s"]>cut+1e-12:
                        for k in ("centered","replaced"):
                            r[k]=np.zeros_like(r["plan"])
                        r["dose"]=0.
                        r["wrong_dose"]=0.
                    else:
                        pure=r["base"][-1]-r["x"][:,6:8]*((end-now)*30)
                        def displacement(v):
                            mat=extra_yaw(now,end,max(cut,q["apply_sim_s"]),v-applied)
                            return angular(mat,pure)-pure
                        r0=displacement(q["yaw_rad_s"])
                        np.testing.assert_allclose(r["plan"],r0,atol=1e-6,rtol=0)
                        prior=np.mean([displacement(abs(applied)*v) for v in (-1,0,1)],axis=0)
                        r["centered"]=r["plan"]-prior
                        r["replaced"]=r["wrong"]-prior
                        r["dose"]=q["yaw_rad_s"]
                        other=capture.BRANCHES[(capture.BRANCHES.index(branch)+1)%3]
                        fake=capture.motion.packet(src/"physical"/specs[other]["clip_id"])
                        r["wrong_dose"]=fake["packet"]["yaw_rad_s"] if fake["sim_s"]<=cut+1e-12 else 0.


def head(rows, key):
    # Fit a signed, state-dependent command response. The regressor has no intercept
    # in command space, and returns exactly zero for an absent/expected packet.
    features, labels, weights=[],[],[]
    for g in rows:
        for r in g[key]:
            xx=r["x"]
            dose=r["dose"]
            dz=np.column_stack((np.ones(len(xx)),(xx[:,:2]-[191.5,107.5])/100.,xx[:,11:23],
                                xx[:,23:47],xx[:,47:51]/100.))*dose
            features.append(dz)
            labels.append(r["goal"]-r["base"][-1])
            weights.extend([1./(len(rows)*3*len(xx))]*len(xx))
    x,y,w=np.concatenate(features),np.concatenate(labels),np.array(weights)
    scale=np.sqrt((x*x*w[:,None]).sum(0)).clip(.001)
    a=np.clip(x/scale,-8,8)
    coef=np.linalg.solve(a.T@(a*w[:,None])+.20*np.eye(a.shape[1]),a.T@(y*w[:,None]))
    return dict(scale=scale.tolist(),coef=coef.tolist())


def predict(r, method, weights, response):
    x=r["x"]
    w={k:np.asarray(v) for k,v in weights.items()}
    ridge=r["base"][-1]+w["ym"]+np.clip((x-w["xm"])/w["scale"],-8,8)@w["w"]
    baselines=dict(zip(("hold","visual","gyro_visual","current_yaw"),r["base"]))
    baselines["ridge"]=ridge
    current=baselines[method]
    row=np.column_stack((np.ones(len(x)),(x[:,:2]-[191.5,107.5])/100.,x[:,11:23],x[:,23:47],x[:,47:51]/100.))
    def learned(dose):
        return np.clip(row*dose/np.array(response["scale"]),-8,8)@np.array(response["coef"])
    outputs=dict(sensor=current, absolute=current+r["plan"], centered=current+r["centered"],
                 wrong=current+r["replaced"], learned=current+learned(r["dose"]),
                 learned_wrong=current+learned(r["wrong_dose"]))
    return {k:np.array([e.mean(),np.quantile(e,.95)]) for k,v in outputs.items()
            for e in [np.linalg.norm(v-r["goal"],axis=1)/2]}


def main(phase):
    data,h=load(phase); enrich(phase,data)
    base=capture.motion.read(HERE/"selection.json")
    filename=HERE/"conditional-weights.json"
    settings={} if phase=="dev" else capture.motion.read(filename)
    report={}
    for dt in h:
        for ms in OFFSETS:
            key=(ms,dt); tag=f"{ms}_{dt}"
            if phase=="dev":
                settings[tag]=head(list(data.values()),key)
            by={}
            for fam,g in data.items():
                tr=[others for f,others in data.items() if f!=fam]
                sensor=train(tr,key) if phase=="dev" else base[tag]["model"]
                response=head(tr,key) if phase=="dev" else settings[tag]
                rows=[predict(r,base[tag]["selected"],sensor,response) for r in g[key]]
                by[fam]={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
            values={k:np.array([f[k] for f in by.values()]) for k in next(iter(by.values()))}
            d=np.random.default_rng(6719223).integers(len(by),size=(20000,len(by)))
            comp={}
            for a,b in (("centered","sensor"),("centered","wrong"),("learned","sensor"),
                        ("learned","learned_wrong"),("absolute","sensor")):
                delta=values[b]-values[a]
                comp[a+"-"+b]=dict(gain=delta.mean(0).tolist(),ci=np.quantile(delta[d].mean(1),[.025,.975],axis=0).T.tolist())
            report[tag]=dict(contrasts=comp,means={k:v.mean(0).tolist() for k,v in values.items()},families=by)
            print(tag,"center",round(comp["centered-sensor"]["gain"][0],3),"learned", round(comp["learned-sensor"]["gain"][0],3))
    if phase=="dev":
        capture.motion.write(filename,settings)
    capture.motion.write(HERE/("conditional-"+phase+".json"),report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["dev","transfer","fresh"])
    main(p.parse_args().phase)
