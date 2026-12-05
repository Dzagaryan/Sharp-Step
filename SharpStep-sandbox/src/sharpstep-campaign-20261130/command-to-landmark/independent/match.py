"""Update the earlier predictions with the newly delivered, physically integrated target frame."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
from score import HERE, enrolled
from response import capture
from observations import images, visual_pair, measured_rotation, angular


def coordinates(x, base, dose, sensor, response):
    w={k:np.asarray(v) for k,v in sensor.items()}
    est=base+w["ym"]+np.clip((x-w["xm"])/w["scale"],-8,8)@w["w"]
    tab=np.column_stack((np.ones(len(x)),(x[:,:2]-[191.5,107.5])/100.,x[:,11:23],x[:,23:47],x[:,47:51]/100.))
    return est,est+np.clip(tab*dose/np.array(response["scale"]),-8,8)@np.array(response["coef"])


def track(a,b,uv,guess,level):
    kw=dict(winSize=(15,15),maxLevel=level,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
    seed=uv.astype("f4")[:,None,:].copy()
    g=None if guess is None else guess.astype("f4")[:,None,:].copy()
    forward,ok,_=cv2.calcOpticalFlowPyrLK(a,b,seed,g,**kw,flags=0 if g is None else cv2.OPTFLOW_USE_INITIAL_FLOW)
    back,bok,_=cv2.calcOpticalFlowPyrLK(b,a,forward,seed.copy(),**kw,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    keep=ok[:,0].astype(bool)&bok[:,0].astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=1.5)
    return forward[:,0],keep


def work(job):
    _,src,name,specs=job
    path=HERE/"matches"/(name+".json")
    if path.exists():
        return name
    select=capture.motion.read(HERE.parent/"selection.json")["-20_55"]
    assert select["selected"]=="ridge"
    weights=capture.motion.read(HERE.parent/"conditional-weights.json")["-20_55"]
    official=capture.motion.read(HERE.parent/"conditional-fresh.json")["-20_55"]["families"][name]
    records=[];check=[]
    with np.load(HERE.parent/"data/fresh"/(name+".npz")) as z:
        for j,b in enumerate(capture.BRANCHES):
            spec=specs[b]
            directory=src/"physical"/spec["clip_id"]
            packet=capture.motion.packet(directory)
            wrong=capture.motion.packet(src/"physical"/specs[capture.BRANCHES[(j+1)%3]]["clip_id"])
            apply=packet["packet"]["apply_sim_s"]
            cut,at=apply-.020,apply+.035
            query,cs,*_=capture.geometry(src,spec)
            last=int(np.flatnonzero(cs+.012<=cut+1e-10)[-1])
            p0,r0=query(np.array([apply-.15]))
            cam=capture.render.Renderer.from_pose(p0[0],r0[0],spec["scene_seed"],True)
            cam.call=capture.fast_sharp()
            recent=[images(cam,query,cs[i],i,spec["scene_seed"]+411223) for i in (last-1,last)]
            target=images(cam,query,at,37001,spec["scene_seed"]+411223)
            uv,past,valid_lookup=visual_pair(*recent)
            p=f"{b}_-20_55_"
            np.testing.assert_array_equal(uv,z[p+"xy"])
            visible=z[p+"valid"];goal=z[p+"goal"]
            sensor,plan=coordinates(z[p+"x"],z[p+"base"][-1],packet["packet"]["yaw_rad_s"],select["model"],weights)
            _,fake=coordinates(z[p+"x"],z[p+"base"][-1],wrong["packet"]["yaw_rad_s"],select["model"],weights)
            obs=capture.motion.load_streams(directory/"physics/trajectory.npz",0)
            clock,w=obs["time_s"],obs["imu"][:,:3]
            latest=measured_rotation(clock,w,cs[last],at,at+.004)
            prior=measured_rotation(clock,w,cs[last-1],cs[last],at+.004)
            residual=uv-angular(prior,past)
            residual[~valid_lookup]=0
            close=angular(latest,uv)+residual*(at-cs[last])*30
            d,_=cv2.phaseCorrelate(recent[-1].astype("f4"),target.astype("f4"),cv2.createHanningWindow((384,216),cv2.CV_32F))
            guesses=dict(stock=None, sensor=sensor, plan=plan, wrong=fake, close=close, phase=uv+np.array(d))
            check.append(np.mean(np.linalg.norm(plan[visible]-goal[visible],axis=1))/2)
            arms={}
            for level in (0,1,3):
                for m,g in guesses.items():
                    tic=time.perf_counter_ns()
                    xy,ok=track(recent[-1],target,uv,g,level)
                    elapsed=(time.perf_counter_ns()-tic)/1e6
                    err=np.linalg.norm(xy-goal,axis=1)/2.
                    verified=(ok&visible&(err<=.75))
                    safe=np.where(ok[visible],np.clip(err[visible],0,2),2.)
                    arms[f"{m}-{level}"]=dict(epe=float(safe.mean()),ret=float(verified[visible].mean()*100),
                         false=int((ok&~visible).sum()),time_ms=elapsed,false_den=int((~visible).sum()))
            records.append(dict(branch=b,total=len(uv),visible=int(visible.sum()),methods=arms))
    np.testing.assert_allclose(np.mean(check),official["learned"][0],rtol=0,atol=1e-8)
    path.parent.mkdir(exist_ok=True)
    capture.motion.write(path,dict(family=name,branches=records))
    return name


def aggregate():
    records=[capture.motion.read(p) for p in sorted((HERE/"matches").glob("*.json"))]
    assert len(records)==36
    keys=records[0]["branches"][0]["methods"].keys()
    vals={m:np.array([np.mean([[r["methods"][m]["epe"],r["methods"][m]["ret"]]
                              for r in f["branches"]],axis=0) for f in records]) for m in keys}
    draw=np.random.default_rng(889103).integers(36,size=(20000,36))
    comps={}
    for k in vals:
        for base in vals:
            if not k.startswith("plan") or k==base:
                continue
            diff=(vals[k]-vals[base])*[-1,1]
            comps[k+"-"+base]=dict(gain=diff.mean(0).tolist(),ci=np.quantile(diff[draw].mean(1),[.025,.975],axis=0).T.tolist())
    capture.motion.write(HERE/"match-results.json",dict(means={k:v.mean(0).tolist() for k,v in vals.items()},
                                                        comparisons=comps))


if __name__=="__main__":
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(5) as pool:
        for family in pool.map(work,enrolled("fresh")):
            print("matched",family,flush=True)
    aggregate()
