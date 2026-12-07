"""Re-render normal validation exposures while isolating the geometry between five nodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import multiprocessing
import numpy as np
from scipy.spatial.transform import Rotation
from study_data import HERE, FLAGS, predictor, save_json, write_rows
from development_inputs import DevelopmentInputs, roles
from crossed_exposures import setup, reference
from convergence_validation import compare
from data import noisy, read
import clearance

ROOT=HERE/"exposure-sampling"
NODES=np.arange(-2,3,dtype="f8")*.005
METHODS=("true5","true_clock","sensor5","sensor_clock","command5","command_clock","static")
def design():
    d=DevelopmentInputs("development_validation")
    for i in sorted({i for i,j in d.new_keys}):
        r=d.routes[i];path=ROOT/"sources"/(r.r["key"]+".npz")
        if path.is_file():continue
        path.parent.mkdir(parents=True,exist_ok=True)
        s=predictor("feature",-1)(r.s,r.c,r.g,FLAGS["off"])
        c=predictor("feature",-1)(r.s,r.c,r.g,FLAGS["on"])
        np.savez(path,true=r.truth,sensor=s,command=c,strength=r.strength)
    return [r for r in read(HERE/"maneuvers/routes.json") if r["family"] in roles()["development_validation"]]

def interpolate_matrix(samples,knots):
    # Piecewise-linear basis, including exact endpoint rows at shared nodes.
    return np.stack([np.interp(samples,knots,column) for column in np.eye(len(knots))],axis=1)

@lru_cache(maxsize=3)
def matrices(phase):
    # The camera runs at 30 Hz and the physics samples at 200 Hz. Exactly three relative phases occur.
    center=phase/3*.005
    times=center+NODES
    exposure_times=center+((np.arange(48)+.5)/48-.5)*.020
    knots=np.arange(int(np.floor(times.min()/.005+1e-10)),int(np.ceil(times.max()/.005-1e-10))+1)*.005
    sample=interpolate_matrix(times,knots);view=interpolate_matrix(exposure_times,knots)
    d3=np.diff(np.eye(len(knots)),n=3,axis=0)
    # Minimum third difference subject to exact reproduction of all five input poses.
    system=np.block([[d3.T@d3,sample.T],[sample,np.zeros((5,5))]])
    mapping=np.linalg.solve(system,np.vstack((np.zeros((len(knots),5)),np.eye(5))))[:len(knots)]
    np.testing.assert_allclose(sample@mapping,np.eye(5),rtol=0,atol=2e-12)
    return interpolate_matrix(exposure_times,times),view@mapping

def project(p,r,cp,cr):
    ray=np.array([[1.5,u,v] for u in (-.70,0,.70) for v in (-.4,0,.4)])
    world=cp+ray@cr.T
    vec=(world[None]-p[:,None])@r
    return -276*vec[:,:,1:]/vec[:,:,:1]

def render_route(route):
    key=route["key"];out=ROOT/"routes"/(key+".csv")
    if out.is_file():return
    trajectory,time,p,r,view=setup(route)
    recorded=reference(route)[0];outrows=[]
    with np.load(ROOT/"sources"/(key+".npz")) as z:
        true,sensor,command,strength=[z[name] for name in ("true","sensor","command","strength")]
    for j,center in enumerate(time):
        t,_=clearance.imaging.render.quadrature(time[j:j+1],20,48)
        pos,rot=trajectory(t[0]);points=project(pos,rot,p[j],r[j])
        clean=clearance.imaging.kernel(view,pos,rot)
        # Native rendering and noise must replay before interpreting the counterfactuals.
        np.testing.assert_array_equal(noisy(clean,route["scene"],j),recorded[j])
        at_nodes,rot_nodes=trajectory(center+NODES)
        p0=p[j]+true[j,:,:3]@r[j].T
        r0=r[j]@Rotation.from_rotvec(true[j,:,3:]).as_matrix()
        np.testing.assert_allclose(p0,at_nodes,rtol=0,atol=1e-7)
        np.testing.assert_allclose(r0,rot_nodes,rtol=0,atol=1e-7)
        phase=int(round((center/.005)*3))%3
        regular,clock=matrices(phase)
        for tag in METHODS:
            if tag=="static":
                pp=np.broadcast_to(p[j],pos.shape);rr=np.broadcast_to(r[j],rot.shape)
            else:
                poses=true if tag.startswith("true") else command if tag.startswith("command") else sensor
                values=(clock if tag.endswith("clock") else regular)@poses[j]
                pp=p[j]+values[:,:3]@r[j].T;rr=r[j]@Rotation.from_rotvec(values[:,3:]).as_matrix()
            rgb=clearance.imaging.kernel(view,pp,rr)
            delta=(clean-rgb)*255
            outrows.append(dict(family=route["family"],route=key,frame=j,phase=phase,method=tag,
                                strong=int(strength[j]>=4.37),render_mse=float(np.square(delta).mean()),
                                projected_mse=float(np.square(points-project(pp,rr,p[j],r[j])).sum(-1).mean())))
    write_rows(out,outrows)
    print(key,len(outrows),flush=True)

def summarize(entries):
    raw=[]
    for r in entries:
        with (ROOT/"routes"/(r["key"]+".csv")).open() as f:raw.extend(csv.DictReader(f))
    rows=[];effects=[]
    for group in ("all","strong","quiet","strong_aligned","strong_between"):
        subset=[r for r in raw if (group=="all" or (group=="quiet")== (r["strong"]=="0"))
                and (group!="strong_aligned" or r["phase"]=="0") and (group!="strong_between" or r["phase"]!="0")]
        scores={method:{(r["family"],r["route"],r["frame"]):float(r["render_mse"]) for r in subset if r["method"]==method} for method in METHODS}
        fam=sorted({r["family"] for r in subset})
        for method in METHODS:
            s=scores[method]
            projected=[np.mean([float(r["projected_mse"]) for r in subset if r["family"]==f and r["method"]==method]) for f in fam]
            rows.append(dict(group=group,method=method,frames=len(s),families=len(fam),render_mse=np.mean([np.mean([v for k,v in s.items() if k[0]==f]) for f in fam]),
                             projected_rms_px=np.sqrt(np.mean(projected))))
        for a,b in (("true5","true_clock"),("sensor5","sensor_clock"),("command5","command_clock"),("sensor5","command5"),("sensor_clock","command_clock"),("sensor5","true5")):
            # At exact alignment the two operators coincide, so do not divide roundoff by roundoff.
            if group=="strong_aligned" and a=="true5" and b=="true_clock":continue
            effects.append(dict(group=group,base=a,method=b,**compare(scores[a],scores[b])))
    write_rows(ROOT/"metrics.csv",rows);write_rows(ROOT/"gains.csv",effects)
    save_json(ROOT/"coverage.json",dict(frames=len(raw)//len(METHODS),routes=len(entries),native_noisy_replays=len(raw)//len(METHODS),families=len({r["family"] for r in raw})))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("all","smoke"));step=p.parse_args().phase
    entries=design()
    if step=="smoke":
        for i in range(3):matrices(i)
    else:
        with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as workers:list(workers.map(render_route,entries))
        summarize(entries)
        from followup_jobs import publish
        publish()
