"""Motor and optical coordinates, plus actual same-prefix evidence from each joint actuator."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Slerp,Rotation

H=Path(__file__).resolve().parent;B=H.parent/"north-star-wide-adc-servo-integration-dev-v1"
sys.path.insert(0,str(B))
from camera import marker
from world import geometry,make_view
cv2.setNumThreads(1)
def load(p):return json.loads(p.read_text())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def dc(a,b):
    m=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y];return dict(first=(m[0] if m else None),different=len(m),length=len(a))
def mean(v):return float(np.mean(v)) if v else None
def p95(v):
    val=float(np.quantile([np.inf if x is None else x for x in v],.95,method="inverted_cdf"));return val if np.isfinite(val) else None
def run(out):
    d=load(H/"design.json");allroutes={};prefixes={};overall={}
    for spec in d["clips"]:
        rid=spec["clip_id"];view=make_view(d,spec["scene_seed"]);view.lens[:2]=d["wide_fx_px"];arms={};times={}
        for arm in d["arms"]:
            case=H/"cases"/(rid+"-"+arm);score=load(out/"scores"/(case.name+".json"));ev=load(case/"events.json")
            use={v["selected"]:v for v in ev["acts"] if v["selected"] is not None};clock=load(case/"ingress.json")
            with np.load(case/"physics/trajectory.npz") as z,np.load(case/"physical-target.npz") as a,np.load(case/"actors.npz") as motor,np.load(case/"vision/frames.npz") as image:
                tt=z["time_s"];center=image["centers_s"];pos=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0];obj=a["measured_xyz"];rgba=image["enhanced"];raw=image["raw"]
                rot=Slerp(tt,Rotation.from_quat(q[:,[1,2,3,0]]))
                times[arm]={key:[digest(row) for row in vec] for key,vec in {"raw_action_12":motor["raw_actor"],"issued_12":motor["joint_target"],"body_request":motor["body_request"],"body_pose":np.c_[pos,q],"raw_rgb":raw,"enhanced":rgba}.items()}
                times[arm]["selected_motor_ticks"]=[use[i]["tick"] if i in use else None for i in range(len(center))]
                def projected(t):
                    interp=lambda v:np.array([np.interp(t,tt,x) for x in v.T])
                    geometry(d,view,interp(obj));view.paint(interp(pos),rot(t).as_matrix());xs=np.where(view.ids==3)[1]
                    return dict(u=None if len(xs)==0 else float(xs.mean()),area=len(xs))
                frames=[]
                for i,f in enumerate(score["frames"]):
                    lc=projected(center[i]);u=marker(rgba[i]);u=None if u is None else u[0]
                    used=use.get(i);ac=None if used is None else projected(used["sim"])
                    visible=lc["area"]>=25
                    center_ok=bool(visible and u is not None and abs(u-lc['u'])<=16 and used is not None)
                    assert center_ok==f["correct"]
                    use_ok=bool(ac is not None and ac["area"]>=25 and u is not None and abs(u-ac['u'])<=16)
                    assert use_ok==f["at_use_correct"]
                    frames.append(dict(i=i,detected_u=u,center=lc,used=ac,common_ms=f['common_ms'],own_ms=f['observed_ms'],frame_tick=f['motor_tick'],center_correct=center_ok,use_correct=use_ok,timely=f['at_use_correct_timely'],
                       use_error=None if ac is None or ac['area']<25 or u is None else abs(u-ac['u']),
                       center_error=None if not visible or u is None else abs(u-lc['u'])))
                outframes=out/"coords";outframes.mkdir(parents=True,exist_ok=True)
                (outframes/(case.name+".json")).write_text(json.dumps(frames,indent=2)+"\n")
            summary={}
            for label,rows in [("first60",frames[:60]),("tail12",frames[60:]),("all72",frames)]:
                summary[label]=dict(n=len(rows),receipts=sum(f["frame_tick"] is not None for f in rows),center_correct=sum(f["center_correct"] for f in rows),
                    use_correct=sum(f["use_correct"] for f in rows),timely=sum(f["timely"] for f in rows),
                    common_p95_ms=p95([f['common_ms'] for f in rows]),own_p95_ms=p95([f['own_ms'] for f in rows]),
                    center_error_px=mean([f["center_error"] for f in rows if f['center_error'] is not None]),use_error_px=mean([f["use_error"] for f in rows if f['use_error'] is not None]))
            arms[arm]=dict(bands=summary,triggers=score['triggers'],qualified=score['qualified'],geometry=score['geometry'],decision_p95_ms=score['decision_p95_ms'],fps=score['fps'],rtf=score['rtf'],debt95_ms=score['p95_debt'],period95_ms=score['p95_period'],end_debt_ms=score['end_debt'],sensor=clock['telemetry_invocations'],targets=clock['command_copies'])
        allroutes[rid]=arms;prefixes[rid]={}
        for a,b in itertools.combinations(d['arms'],2):
            va,vb=times[a],times[b];pair={k:dc(va[k],vb[k]) for k in va}
            pair['primary_motor_tick']=dc(va['selected_motor_ticks'][:60],vb['selected_motor_ticks'][:60])
            prefixes[rid][a+' vs '+b]=pair
    for arm in d['arms']:
        sets=[v[arm] for v in allroutes.values()]
        overall[arm]={k:{metric:sum(v['bands'][k][metric] for v in sets) for metric in ('n','receipts','center_correct','use_correct','timely')} for k in sets[0]['bands']}
    (out/'results.json').write_text(json.dumps(dict(routes=allroutes,prefixes=prefixes,counts=overall),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);run(p.parse_args().out)
