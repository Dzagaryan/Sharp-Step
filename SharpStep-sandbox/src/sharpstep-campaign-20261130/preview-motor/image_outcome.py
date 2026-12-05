"""After the native action, draw the actual GS8 frame and give the matcher only its promised strip."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import os
import sys
import cv2
import numpy as np
from controller import H,read,view,images,pose_query
sys.path.insert(0,str(H))
from evaluate import D,MODE,DOSES,WIDTHS,est,write
from observations import rays,project,mirror_at
cv2.setNumThreads(1)
def lane(payload):
    core,items=payload;os.sched_setaffinity(0,{core})
    for s in items:measure(s)
def measure(s):
    out=D/'readout';out.mkdir(exist_ok=True);key=s['clip_id'];dest=out/(key+'.json')
    if dest.exists():return
    b=s['packet']['apply_sim_s'];goal=b+.035;rows=[]
    for mode in MODE:
        path=D/'runs'/key/mode;x=read(path/'decision.json')
        with np.load(path/'physics/trajectory.npz') as z:
            query=pose_query(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
        cam=view(s,query,b);readout=x['readout'];xy=np.array([readout['anchor_xy']]);pc,rc=query(np.array([readout['source_s']]));cam.paint(pc[0],rc[0])
        world=(rays(xy)*mirror_at(cam.depth,xy)[:,None])@rc[0].T+pc[0]
        p,r=query(np.array([goal]));cam.paint(p[0],r[0]);ray=(world-p[0])@r[0];truth=project(ray);ref=truth[0]
        visible=bool(ray[0,0]>.02 and 1<=ref[0]<382 and 1<=ref[1]<214 and abs(mirror_at(cam.depth,truth)[0]-ray[0,0])<=max(.025,.03*ray[0,0]))
        future=images(cam,query,goal,170,s['scene_seed']+411223)
        with np.load(path/'optical-prefix.npz') as zz:before=zz['frame'+str(max(int(t[5:]) for t in zz.files))]
        uv=x['tracking']['last_xy'];patch=cv2.getRectSubPix(before,(5,15),tuple(map(float,uv)))
        blob={}
        for width in (*WIDTHS,384):
            center=int(np.rint(readout['target_xy'][0]));left=int(np.clip(center-width//2,0,384)) if width!=384 else 0;right=int(np.clip(center+(width+1)//2,0,384)) if width!=384 else 384
            roi=future[:,left:right];accepted=False;best=None;score=None
            if x['tracking']['seen'] and patch.std()>1e-3 and roi.shape[1]>=5:
                vals=cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED);_,score,_,xy2=cv2.minMaxLoc(vals)
                best=[xy2[0]+left+2,xy2[1]+7];accepted=bool(score>=.65)
            accurate=bool(accepted and visible and np.linalg.norm(np.array(best)-ref)<=3.)
            blob[str(width)]=dict(accepted=accepted,accurate=accurate,best=best,correlation=score)
        rows.append(dict(dose=x['delta'],truth=ref.tolist(),visible=visible,votes=x['votes'],measured=blob))
        cv2.imwrite(str(out/(key+'-'+mode+'.png')),future)
    write(dest,rows)
def aggregate(des):
    families={};methods=read(D/'results.json')['means'].keys()
    geometry={r['key']:r for r in read(D/'audit/branch-results.json')}
    for s in des['clips']:
        cases=read(D/'readout'/(s['clip_id']+'.json'));f=families.setdefault(s['family'],[]);table={};g=geometry[s['clip_id']]
        for j,k in enumerate(MODE):
            np.testing.assert_allclose(cases[j]['truth'],np.array(g['trace']['xy_by_dose'])[j,3],atol=1e-6)
        for m in methods:
            row=cases[g['arm'][m]]
            table[m]=[row['measured'][str(w)] for w in (*WIDTHS,384)]
        f.append(table)
    summary={};diff={}
    for m in methods:
        summary[m]=[];diff[m]=[]
        for j in range(4):
            flags=[[r[m][j] for r in ff] for ff in families.values()]
            correct=int(sum(v['accurate'] for f in flags for v in f));accepted=int(sum(v['accepted'] for f in flags for v in f))
            gains=[100*np.mean([float(r['plan'][j]['accurate'])-float(r[m][j]['accurate']) for r in ff]) for ff in families.values()]
            diff[m].append(est(gains));summary[m].append(dict(correct=correct,wrong=accepted-correct,missing=90-accepted,n=90))
    write(D/'readout-results.json',dict(widths=[*WIDTHS,384],results=summary,plan_minus_comparator_pp=diff))
if __name__=='__main__':
    des=read(D/'design.json')
    if sys.argv[1]=='measure':
        cores=[int(n) for n in os.environ.get('SHARPSTEP_PREVIEW_OPTICS_CORES','2,4,6,7').split(',')]
        with ProcessPoolExecutor(len(cores)) as ex:list(ex.map(lane,[(c,des['clips'][j::len(cores)]) for j,c in enumerate(cores)]))
    else:aggregate(des)
