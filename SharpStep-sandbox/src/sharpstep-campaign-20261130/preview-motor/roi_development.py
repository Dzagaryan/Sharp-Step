import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from authority import OLD,data,qpose,score_pt
from controller import H,read,view
from observations import rays,project,mirror_at
from roi import context,classify
def dataset(s,z):
    cut=s['packet']['apply_sim_s']-.020;t=z['time_s'];indices=np.flatnonzero(t<=cut+1e-9)
    source=[(t[i],z['camera_position_m'][0,i],z['camera_orientation_wxyz'][0,i]) for i in indices]
    tele=[(t[i],z['imu'][0,i,:3],z['imu'][0,i,3:],z['joints'][0,i,:12],z['joints'][0,i,12:],z['contacts_n'][0,i]) for i in indices]
    actual=float(z['body_command_m_s_rad_s'][0,np.searchsorted(z['body_command_available_s'],cut+1e-9,'right')-1,2])
    ctx=context(s,source,tele,cut,actual);heads,meta=classify(s,cut,actual,tele,ctx,s['packet'])
    q=qpose(z);p,r=q(np.array([ctx['anchor_s']]));cam=view(s,q,cut+.020);cam.paint(p[0],r[0]);dep=mirror_at(cam.depth,ctx['start']);world=(rays(ctx['start'])*dep[:,None])@r[0].T+p[0]
    return ctx,heads,meta,world,cam,actual
def main():
    docs=read(OLD/'design.json');rows=[]
    for s in docs['clips']:
        key=s['clip_id'];b=s['packet']['apply_sim_s'];cut=b-.020
        z=data(OLD/'physical'/key);ctx,heads,meta,world,cam,u=dataset(s,z)
        loc={};visible={}
        for m in ('zero','minus','plus'):
            trace=z if m=='zero' else data(H/'authority'/key/m)
            x,see=score_pt(world,cam,qpose(trace),b+.035)
            loc[m]=x[0].tolist();visible[m]=bool(see[0])
        rows.append(dict(key=key,family=s['family'],branch=s['branch'],seen=ctx['seen'],rois=ctx['rois'],source=ctx['start'][0].tolist(),anchor=ctx['anchor_s'],
           loc=loc,visible=visible,heads=heads,old=u,new=s['packet']['yaw_rad_s'],at=b,source_age=b+.035-ctx['anchor_s']))
    modes=['zero','minus','plus'];loss={}
    for m in ['cv','imu']:
        loss[m]=np.mean([abs(r['loc']['zero'][0]-r['rois'][m][0])/2 for r in rows])
    chosen=min(loss,key=loss.get)
    u=np.array([[r['old']*r['source_age'],r['new']*.035] for r in rows])
    y=np.array([r['loc']['zero'][0]-r['rois'][chosen][0] for r in rows])
    ff=np.linalg.solve(u.T@u+.001*np.eye(2),u.T@y)
    gain=np.median([(r['loc']['plus'][0]-r['loc']['minus'][0])/.6 for r in rows])
    families={}
    for r in rows:
        ref=r['rois'][chosen][0];true=np.array([r['loc'][m][0] for m in modes]);delta=gain*np.array([0.,-.30,.30])
        e=np.abs(true-ref)/2
        predicted={k:v-ref for k,v in r['heads'].items()};predicted['feedforward']=float(ff@np.array([r['old']*r['source_age'],r['new']*.035]))
        pick={k:int(np.argmin(abs(v+delta))) for k,v in predicted.items()};pick['neutral']=0
        r.update(selected_roi=ref,errors=e.tolist(),arms={k:[modes[i],float(e[i])] for k,i in pick.items()})
        families.setdefault(r['family'],[]).append(e)
    ideal={k:dict(best_common=float(np.min(np.mean(v,axis=0))),best_branch=float(np.mean(np.min(v,axis=1)))) for k,v in families.items()}
    opt=dict(roi=chosen,roi_choice_error_without_trim_px192=loss,ff_native_px=ff.tolist(),px_native_per_rad_s=float(gain),oracle=ideal)
    (H/'authority/roi-results.json').write_text(json.dumps(rows,indent=1)+'\n')
    (H/'selection.json').write_text(json.dumps(opt,indent=1)+'\n')
if __name__=='__main__':main()
