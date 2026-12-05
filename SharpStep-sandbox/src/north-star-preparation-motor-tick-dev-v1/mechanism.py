"""На одном и том же раскрытом полном RGB проверяем, меняют ли PRE-планы результат полосы."""
import json,hashlib,sys
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from roi import predict,detect
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text());cv2.setNumThreads(1)
def read(p):return json.loads(p.read_text())
def bound(v):return float(np.quantile(v,.95,method='higher'))
def run():
    arms={};clips=[]
    for rid,arm in d['assignments']:
        p=H/'cases'/f'{rid}-{arm}';e=read(p/'events.json');w=read(p/'wire.json');ss=np.asarray(w['sensors']);img=np.load(p/'vision/frames.npz')['enhanced']
        acts=e['acts'];selected={a['selected']:a for a in acts if a['selected'] is not None};mon={j:a for a in acts for j in a['monitor']};epoch=float(np.load(p/'wall-clock.npz')['epoch'])
        z=arms.setdefault(arm,dict(changed_crop=0,changed_qualified=0,changed_coordinate=0,prior_bytes=0,prior_full_feature=0,monitor_poll=[],monitor_issue=[],full_ready_age=[],moved_ticks=[]))
        phys=np.load(p/'physics/trajectory.npz');q=phys['camera_orientation_wxyz'][0];rr=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix();pos=phys['camera_position_m'][0]-np.einsum('tij,j->ti',rr,d['camera_offset_m'])
        clips.append(dict(rid=rid,arm=arm,min_height_m=float(pos[:,2].min()),max_tilt_deg=float(np.degrees(np.arccos(np.clip(rr[:,2,2],-1,1))).max())))
        for j,(f,pre) in enumerate(zip(e['frames'][:60],w['pre'][:60],strict=True)):
            start=pre['start'];lock=pre['lock'];hist=[(a['selected'],a['marker'][0]) for a in acts if a['marker'] is not None and a['sim']<=lock+1e-10 and a['applied_host']<=start]
            sense=[(t,rz) for t,h,rz in ss if t<=lock+1e-10 and h<=start]
            pk=[v for v in w['received']['observer'] if v['received_native']<=lock+1e-10 and v['received_host']<=start]
            plans=[predict(j,lock,k,hist,sense,pk if k=='P' else []) for k in ('S','P')]
            if plans[0]['left']!=plans[1]['left']:
                z['changed_crop']+=1
                points=[detect(img[j,:,v['left']:v['right']],v['left']) for v in plans]
                z['changed_qualified']+=int((points[0] is None)!=(points[1] is None))
                if all(v is not None for v in points) and not np.allclose(*points,rtol=0,atol=1e-8):z['changed_coordinate']+=1
            a=selected.get(j)
            if a and a['source']=='roi':
                z['prior_bytes']+=int(a['poll_host']<f['ready_host'])
                z['prior_full_feature']+=int(a['poll_host']<f['full_published'])
                z['moved_ticks'].append(mon[j]['tick']-a['tick'])
            c=epoch+(j+.5)/30;z['monitor_poll'].append((mon[j]['poll_host']-c)*1000);z['monitor_issue'].append((mon[j]['issued_host']-c)*1000);z['full_ready_age'].append((f['ready_host']-c)*1000)
    for z in arms.values():
        for name in ('monitor_poll','monitor_issue','full_ready_age'):z[name+'_p95']=bound(z.pop(name))
        vals=z.pop('moved_ticks');z['tick_difference_counts']={str(i):vals.count(i) for i in set(vals)}
    return dict(arms=arms,stability=clips)
if __name__=='__main__':(H/sys.argv[1]).write_text(json.dumps(run(),sort_keys=True,indent=2)+'\n')
