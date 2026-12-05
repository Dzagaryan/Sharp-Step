"""Diagnostic optical contrast on all photons of the six unmodified MHC robot trajectories."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import hashlib,json
from check_camera import D,base,cam
from design import dump
from evaluate import csvout

def run():
    spec=json.loads((D/'dev/design.json').read_text());rows=[]
    modes=['mhc','wiener','reg5edge']
    for c in spec['clips']:
        path=D/'dev/runs'/c['clip_id']/'mhc'
        with np.load(path/'physics/trajectory.npz') as ar:
            t=ar['time_s'];p=ar['camera_position_m'][0];q=ar['camera_orientation_wxyz'][0]
        rot=Rotation.from_quat(q[:,[1,2,3,0]]);init=cam.Stage(base.scene,p[0].copy(),rot[0].as_matrix(),c)
        raw_hash=json.loads((path/'vision/input-hashes.json').read_text());log=json.loads((path/'vision/audit.json').read_text())
        ops={m:cam.Tiny(m,50,20) for m in modes}
        for f,im in enumerate(log['images']):
            center=im['center'];tt=center+(np.arange(48)+.5-24)*.020/48
            nxt=np.searchsorted(t,tt[-1]-1e-10);sl=slice(max(0,nxt-11),nxt+1)
            so=Slerp(t[sl],rot[sl]);pp=np.column_stack([np.interp(tt,t,w) for w in p.T])
            buf=np.zeros((216,384,3),'f4')
            for stamp,pt,rr in zip(tt,pp,so(tt).as_matrix()):buf+=init.draw(stamp,pt,rr)
            pack=cam.sensor(buf/48,c['seed'],f);assert hashlib.sha256(pack).hexdigest()==raw_hash[f]
            pt=np.array([np.interp(center,t,w) for w in p.T]);R=so(center).as_matrix();ref=init.draw(center,pt,R)
            truth,_=init.truth(center,pt,R);target=2*truth+.5
            cx,cy=np.rint(target).astype(int);roi=np.s_[max(0,cy-8):min(216,cy+9),max(0,cx-8):min(384,cx+9)]
            for m,op in ops.items():
                rgb,ok,xy,*_=cam.decode(pack,op,init.template,base.tracker.localize)
                d=(rgb.astype('f4')/255-ref)**2
                rows.append(dict(case=c['clip_id'],mode=m,id=f,psnr=float(-10*np.log10(max(d.mean(),1e-14))),
                    target_db=float(-10*np.log10(max(d[roi].mean(),1e-14))),localized=float(ok),epe=float(abs(xy[0]-truth[0]) if ok else 96.)))
        for op in ops.values():op.close()
    stats={m:{k:np.mean([r[k] for r in rows if r['mode']==m]) for k in ('psnr','target_db','localized','epe')} for m in modes}
    diffs={};sample=np.random.default_rng(864912).integers(6,size=(12000,6))
    for m in modes[:2]:
        fx={}
        for col in ('psnr','target_db','epe'):
            family=[]
            for c in spec['clips']:
                other=np.mean([r[col] for r in rows if r['mode']==m and r['case']==c['clip_id']])
                our=np.mean([r[col] for r in rows if r['mode']=='reg5edge' and r['case']==c['clip_id']])
                family.append(other-our if col=='epe' else our-other)
            x=np.array(family);lo,hi=np.quantile(x[sample].mean(1),[.025,.975])
            fx[col]=dict(point=x.mean(),lo=lo,hi=hi)
        diffs[m]=fx
    dump(D/'dev/common-optics.json',dict(identical_raw_frames=len(rows)//3,methods=stats,effects=diffs));csvout(D/'dev/common-optics.csv',rows)
if __name__=='__main__':run()
