"""Audit the exposed material split, all registered native routes, and oracle selection efficiency."""
from shared import *
import csv,hashlib
def run():
    rows=list(csv.DictReader((D/'test.csv').open()));assert len(rows)==432
    bank={};cases=read(D/'test/design.json')['clips'];draw=np.random.default_rng(864912)
    for name in ('familiar','unseen'):
        selected=[int(c['clip_id'].split('-')[-1]) for c in cases if (int(c['clip_id'].split('-')[-1])%2==0)==(name=='unseen')]
        assert len(selected)==12
        out={}
        for g in GROUPS:
            a=[]
            for i in selected:
                vv=[r for r in rows if int(r['key'])==i and r['group']==g]
                assert len(vv)==6
                diffs=[]
                for r in vv:
                    w=float(r['wiener']);o=float(r['old']);n=float(r['refit']);s=float(r['switch']);inner=float(r['inner-3'])
                    best=max(float(r['old-full']),float(r['refit-full']))
                    diffs.append([s,s-w,s-o,s-n,s-inner,s-best,r['old_selected']=='1'])
                a.append(np.mean(diffs,0))
            a=np.array(a);boot=draw.integers(12,size=(12000,12))
            q=np.quantile(a[boot].mean(1),[.025,.975],axis=0)
            out[g]={k:dict(value=v,lo=lo,hi=hi) for k,v,lo,hi in zip(('db','minus_wiener','minus_old','minus_refit','minus_inner','minus_oracle_expert','old_fraction'),a.mean(0),*q)}
        bank[name]=out
    for i,c in enumerate(cases,1):
        audit=read(D/'test/runs'/c['clip_id']/'vision/audit.json')
        assert audit['status']=='complete' and len(audit['images'])==50
        p=D/'test/runs'/c['clip_id']/'physics/trajectory.npz'
        with np.load(p) as phys,np.load(D/'test/motion'/(ident(i)+'.npz')) as optical:
            np.testing.assert_array_equal(phys['camera_position_m'].reshape(-1,3),optical['camera_position_m'])
            np.testing.assert_array_equal(phys['camera_orientation_wxyz'].reshape(-1,4),optical['camera_orientation_wxyz'])
            np.testing.assert_array_equal(phys['joint_target_issued_s'],phys['joint_target_applied_s'])
    write(D/'materials.json',dict(groups=bank,native_worlds=24,native_pose_samples_per_world=337,macro_frames=432))
if __name__=='__main__':run()
