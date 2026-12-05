"""Recompute the selected observer from an isolated causal telemetry prefix and a separate actor replica."""
from pathlib import Path
import json
import time
import sys
import joblib
import numpy as np
from scipy.spatial.transform import Rotation
from bank import HERE,OLD,original,arrangement
from fit import compact_state
from predictors import H,SIGN,predict_nominal,apply
from physical import armpaths,xyz
from observer import Observer
from study import metrics,optical,summ
from memory import LAGS

def integrate(t,imu,ts,body):
    w=imu[:,:3]
    vel=np.column_stack([np.interp(t,ts,body[:,k]) for k in range(3)])
    cam=vel+np.cross(w,original.OFFSET)
    rot=np.empty((len(w),3,3));rot[0]=np.eye(3);p=np.zeros((len(w),3))
    inc=Rotation.from_rotvec(.0025*(w[1:]+w[:-1])).as_matrix()
    for i,da in enumerate(inc):
        rot[i+1]=rot[i]@da
        p[i+1]=p[i]+.0025*(rot[i]@cam[i]+rot[i+1]@cam[i+1])
    return rot,p
def obs_interval(i,h,r,p):
    return np.r_[r[i].T@(p[i+h]-p[i]),Rotation.from_matrix(r[i].T@r[i+h]).as_rotvec()]
class Prefix:
    def __init__(self):
        self.model=joblib.load(HERE/'models/174.joblib')
        self.mem=joblib.load(HERE/'models/adapt-174.joblib')
        self.f=json.loads((HERE/'frozen.json').read_text())['selected']
        self.actor=Observer()
    def predict(self,s,m,substitute_fk=False):
        # Caller provided no pose and no data later than T, including no next controller observation.
        i=len(s['time_s'])-1;j=len(m['time_s'])-1
        assert abs(s['time_s'][i]-m['time_s'][j])<1e-8
        proposal=self.actor.proposal(m['actor_input'][j],m['scale'],m['offset'],m['order'])
        np.testing.assert_array_equal(proposal,m['proposal'][j])
        m=dict(m,proposal=m['proposal'].copy());m['proposal'][j]=proposal
        if substitute_fk:
            q=s['joints'][0,:,:12].reshape(-1,3,4).transpose(0,2,1)
            s=dict(s,foot_position_b_m=xyz(q,self.model['fk'])[None].astype('f4'))
        memory_used=any('memory' in v['baseline'] for v in self.f.values())
        lags=(0,*LAGS) if memory_used else (0,)
        items=[arrangement(s,m,j-k,i-k*4) for k in lags]
        x,v,g=(np.stack(a).astype('f4') for a in zip(*items))
        ps=predict_nominal(self.model['nominal'],x,v)
        xx=x[0];vv=v[0];gg=g[0]
        op,_=armpaths(gg,self.model['fk'])
        cq=apply(self.model['center'],compact_state(xx,gg)).reshape(2,2,6)+vv[:,None,:]*H
        direct=(cq[0]+cq[1]*SIGN)/2
        old_args=(m['actor_input'][j],m['previous'][j],s['imu'][0,i-8:i+1],s['joints'][0,i-4],s['contacts_n'][0,i-3:i+1],
                  s['foot_position_b_m'][0,i],m['scale'],m['offset'],m['order'])
        need_old=any('legacy' in v.values() for v in self.f.values())
        if need_old:
            old_a=self.actor.forecast(*old_args,m['proposal'][j]);old_b=self.actor.forecast(*old_args,m['previous'][j])
        if memory_used:
            # At the latest past prediction the last 50-ms outcome ends 10 ms before current T.
            earliest=i-max(LAGS)*4
            r,p=integrate(s['time_s'][earliest:],s['imu'][0,earliest:],m['time_s'],m['actor_input'][:,:3])
            ti=i-earliest
            old_true=np.array([[obs_interval(ti-4*k,h,r,p) for h in (4,10)] for k in LAGS])
            prior=[]
            for k in LAGS:prior.append(r[ti].T@r[ti-4*k])
            for name in ('linear50','ensemble','hybrid'):
                delta=old_true-ps[name][1:]
                t=np.einsum('lij,lhj->lhi',np.array(prior),delta[...,:3])
                w=np.einsum('lij,lhj->lhi',np.array(prior),delta[...,3:])
                corr=apply(self.mem[name],np.concatenate([t,w],axis=-1).ravel()).reshape(2,6)
                ps[name+'_memory']=(ps[name][0]+corr)[None]
        out={}
        for hi,h in enumerate((20,50)):
            recipe=self.f[str(h)];key=recipe['response']
            if key=='legacy':d=(old_b[h]-old_a[h])/2
            else:
                geom=op[key.rstrip('0123456789')]
                dv=apply(self.model['response'][key],geom).reshape(2,2,6)
                d=(dv[0,hi]+dv[1,hi]*SIGN)/2
            base=recipe['baseline']
            if base=='legacy':mid=(old_a[h]+old_b[h])/2
            elif base=='direct':mid=direct[hi]
            else:
                name,mode=base.rsplit('_',1);nom=ps[name][0,hi]
                mid=nom if mode=='nominal' else nom+d
                if mode=='blend':mid=(3*mid+direct[hi])/4
            out[h]=(mid,d)
        return out
def main():
    rows=json.loads((HERE/'test/design.json').read_text())['clips'][::2]
    observer=Prefix();calls=[];worst=0.;aa={20:[],50:[]};bb={20:[],50:[]}
    with np.load(HERE/'test/predictions.npz') as z:gold={k:z[k] for k in z}
    for l,row in enumerate(rows):
        src=HERE/'test/captures'/row['clip_id'];ns=original.read_np(src/'motor.npz')
        j=original.ix(ns['time_s'],row['fork'])
        m={k:ns[k][:j+1] for k in ('time_s','actor_input','proposal','previous')}
        for k in ('scale','offset','order'):m[k]=ns[k]
        with np.load(src/'physics/trajectory.npz') as q:
            i=original.ix(q['time_s'],row['fork'])
            s={k:q[k][:,:i+1].copy() for k in ('imu','joints','contacts_n','foot_position_b_m')};s['time_s']=q['time_s'][:i+1].copy()
        for rep in range(3):
            start=time.perf_counter_ns();pred=observer.predict(s,m);calls.append((time.perf_counter_ns()-start)*1e-6)
        alternate=observer.predict(s,m,True)
        for h,(mid,d) in pred.items():
            n=str(h)+'_pose_'
            for k,v in [('mid',mid),('delta',d)]:
                discrepancy=abs(v-gold[n+k][l]).max();worst=max(worst,discrepancy)
                np.testing.assert_allclose(v,gold[n+k][l],atol=2e-6,rtol=0)
            aa[h].append(alternate[h][0]);bb[h].append(alternate[h][1])
    res={}
    for h in (20,50):
        n=str(h)+'_pose_';val,_=metrics(gold[n+'actual_policy'],gold[n+'actual_hold'],np.array(aa[h]),np.array(bb[h]))
        res[str(h)]={k:summ(val[k]) for k in ('blind','informed','gain','wrong_gain')}
    result=dict(nfamilies=len(rows),timed_calls=len(calls),p50_p95_p99_ms=np.percentile(calls,[50,95,99]).tolist(),
                max_abs_pose_component_discrepancy=worst,causal_fk_substitution=res,
                scope='In-memory prefix and co-located actor copy; includes both horizons and recomputation of selected past model history. No camera, acquisition, transport or hardware write.')
    (HERE/'test/prefix-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['p50_p95_p99_ms'],worst)
if __name__=='__main__':main()
