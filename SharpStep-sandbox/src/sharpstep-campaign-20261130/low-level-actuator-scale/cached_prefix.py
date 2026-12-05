"""Equivalent streaming observer with resident networks and already computed historical point forecasts."""
import json
import time
import torch
import numpy as np
from bank import HERE,original,arrangement
from prefix_observer import Prefix,integrate,obs_interval
from fit import compact_state
from predictors import H,SIGN,net,apply
from physical import armpaths
from memory import LAGS

class Resident(Prefix):
    def __init__(self):
        super().__init__()
        self.nets={}
        for seed in ('38147','81673'):
            mdl=net().eval()
            mdl.load_state_dict({k:torch.from_numpy(v) for k,v in self.model['nominal'][seed]['params'].items()})
            self.nets[seed]=mdl
        self.cache={}
    @torch.inference_mode()
    def remember(self,s,m):
        i=len(s['time_s'])-1;j=len(m['time_s'])-1
        assert abs(s['time_s'][i]-m['time_s'][j])<1e-8
        proposal=self.actor.proposal(m['actor_input'][j],m['scale'],m['offset'],m['order'])
        np.testing.assert_array_equal(proposal,m['proposal'][j])
        x,v,g=(q.astype('f4') for q in arrangement(s,m,j,i));noms={}
        for name in ('linear50','linear250','38147','81673'):
            model=self.model['nominal'][name]
            if name.startswith('linear'):dy=apply(model,x)
            else:
                tx=torch.tensor(np.clip((x-model['xm'])/model['sx'],-8,8),dtype=torch.float32)
                dy=self.nets[name](tx).numpy()*model['sy']+model['ym']
            pose=dy.reshape(2,2,6)+v[:,None,:]*H
            noms[name]=(pose[0]+pose[1]*SIGN)/2
        noms['ensemble']=(noms['38147']+noms['81673'])/2
        noms['hybrid']=(3*noms['ensemble']+noms['linear50'])/4
        key=round(s['time_s'][-1]*50);self.cache[key]=noms
        self.cache.pop(key-13,None)
        return key,x,v,g
    def forecast(self,s,m):
        key,x,v,g=self.remember(s,m);nom=self.cache[key]
        i=len(s['time_s'])-1;earliest=i-max(LAGS)*4;ti=i-earliest
        r,p=integrate(s['time_s'][earliest:],s['imu'][0,earliest:],m['time_s'],m['actor_input'][:,:3])
        previous=np.array([[obs_interval(ti-4*k,h,r,p) for h in (4,10)] for k in LAGS])
        transform=np.stack([r[ti].T@r[ti-4*k] for k in LAGS])
        for name in ('ensemble','hybrid','linear50'):
            delta=previous-np.stack([self.cache[key-k][name] for k in LAGS])
            x1=np.einsum('lij,lhj->lhi',transform,delta[...,:3])
            x2=np.einsum('lij,lhj->lhi',transform,delta[...,3:])
            nom[name+'_memory']=nom[name]+apply(self.mem[name],np.concatenate([x1,x2],axis=2).ravel()).reshape(2,6)
        op,_=armpaths(g,self.model['fk'])
        cq=apply(self.model['center'],compact_state(x,g)).reshape(2,2,6)+v[:,None,:]*H
        direct=(cq[0]+cq[1]*SIGN)/2
        out={}
        for hi,h in enumerate((20,50)):
            recipe=self.f[str(h)];name=recipe['response'];assert name!='legacy'
            dv=apply(self.model['response'][name],op[name.rstrip('0123456789')]).reshape(2,2,6)
            d=(dv[0,hi]+dv[1,hi]*SIGN)/2
            center=recipe['baseline'];assert center!='legacy'
            if center=='direct':mid=direct[hi]
            else:
                base,mode=center.rsplit('_',1);mid=nom[base][hi].copy()
                if mode!='nominal':mid+=d
                if mode=='blend':mid=(3*mid+direct[hi])/4
            out[h]=(mid,d)
        return out
def main():
    rows=json.loads((HERE/'test/design.json').read_text())['clips'][::2]
    observer=Resident();pre=[];now=[];worst=0.
    with np.load(HERE/'test/predictions.npz') as z:gold={k:z[k] for k in z}
    for l,row in enumerate(rows):
        path=HERE/'test/captures'/row['clip_id'];ns=original.read_np(path/'motor.npz')
        j=original.ix(ns['time_s'],row['fork'])
        with np.load(path/'physics/trajectory.npz') as a:
            src={k:a[k] for k in ('time_s','imu','joints','contacts_n','foot_position_b_m')}
        observer.cache.clear()
        for jj in range(j-12,j+1):
            t=ns['time_s'][jj];ii=original.ix(src['time_s'],t)
            m={k:ns[k][:jj+1] for k in ('time_s','actor_input','proposal','previous')}
            for k in ('scale','offset','order'):m[k]=ns[k]
            s={k:src[k][:,:ii+1] for k in src if k!='time_s'};s['time_s']=src['time_s'][:ii+1]
            tic=time.perf_counter_ns()
            if jj<j:
                observer.remember(s,m);pre.append((time.perf_counter_ns()-tic)/1e6)
            else:
                pred=observer.forecast(s,m);now.append((time.perf_counter_ns()-tic)/1e6)
        for h,(mid,d) in pred.items():
            for n,v in [('mid',mid),('delta',d)]:
                ref=gold[str(h)+'_pose_'+n][l]
                worst=max(worst,float(np.max(abs(v-ref))))
                np.testing.assert_allclose(v,ref,rtol=0,atol=2e-6)
    r=dict(families=len(rows),earlier_operations=len(pre),current_decisions=len(now),
           prior_forecast_p50_p95_p99_ms=np.percentile(pre,[50,95,99]).tolist(),
           selected_tick_p50_p95_p99_ms=np.percentile(now,[50,95,99]).tolist(),
           all_current_before_20_ms=int((np.array(now)<20).sum()),all_current_before_50_ms=int((np.array(now)<50).sum()),
           max_abs_pose_component_discrepancy=worst,
           scope='In-memory real single-process CPU operations on sequentially revealed bounded prefixes; resident networks and forecast history, no hardware transport.')
    (HERE/'test/cached-timing.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':main()
