import inputs
from inputs import HERE,BASE
import sys
sys.path.insert(0,str(BASE))
from experiment import *
from causal import Predictor
from prediction import prep,reference,gyro
from concurrent.futures import ProcessPoolExecutor
from search import ncc,lk
ENG=None
def archive():
    frames=[np.load(HERE/'frames'/f'{s}.npy',mmap_mode='r') for s in ('left','right')]
    idx=[np.load(HERE/'frames'/f'{s}-ids.npy') for s in ('left','right')]
    return frames,idx
def images(w,arch):
    frames,idx=arch
    return [tuple(a[np.searchsorted(ii,w[s][i])] for a,ii,s in zip(frames,idx,('left','right'))) for i in range(4)]
def visual_context(p,w,rig,d,cut):
    uv,X=p['uv'],p['xyz'];old=p['old'];good=p['good'];t0,t1,t2=w['t'][:3];dt=t2-t1
    Rprev=gyro({'imu_t':d['it'],'gyro':d['iv'][:,:3]},t1,t2,min(t2,cut),np.eye(3))
    K=rig['K'][0];g=project(K,X)-project(K,Rprev.apply(X)) if len(X) else uv.copy();flow=np.where(good[:,None],uv-old,0);loc=np.where(good[:,None],uv-old-g,0)
    motion=p['motion'];trans=motion[1] if motion else np.zeros(3);prior=motion[0].as_rotvec() if motion else np.zeros(3)
    v=np.r_[prior/dt,trans/dt,float(motion is not None),np.mean(good) if len(good) else 0,np.median(flow[good],0)/dt if good.any() else np.zeros(2),np.median(loc[good],0)/dt if good.any() else np.zeros(2),np.median(1/X[:,2]) if len(X) else 0]
    return dict(uv=uv,xyz=X,local=loc,flow=flow,dt=dt,translation=trans,prior=prior,visual=v)
def restrict(f,mode):
    if mode=='all':return f
    f={**f,'x':f['x'].copy()}
    # five lagged samples x 6 inertial, five x 28 leg channels, 12 old targets, visual.
    if mode in ('no_accel','no_legs_accel'):
        for i in range(5):f['x'][:,i*6+3:i*6+6]=0
    if mode in ('no_legs','no_legs_accel'):f['x'][:,30:170]=0
    return f
def models():
    e=Predictor()
    with (HERE/'ablations.pkl').open('rb') as fil:extra=pickle.load(fil)
    return e,extra
def forecasts(p,w,rig,d,model,extended):
    e,extra=model;T=w['clock'];t=w['t'][2];K=rig['K'][0]
    ret={};modes=[('base',.0025,0)]
    if extended:modes += [('guard5',.005,0),('guard10',.010,0),('guard20',.020,0),('motor10',.0025,.010),('motor20',.0025,.020)]
    for name,g,lag in modes:
        cut=T-g;dd=d
        if lag:
            end=np.searchsorted(d['ct'],cut-lag,'right')
            dd={**d,'ct':d['ct'][:end],'cmd':d['cmd'][:end]}
        f=feats(dd,np.array([T-(g-.0025)]));b=visual_context(p,w,rig,d,cut)
        fv={**f,'x':np.column_stack([f['x'],b['visual'][None]])}
        angle=exact(d,np.array([t]),50,cut)[0];co=e.selection['50']['coeff']
        if name=='base':
            ret['cv']=b['uv']+b['flow']*.05/b['dt'];ret['hold']=b['uv']
            ret['angular_sensor']=optic(b,K,angle+predict(e.ang[50,'sensor'],designmat(f,'sensor'))[0],50,*co)
        for a in ('sensor','current','stale') if name=='base' else ('sensor','current'):
            ret[name+'_'+a]=optic(b,K,angle,50,*co,corr=predict(e.direct[50,a],designmat(fv,a))[0])
        if name=='base' and extended:
            for (group,a),mm in extra.items():ret[group+'_'+a]=optic(b,K,angle,50,*co,corr=predict(mm,designmat(restrict(fv,group),a))[0])
    return ret
def fit_extra():
    d,K=source_data();e=Predictor();tr=framebanks('train',d,K,e.ang);co=e.selection['50']['coeff'];ys=[];inds=[]
    for i,(w,p,lab) in enumerate(tr[0]):
        corr=theta(p,lab,K,50,tr[3][50]['held'][i],co)
        if corr is not None:ys.append(corr);inds.append(i)
    extra={}
    for group in ('no_legs','no_accel','no_legs_accel'):
        for a in ('sensor','current'):
            extra[group,a]=fit(designmat(restrict(tr[2],group),a)[inds],np.stack(ys),e.selection['50']['direct_reg'])
    (HERE/'ablations.pkl').write_bytes(pickle.dumps(extra,protocol=4))
def worker(arg):
    split,i=arg;os.sched_setaffinity(0,{(16,18,20,22)[i]});cv2.setNumThreads(1)
    d,_=source_data();_,rig=rigdata();arch=archive();model=models();test=split=='test';cfg=read(HERE/'FROZEN.json') if test else {}
    if test:assert cfg['parent_sha']==checksum(BASE/'parameters.pkl') and cfg['ablations_sha']==checksum(HERE/'ablations.pkl') and all(checksum(HERE/k)==v for k,v in cfg['source'].items())
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']==split][i::4];dest=HERE/'records'/split;dest.mkdir(exist_ok=True,parents=True)
    for w in ws:
        j=w['j'];path=dest/f'{j}.npz'
        if path.is_file():continue
        im=images(w,arch);past=im[:3];p=prep(past,rig);uv=p['uv'];k=rig['K'][0]
        init=forecasts(p,w,rig,d,model,test)
        tosave={'init_'+m:a for m,a in init.items()}
        wanted=['base_sensor','angular_sensor','cv','hold']
        if test:wanted=['base_current','base_sensor',cfg['baseline'],'base_stale']
        for m in set(wanted):
            for r in ([cfg['radius']] if test else [2,4,6]):
                xy,sc=ncc(im[2][0],im[3][0],uv,init[m],r)
                tosave[f'xy_{m}_{r}']=xy;tosave[f'sc_{m}_{r}']=sc
        if test:
            for m in set([cfg['baseline'],'base_current']):
                xy,sc=ncc(im[2][0],im[3][0],uv,init[m],12);tosave['xy_'+m+'_12']=xy;tosave['sc_'+m+'_12']=sc
            for m,a in [('wide_lk',None),('init_lk',init[cfg['baseline']]),('motor_lk',init['base_current'])]:
                xy,sc=lk(im[2][0],im[3][0],uv,a);tosave['xy_'+m]=xy;tosave['sc_'+m]=sc
        # The consumer predictions and decisions above were produced for all initial points. Labels only below this line.
        ids,y,geometry,ncycle,ok=reference(p,im[3],rig)
        true=uv.copy();true[ids]=y
        for r in ([cfg['radius']] if test else [2,4,6]):
            xy,sc=ncc(im[2][0],im[3][0],uv,true,r);tosave[f'xy_oracle_{r}']=xy;tosave[f'sc_oracle_{r}']=sc
        cut=w['clock']-.0025
        motor_change=np.flatnonzero(np.r_[False,np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)]) if 'change' not in d else d['change']
        d['change']=motor_change;mt=d['ct'][motor_change];m_age=cut-mt[np.searchsorted(mt,cut,'right')-1]
        q,_=held(d['st'],d['legs'],np.array([cut]));speed=np.sqrt(np.mean(q[0,12:24]**2))
        np.savez_compressed(path,uv=uv,probe_id=p['probes'],ids=ids,observed=y,geo=geometry,ncycle=ncycle,poseok=ok,age=m_age,speed=speed,**tosave)
    print(split,i,len(ws),flush=True)
if __name__=='__main__':
    split=sys.argv[1]
    if split=='extra':fit_extra()
    else:
        with ProcessPoolExecutor(4) as pool:list(pool.map(worker,[(split,i) for i in range(4)]))
