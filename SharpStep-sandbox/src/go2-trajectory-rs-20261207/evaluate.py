import csv,json,sys,hashlib
import numpy as np,torch
from camera import ROOT,LEADS,TAU
from learned import NAMES
from fit import load,restore,DEVICE
from metrics import mse,summary,METRICS
from signals import route
from camera import group_masks,GROUPS
COLS=('sensors','commands','gain','low','high','percent','pct_low','pct_high')
@torch.inference_mode()
def paired(model,x):
    res=[]
    for flag in (0,1):
        output=[]
        for i in range(0,len(x[0]),512):
            data=[z[i:i+512] for z in x]
            flags=torch.full((len(data[0]),),float(flag),device=data[0].device)
            output.append(model(data,flags).cpu().numpy())
        res.append(np.concatenate(output))
    return np.stack(res)
def historic(meta,db):
    sys.path.insert(0,str(ROOT.parent/'sharpstep-campaign-20261128/fast-imu'))
    import motion
    heads=motion.load_heads()
    poses=np.zeros((2,len(meta),9,6),'f4')
    for key in np.unique(meta['route']):
        r=db[key];obs,*_=route(key)
        t=np.arange(5,7001,5)
        z=dict(time_s=t/1000,imu=obs[t-1,7:13],joints=obs[t-1,13:37],contacts_n=obs[t-1,37:41])
        for h in LEADS:
            idx=np.where((meta['route']==key)&(meta['lead']==h))[0]
            c=meta['center'][idx]/1000
            cut=c+.01 if h<0 else c-.01-h/1000
            phase='close' if h<0 else 'pre'
            data=motion.features(z,c,cut,'fast');w,delta,gain=heads['fast',phase]
            base=motion.sensor(data,w,gain)
            pkt=r['packet'];receipt={'sim_s':pkt['received']/1000,'packet':dict(yaw_rad_s=pkt['yaw'],apply_sim_s=pkt['apply']/1000,end_sim_s=pkt['end']/1000)}
            add=motion.evaluate_head(motion.plan_features(c,cut,data[2],receipt),delta)
            for k,raw in enumerate((base,base+add)):
                poses[k,idx,::2]=raw;poses[k,idx,1::2]=.5*(raw[:,1:]+raw[:,:-1])
    return poses
def run(split):
    if split=='test': assert (ROOT/'selection.json').is_file()
    x,y=load(split);y=y.cpu().numpy()
    db={r['key']:r for r in json.loads((ROOT/'routes.json').read_text())}
    meta=np.genfromtxt(ROOT/'arrays_causal'/split/'ids.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    folder=ROOT/'scores'/split;folder.mkdir(parents=True,exist_ok=True)
    family=np.array([db[k]['id'] for k in meta['route']])
    masks=np.zeros((len(meta),len(GROUPS)),bool)
    for k in np.unique(meta['route']):
        idx=np.where(meta['route']==k)[0];masks[idx]=group_masks(route(k)[0],meta['center'][idx],20,db[k])
    np.savez_compressed(folder/'roster.npz',family=family,masks=masks)
    by=[];ranks={};saved=[]
    for name in NAMES+['archived-ridge']:
        out=paired(restore(name),x) if name!='archived-ridge' else historic(meta,db)
        err=np.stack([mse(v,y) for v in out])
        assert np.isfinite(err).all()
        np.savez_compressed(folder/f'{name}.npz',pose=out,mse=err)
        scores=[]
        for l in LEADS:
            for j,g in enumerate(GROUPS):
                idx=(meta['lead']==l)&masks[:,j]
                if not idx.any():continue
                vals=summary(family[idx],err[0,idx],err[1,idx])
                if j==0:scores.append(vals[2,:2].tolist())
                for m,stat in zip(METRICS,vals):
                    by.append(dict(name=name,lead=l,group=g,metric=m,frames=int(idx.sum()),routes=len(set(meta['route'][idx])),families=len(set(family[idx])),**dict(zip(COLS,stat))))
        arr=np.array(scores)
        ranks[name]=dict(overall=float((arr[:-1].mean()+arr[-1].mean())/2),early8=float(arr[LEADS.index(8),1]))
        saved.append(err)
        print(split,name,ranks[name],flush=True)
    with (folder/'effects.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=by[0]);wr.writeheader();wr.writerows(by)
    comparisons=[]
    for i in range(5):
        for l in LEADS:
            idx=meta['lead']==l
            for flag in (0,1):
                vals=summary(family[idx],saved[i][flag,idx],saved[i+5][flag,idx])
                for m,stat in zip(METRICS,vals):comparisons.append(dict(parent=NAMES[i],variant=NAMES[i+5],lead=l,commands=flag,metric=m,**dict(zip(('parent_error','variant_error',*COLS[2:]),stat))))
    with (folder/'variants.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=comparisons[0]);wr.writeheader();wr.writerows(comparisons)
    if split=='val':
        key=lambda n:ranks[n]['early8']
        sel=dict(top3=sorted(NAMES,key=lambda n:ranks[n]['overall'])[:3],best=min(NAMES,key=key),worst=max(NAMES,key=key),scores=ranks)
        target=ROOT/'selection.json'
        if target.exists():assert json.loads(target.read_text())==sel
        else:target.write_text(json.dumps(sel,indent=2))
if __name__=='__main__':run(sys.argv[1])
