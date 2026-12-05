"""Validation-trained strength estimator for uncertain motion and local image evidence."""
import json
import pickle
import sys
import numpy as np
import cv2
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from experiment import (HERE,RUNS,CORPUS,load_poses,models,metrics,save,paths,inputs,CORE,SIZE,MARGIN)
from photon_restore import filter_rgb

def base_rgb(img,noisy):
    return filter_rgb(img,1000,20) if noisy else img

def tiles(img):
    h,w=img.shape[:2]
    xy=np.array([(x,y) for y in range(0,h,CORE) for x in range(0,w,CORE)])
    pad=np.pad(img,((MARGIN,MARGIN+(-h)%CORE),(MARGIN,MARGIN+(-w)%CORE),(0,0)),mode='reflect')
    return xy,np.stack([pad[y:y+SIZE,x:x+SIZE] for x,y in xy])

def core(img):
    return img[:,MARGIN:-MARGIN,MARGIN:-MARGIN]

@torch.inference_mode()
def proposal(net,raw,xy,pose,noisy):
    tr=paths(pose,xy+(CORE-1)/2)
    out=net(inputs(raw),torch.from_numpy(tr),torch.full((len(xy),1,1),.02 if noisy else 0.))
    return core(out.clamp(0,1).permute(0,2,3,1).numpy()*255),tr

def characteristics(base,delta,tr,noisy):
    # All features available without a sharp reference.
    gray=base.mean(-1); dx=np.diff(gray,axis=2)[:,1:]; dy=np.diff(gray,axis=1)[:,:,1:]
    vec=tr[:,-1]-tr[:,0]; dx2=(dx**2).mean((1,2)); dy2=(dy**2).mean((1,2))
    return np.column_stack([np.full(len(base),noisy),vec,tr.mean(1),tr.std(1),base.mean((1,2,3)),gray.std((1,2)),dx2,dy2,
        (dx*dy).mean((1,2)),np.abs(dx).mean((1,2)),np.abs(dy).mean((1,2)),np.mean(delta**2,axis=(1,2,3)),np.abs(delta).mean((1,2,3))])

def fit():
    rng=np.random.default_rng(611); nets=models()
    arrays={k:[[],[],[]] for k in ['rapid','blind']}
    for n in range(41,51):
        c=f'{n:02}'; poses=load_poses(c,True)[0]
        with np.load(CORPUS/'frames'/f'{c}.npz') as z:
            raw,ref=z['blur_20ms'],z['target']
        for k,f in enumerate(range(2,150,3)):
            for noisy in [False,True]:
                img=raw[f]
                if noisy:
                    img=np.clip(np.rint((rng.poisson(img.astype('f4')*2500/255)+rng.normal(0,3,img.shape))*255/2500),0,255).astype('u1')
                ix=rng.choice(84,24,replace=False)
                xy,rawtiles=tiles(img)
                base=core(tiles(base_rgb(img,noisy))[1][ix]).astype('f4')
                target=core(tiles(ref[f])[1][ix]).astype('f4')
                p=[poses['oracle'][f],poses['S_joint'][f],poses['C_joint'][f],poses['oracle'][(f+75)%150]][k%4]
                for name,path in [('rapid',p),('blind',0*p)]:
                    out,tr=proposal(nets[name],rawtiles[ix],xy[ix],path,noisy)
                    d=out-base
                    energy=np.mean(d*d,axis=(1,2,3))
                    opt=np.mean(d*(target-base),axis=(1,2,3))/(energy+1e-8)
                    for arr,v in zip(arrays[name],[characteristics(base,d,tr,noisy),opt,energy]):
                        arr.append(v)
    fitted={}
    for name,(xs,ys,ws) in arrays.items():
        x,y,w=map(np.concatenate,(xs,ys,ws))
        reg=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=4,random_state=611,early_stopping=False)
        reg.fit(x,np.clip(y,-2,3),sample_weight=w/(w.mean()+1e-8))
        fitted[name]=reg
    with (HERE/'strength.pkl').open('wb') as f:pickle.dump(fitted,f)

def apply(net,reg,img,pose,noisy):
    xy,rawtiles=tiles(img)
    base=core(tiles(base_rgb(img,noisy))[1]).astype('f4')
    out,tr=proposal(net,rawtiles,xy,pose,noisy)
    d=out-base
    a=reg.predict(characteristics(base,d,tr,noisy)).clip(0,1)
    pred=(base+a[:,None,None,None]*d).round().clip(0,255).astype('u1')
    h,w=img.shape[:2]
    return pred.reshape((h+CORE-1)//CORE,(w+CORE-1)//CORE,CORE,CORE,3).transpose(0,2,1,3,4).reshape(h+(-h)%CORE,w+(-w)%CORE,3)[:h,:w]

def score():
    import experiment,transfer
    nets=models()
    with (HERE/'strength.pkl').open('rb') as f:reg=pickle.load(f)
    for domain in ['test','noisy']:
        rows=json.loads((HERE/f'{domain}-matched.json').read_text())
        if domain=='test':
            for n in range(51,61):
                c=f'{n:02}'; poses=load_poses(c,True)[0]
                with np.load(CORPUS/'frames'/f'{c}.npz') as z:raw,ref=z['blur_20ms'],z['target']
                for r in [r for r in rows if r['route']==c]:
                    i=r['frame']; p=poses['oracle'][i]
                    for arm,key,pose in [('truth','rapid',p),('sensor','rapid',poses['S_joint'][i]),('command_sensor','rapid',poses['C_joint'][i]),('blind','blind',0*p)]:
                        r['metrics']['cal_'+arm]=metrics(apply(nets[key],reg[key],raw[i],pose,False),ref[i])
        else:
            # Reuse the exact same audited transfer forecasts.
            for (clip,i), (img,target,truth,sensor,command) in transfer.cases().items():
                r=next(v for v in rows if v['clip']==clip and v['frame']==i)
                for arm,key,p in [('truth','rapid',truth),('sensor','rapid',sensor),('command_sensor','rapid',command),('blind','blind',truth*0)]:
                    r['metrics']['cal_'+arm]=metrics(apply(nets[key],reg[key],img,p,True),target)
        save(domain+'-calibrated.json',rows)

if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:score()
