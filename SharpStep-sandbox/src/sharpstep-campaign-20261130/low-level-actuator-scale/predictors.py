from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

SIGN=np.array([1,-1,1,-1,1,-1])
H=np.array([.02,.05])[None,:,None]
def ridge(x,y,alpha,intercept=True):
    x=np.array(x,dtype='f8');y=np.array(y,dtype='f8')
    center_x=x.mean(0) if intercept else np.zeros(x.shape[1])
    center_y=y.mean(0) if intercept else np.zeros(y.shape[1]);scale=np.sqrt(np.mean((x-center_x)**2,axis=0)).clip(1e-5)
    z=(x-center_x)/scale
    if len(z)<z.shape[1]:
        a=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),y-center_y)
    else:a=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center_y))
    w=a/scale[:,None];return w,center_y-center_x@w
def apply(model,x):return x@model[0]+model[1]

def net():
    return nn.Sequential(nn.Linear(691,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,12))
def fit_mlp(x,y,seed):
    torch.manual_seed(seed);torch.set_num_threads(1)
    xm=x.mean(0);sx=x.std(0).clip(1e-4);ym=y.mean(0);sy=y.std(0).clip(1e-5)
    tx=torch.tensor(np.clip((x-xm)/sx,-8.,8.),dtype=torch.float32)
    ty=torch.tensor((y-ym)/sy,dtype=torch.float32)
    model=net().train();opt=torch.optim.AdamW(model.parameters(),lr=.0013,weight_decay=.005)
    n=len(x);epochs=65
    for ep in range(epochs):
        if ep in (40,55):
            for pg in opt.param_groups:pg['lr']*=.4
        for ids in torch.randperm(n).split(256):
            output=model(tx[ids]);delta=output-ty[ids]
            loss=torch.nn.functional.smooth_l1_loss(output,ty[ids],beta=.8)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
    pack={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    return dict(xm=xm,sx=sx,ym=ym,sy=sy,params=pack)
def mlp_infer(pack,x):
    model=net()
    model.load_state_dict({k:torch.from_numpy(v) for k,v in pack['params'].items()})
    model.eval()
    with torch.inference_mode():
        tx=torch.tensor(np.clip((x-pack['xm'])/pack['sx'],-8,8),dtype=torch.float32)
        y=torch.cat([model(v) for v in tx.split(2048)]).numpy()
    return y*pack['sy']+pack['ym']
def flatten_training(b):
    shape=b['x'].shape
    x=b['x'].reshape(-1,shape[-1])
    v=b['v'].reshape(-1,6)
    y0=b['y']
    yy=np.stack([y0,y0*SIGN],axis=2).reshape(-1,2,6)
    y=(yy-v[:,None,:]*H).reshape(-1,12)
    return x,y
def event(b,k):
    return b[k][np.arange(len(b['event'])),b['event']]
def mid_models(b):
    x,y=flatten_training(b)
    result={f'linear{a}':ridge(x,y,a) for a in (50,250)}
    for seed in (38147,81673):result[str(seed)]=fit_mlp(x,y,seed)
    return result
def predict_nominal(models,x,v):
    # Evaluate both left-right transforms and transform back at the output.
    n=len(x);xx=x.reshape(-1,x.shape[-1]);vv=v.reshape(-1,6)
    ans={}
    for k,m in models.items():
        delta=apply(m,xx) if k.startswith('linear') else mlp_infer(m,xx)
        y=(delta.reshape(-1,2,6)+vv[:,None,:]*H).reshape(n,2,2,6)
        ans[k]=(y[:,0]+y[:,1]*SIGN)/2
    ans['ensemble']=(ans['38147']+ans['81673'])/2
    ans['hybrid']=(3*ans['ensemble']+ans['linear50'])/4
    return {k:v for k,v in ans.items() if k in ('linear50','linear250','ensemble','hybrid')}
