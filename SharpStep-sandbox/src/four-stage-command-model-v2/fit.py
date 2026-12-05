import json
import numpy as np
import torch
from torch import nn
from models import HERE,OFFSETS,command_source,features,reference

torch.set_num_threads(2);torch.manual_seed(680119);torch.use_deterministic_algorithms(True)


def examples(kind):
    xs=[];ys=[]
    c=(np.arange(450)+.5)/90
    for i in range(1,41):
        source=command_source(i);y=reference(i,c)
        for offset in OFFSETS.values():
            xs.append(features(source,c+offset,c,kind));ys.append(y)
    return np.concatenate(xs),np.concatenate(ys)


def train_ridge():
    x,y=examples('ridge')
    mean=x.mean(0);std=x.std(0).clip(.001,None)
    z=(x-mean)/std;ym=y.mean(0)
    beta=np.linalg.solve(z.T@z+.003*len(z)*np.eye(z.shape[1]),z.T@(y-ym))
    np.savez(HERE/'ridge.npz',x_mean=mean,x_std=std,y_mean=ym,beta=beta)
    print('ridge',len(x),x.shape[1],flush=True)


def train_mlp():
    x,y=examples('mlp');xm=x.mean(0);xs=x.std(0).clip(.001,None)
    ym=y.mean(0);ys=y.std(0).clip(.001,None)
    tx=torch.tensor((x-xm)/xs,dtype=torch.float32);ty=torch.tensor((y-ym)/ys,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(tx.shape[1],128),nn.SiLU(),nn.Dropout(.1),
                        nn.Linear(128,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,6))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    weights=dict(x_mean=xm,x_std=xs,y_mean=ym,y_std=ys)
    loss_log=[]
    for epoch in range(1,31):
        model.train();square=0.
        for ids in torch.randperm(len(tx)).split(384):
            out=model(tx[ids]);loss=(out-ty[ids]).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            square+=float(loss.detach())*len(ids)
        loss_log.append(square/len(tx))
        if epoch in (10,20,30):
            for j,ix in enumerate((0,3,6)):
                weights['w'+str(j)]=model[ix].weight.detach().numpy().T
                weights['b'+str(j)]=model[ix].bias.detach().numpy()
            np.savez(HERE/f'mlp{epoch}.npz',**weights)
            print('mlp',epoch,loss_log[-1],flush=True)
    (HERE/'training.json').write_text(json.dumps(dict(n=len(tx),features=tx.shape[1],loss=loss_log),indent=2)+'\n')


if __name__=='__main__':
    train_ridge();train_mlp()
