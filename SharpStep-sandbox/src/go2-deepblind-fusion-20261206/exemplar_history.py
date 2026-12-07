"""Compare genuine delivered packet features with equal-capacity decoded-history controls."""
import argparse
from types import SimpleNamespace
import numpy as np
import torch

from choice_train import Samples
from exemplar_data import ROOT as MEMORY,raw_histories
from exemplar_model import Gallery,SEED
from exemplar_history_model import HistorySelector,decoded,extra,vector
from exemplar_study import BATCH,CHECKS,STEPS,QuerySet,atomic_weights,flags
from exemplar_projection import forward,score
from convergence_validation import compare,PAIRS
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows
from data import read

ROOT=HERE/'exemplar-history'
REGIMES=('decoded','actual')


def register():
    files=(HERE/'exemplar_history.py',HERE/'exemplar_history_model.py',ROOT/'protocol.txt',MEMORY/'history-compression.csv',
           MEMORY/'registration.json',HERE/'exemplar-projection/registration.json')
    locked=dict(files={str(f.relative_to(HERE)):digest(f) for f in files},seed=SEED,steps=STEPS,selection_checks=list(CHECKS))
    if (ROOT/'registration.json').exists() and read(ROOT/'registration.json')!=locked:raise ValueError('History protocol changed')
    save_json(ROOT/'registration.json',locked)


def smoke():
    rng=np.random.default_rng(SEED);torch.manual_seed(SEED)
    for k,n in [('s',50),('c',21)]:
        h=rng.normal(size=(15,10,n)).astype('f4');z=rng.normal(size=(15,12)).astype('f4')
        a=extra(h,k);b=a+1
        assert a.shape==(15,12)
        np.testing.assert_array_equal(vector(z,a,b,'decoded_age')[:,12:16],b[:,:4])
        np.testing.assert_array_equal(vector(z,a,b,'decoded_content')[:,16:],b[:,4:])
    model=HistorySelector();n=15;v=torch.rand(n,20);donor=torch.rand(n,16,20)
    qs=[torch.rand(n,d) for d in (18,24,24)];ks=[torch.rand(n,16,d) for d in (18,24,24)]
    on=torch.ones(n,3);weights=model(v,donor,qs,ks,on)
    weights[:,1].mean().backward()
    grads=[float(layer.weight.grad.norm()) for layer in (model.sensor_skip,model.command_skip)]
    if min(grads)<=0:raise ValueError('Disconnected raw history')
    save_json(ROOT/'smoke.json',dict(only_age_replaced=True,only_content_replaced=True,gradient_norms=grads))


def prepare(split,g):
    path=ROOT/(split+'-features.npz')
    if path.exists():return
    src=Samples(split);hist=raw_histories(src);payload={}
    for prefix,h in zip(('s','c'),hist,strict=True):
        z=g.history(h,prefix)
        payload[prefix+'_actual']=extra(h,prefix)
        payload[prefix+'_decoded']=extra(decoded(g,z,prefix),prefix)
        with np.load(MEMORY/split/'histories.npz') as prev:np.testing.assert_allclose(prev[prefix],z,rtol=0,atol=2e-5)
    ordered=src.metadata(src.keys)
    if [(r['route'],int(r['frame'])) for r in rows(MEMORY/split/'frames.csv')]!=[(r['route'],r['frame']) for r in ordered]:raise ValueError('Wrong frame order')
    tmp=ROOT/(split+'-features.partial.npz')
    np.savez(tmp,**payload);tmp.replace(path)


class HistorySet(QuerySet):
    def __init__(self,split,gallery):
        super().__init__(split,gallery)
        self.original_gallery=gallery;self.codes=(self.s,self.c)
        with np.load(ROOT/(split+'-features.npz')) as z:self.features={k:z[k] for k in z.files}
        with np.load(ROOT/'train-features.npz') as z:self.training={k:z[k] for k in z.files}

    def activate(self,mode):
        d=self.original_gallery.data;gallery=dict(d)
        histories=[]
        for prefix,codes in zip(('s','c'),self.codes,strict=True):
            paired=lambda source:(source[prefix+'_actual'],source[prefix+'_decoded'])
            histories.append(vector(codes,*paired(self.features),mode))
            a,b=paired(self.training);samples=d['frame']
            gallery[prefix]=vector(d[prefix],a[samples],b[samples],mode)
        self.s,self.c=histories
        self.gallery=SimpleNamespace(data=gallery)


def fit(mode,arm,tr,va):
    folder=ROOT/'fits'/mode/arm
    if (folder/'done.json').is_file():return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED);model=HistorySelector()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=1e-5)
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+50)
    start=0;resume=folder/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cpu')
        model.load_state_dict(state['model']);optim.load_state_dict(state['optim']);sched.load_state_dict(state['schedule'])
        rng.bit_generator.state=state['draw'];drop.bit_generator.state=state['drop']
        best,learned,hist,start=state['best'],state['learned'],state['hist'],state['step']
    else:
        blank=score(model,arm,va,0);best=(va.mean([r['mse'] for r in blank]),0);learned=(float('inf'),0)
        hist=[dict(step=0,mse=best[0])]
        atomic_weights(folder/'best.pt',model.state_dict());write_rows(folder/'selected-frames.csv',blank)
    for step in range(start+1,STEPS+1):
        ids=tr.draw(rng);x=tr.batch(ids,'native')
        y=torch.from_numpy(tr.target[ids].astype('f4'))
        mask=flags(arm,len(ids),'native')&torch.from_numpy(drop.random((len(ids),3))>=.05)
        pred,_=forward(model,x,mask);loss=(pred-y).square().mean()/100
        if not loss.isfinite():raise ValueError('Nonfinite loss')
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optim.step();sched.step()
        if step in CHECKS:
            records=score(model,arm,va,step);val=va.mean([r['mse'] for r in records]);hist.append(dict(step=step,mse=val))
            if val<learned[0]:
                learned=(val,step);atomic_weights(folder/'best-trained.pt',model.state_dict())
            if val<best[0]:
                best=(val,step);atomic_weights(folder/'best.pt',model.state_dict());write_rows(folder/'selected-frames.csv',records)
            save_json(folder/'history.json',hist)
            if step<STEPS:
                atomic_weights(resume,dict(model=model.state_dict(),optim=optim.state_dict(),schedule=sched.state_dict(),
                    draw=rng.bit_generator.state,drop=drop.bit_generator.state,best=best,learned=learned,hist=hist,step=step))
            print(mode,arm,step,val,flush=True)
    save_json(folder/'done.json',dict(step=best[1],selection_mse=best[0],trained_step=learned[1],trained_mse=learned[0],
              updates=STEPS,selector_parameters=sum(p.numel() for p in model.parameters())))
    resume.unlink(missing_ok=True)


def evaluate(g):
    prepare('validation',g);data=HistorySet('validation',g);scores={}
    baseline=rows(MEMORY/'validation/frames.csv')
    anchor=np.asarray(data.a).reshape(len(baseline),-1)
    truth=np.asarray(data.target).reshape(anchor.shape)
    scores['anchor','rgb','native']={(r['family'],r['route'],r['frame']):float(np.square(anchor[k].astype('f8')-truth[k]).mean()) for k,r in enumerate(baseline)}
    for regime in REGIMES:
        for arm in ARMS:
            dest=ROOT/'fits'/regime/arm;info=read(dest/'done.json')
            for trained in ((False,True) if arm=='full' and info['step']==0 else (False,)):
                name=regime+('-best-trained' if trained else '')
                m=HistorySelector();m.load_state_dict(torch.load(dest/('best-trained.pt' if trained else 'best.pt'),weights_only=True,map_location='cpu'))
                step=info['trained_step' if trained else 'step']
                tests=('native','decoded_age','decoded_content','decoded') if regime=='actual' and arm=='full' else ('native',)
                for test in tests:
                    path=ROOT/'scored'/name/(arm+'-'+test+'.csv')
                    if not path.is_file():
                        data.activate(regime if test=='native' else test)
                        write_rows(path,score(m,arm,data,step))
                    scores[name,arm,test]={(r['family'],r['route'],r['frame']):float(r['mse']) for r in rows(path)}
    pairs=[(('decoded',a,'native'),('actual',a,'native')) for a in ARMS]
    for regime in REGIMES:
        pairs.extend([((regime,a,'native'),(regime,b,'native')) for a,b in PAIRS])
        pairs.append((('anchor','rgb','native'),(regime,'full','native')))
    for name in ('actual','actual-best-trained'):
        if (name,'full','native') in scores:
            pairs.extend([((name,'full',test),(name,'full','native')) for test in ('decoded_age','decoded_content','decoded')])
    write_rows(ROOT/'validation-gains.csv',[dict(before_recipe=a[0],before_arm=a[1],before_condition=a[2],after_recipe=b[0],after_arm=b[1],
                                                after_condition=b[2],**compare(scores[a],scores[b])) for a,b in pairs])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','smoke','train','evaluate'));stage=p.parse_args().stage
    configure()
    if stage=='smoke':smoke()
    else:
        register()
        if stage in ('train','evaluate'):
            g=Gallery(MEMORY/'gallery.npz')
            if stage=='evaluate':evaluate(g)
            else:
                for split in ('train','historical'):prepare(split,g)
                tr=HistorySet('train',g);va=HistorySet('historical',g)
                for mode in REGIMES:
                    tr.activate(mode);va.activate(mode)
                    for arm in ARMS:fit(mode,arm,tr,va)
