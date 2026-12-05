"""Separate the information value of the future branch from ordinary adaptation to the scene."""
from pathlib import Path
import json
import numpy as np
from capture_hdr import H,P,read,S,LIGHTS
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def stats(v):
    a=np.asarray(v,dtype=float);idx=np.random.default_rng(3110856).integers(len(a),size=(30000,len(a)))
    return dict(mean=float(a.mean()),ci=np.percentile(a[idx].mean(1),[2.5,97.5]).tolist(),n=len(a),positive=int(sum(a>1e-9)),negative=int(sum(a< -1e-9)))
def oracle(x):
    # x[branch, time, setting, noise_rep]. Maximize PSNR / each independent noise half and evaluate on the other.
    sums=[];optim=[];choices=[]
    for train,test in [([0,1],[2,3]),([2,3],[0,1]),([0,1,2,3],[0,1,2,3])]:
        a=x[:,:,:,train].mean(-1);z=x[:,:,:,test].mean(-1)
        blind=np.argmax(a.mean(0),axis=1);ind=np.argmax(a,axis=2)
        sem=z[np.arange(3)[:,None],np.arange(2)[None,:],ind]
        common=z[:,np.arange(2),blind]
        values=np.array([common.mean(),sem.mean(),(sem-common).mean(),np.mean(ind!=blind)])
        if len(train)==2:sums.append(values);choices.append([blind.tolist(),ind.tolist()])
        else:optim=values
    return np.mean(sums,axis=0),optim,choices
def main(follow=False):
    specs=read(P/'confirmation/design.json')['clips'][:36];families=sorted({s['family'] for s in specs});met={};sel={};extra={}
    for s in specs:
        p=H/'dev'/s['clip_id']
        with np.load(p/'metrics.npz') as z:met[s['clip_id']]=z['metrics']; assert np.isfinite(z['metrics']).all()
        sel[s['clip_id']]=read(p/'policies.json')
        if follow:
            with np.load(p/'receiver.npz') as z:extra[s['clip_id']]=(z['fused'],z['track'])
    family={};choices={};config={}
    keys=[s['clip_id'] for s in specs];DB=lambda mse:-10*np.log10(np.maximum(mse,1e-12))
    for f in families:
        members=[k for k in keys if k.startswith(f+'-')];assert len(members)==3
        family[f]={};choices[f]={};config[f]={}
        others=[k for k in keys if k not in members];train=np.array([met[k] for k in others])
        # A legal fixed two-shot schedule is picked out of all 64 candidates outside the evaluated family.
        common=DB(train[...,0]).mean(axis=(0,1,4)).argmax(axis=-1)
        if follow:
            xt=DB(np.array([extra[k][0][...,0] for k in others])).mean((0,1))
            a,bpair=np.unravel_index(np.argmax(xt),xt.shape);fusion_schedule=[int(a),int(bpair)]
        config[f]=dict(constant_schedule=common.tolist(),fusion_schedule=fusion_schedule if follow else None)
        for l,name in enumerate(LIGHTS):
            x=np.array([met[k][l] for k in members]);family[f][name]={};choices[f][name]={}
            for field,i in [('full',0),('local',1)]:
                avg,opt,arms=oracle(DB(x[...,i]));family[f][name].update({f'{field}_bound':avg[2],f'{field}_common':avg[0],f'{field}_indiv':avg[1],f'{field}_in_sample_bound':opt[2],f'{field}_diff_setting':avg[3]})
                choices[f][name][field]=arms
            policies={m:[sel[k][name][m] for k in members] for m in sel[members[0]][name]}
            policies['best_fixed_loo']=[common.tolist() for k in members]
            if follow:policies['best_fixed_fusion_loo']=[fusion_schedule for k in members]
            for m,seq in policies.items():
                chosen=np.array([met[k][l,np.arange(2),a] for k,a in zip(members,seq)])
                vals=dict(full=float(DB(chosen[...,0]).mean()),local=float(DB(chosen[...,1]).mean()),sat=float(chosen[...,2].mean()),dark=float(chosen[...,3].mean()),
                          full_mse=float(chosen[...,0].mean()),local_mse=float(chosen[...,1].mean()))
                if follow:
                    out=[extra[k][0][l,i,j] for k,(i,j) in zip(members,seq)];tr=np.array([extra[k][1][l,i,j] for k,(i,j) in zip(members,seq)])
                    vals.update(fused_full=float(DB(np.array(out)[:,0]).mean()),fused_local=float(DB(np.array(out)[:,1]).mean()),correct=float(100*tr[:,:,0].mean()),false=float(100*tr[:,:,1].mean()),tracking_loss=float(tr[:,:,2].mean()))
                family[f][name][m]=vals
    controls=list(family[families[0]][LIGHTS[0]]['plan'])
    summary={}
    for label in ('all','dynamic',*LIGHTS):
        sl=LIGHTS if label=='all' else (LIGHTS[1:] if label=='dynamic' else (label,))
        by=[]
        for f in families:
            rr=[family[f][l] for l in sl];by.append({k:({g:float(np.mean([e[k][g] for e in rr])) for g in controls} if isinstance(rr[0][k],dict) else float(np.mean([e[k] for e in rr]))) for k in rr[0]})
        statsrows={k:({g:stats([r[k][g] for r in by]) for g in controls} if isinstance(by[0][k],dict) else stats([r[k] for r in by])) for k in by[0]}
        comp={}
        for m,n in [('plan','sensor'),('plan','observed_sensor'),('plan','wrong'),('plan','photo'),('plan','best_fixed_loo'),('plan','short_long'),('plan','long_short'),('observed_sensor','observed_photo')]:
            comp[m+'_vs_'+n]={g:stats([(r[m][g]-r[n][g])*(-1 if g in ('tracking_loss','sat','dark','full_mse','local_mse','false') else 1) for r in by]) for g in controls}
        summary[label]=dict(absolute=statsrows,paired=comp)
    path='summary-final.json' if follow else 'summary.json'
    write(H/'dev'/path,dict(families=family,fixed=config,oracle_choices=choices,summary=summary))
    for l in ('all','dynamic',*LIGHTS):
        t=summary[l];a=t['absolute'];p=t['paired']
        print(l,'oracle full / local',a['full_bound']['mean'],a['full_bound']['ci'],a['local_bound']['mean'],a['local_bound']['ci'],'plan v S',p['plan_vs_sensor']['full']['mean'],p['plan_vs_sensor']['full']['ci'],'plan v late',p['plan_vs_observed_sensor']['full']['mean'])
if __name__=='__main__':
    import sys
    main(len(sys.argv)>1 and sys.argv[1]=='final')
