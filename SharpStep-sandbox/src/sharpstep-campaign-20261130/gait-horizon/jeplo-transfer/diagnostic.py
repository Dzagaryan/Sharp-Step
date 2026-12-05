import numpy as np
from transfer import H,read,prepare,baseline,loader,adapt,predict,play,price,write
from transfer import calc_target,edges
sel=read(H/'selection.json');opts=sel['policy_val']['B']
key=min([k for k in opts if not k.endswith('/0.0')],key=opts.get)
lab,scale=key.split('/');out={}
for name in ('EIL_Mask2','EIL_Stairs'):
    d=prepare(name,np.array(sel['thresholds']));v=baseline(d,sel['base']);b=predict(loader('B-'+lab),d,'B',True)
    yy=adapt(loader('contact-teacher'),d);teacher=v.copy()
    for j in range(6):teacher[:,j,:6-j]+=yy[:,j:]
    # Reconstruct proximity by the sum over equal centered per-slot RBFs in the two nearest-offset columns.
    # Instead use raw source events and selected centers, so before/after distances remain directly interpretable.
    with np.load(H/(name+'-source.npz')) as z:
        _,up,_=edges(z['low'][:,30:34],np.array(sel['thresholds']))
        times=np.unique(np.concatenate([z['low_src'][idx] for idx in up if len(idx)]))
    x=d['c'][:,:,None]+np.arange(-20,21,10)*.001
    ix=times.searchsorted(x);q=np.minimum(abs(x-times[(ix-1).clip(0,len(times)-1)]),abs(x-times[ix.clip(0,len(times)-1)])).clip(0,.25)
    low=np.take_along_axis(d['cost'],q.argmin(2)[:,:,None],axis=2)[:,:,0]
    high=np.take_along_axis(d['cost'],q.argmax(2)[:,:,None],axis=2)[:,:,0]
    valid=(q.max(2)-q.min(2))>1e-7
    out[name]={k:price(d['cost'],play(p,5,'rolling')).mean(0).tolist() for k,p in [('positive_B',v+float(scale)*b),('unshrunk_teacher',teacher),('base',v)]}
    out[name].update(closest_minus_farthest=float((low-high)[valid].mean()),paired_slots=int(valid.sum()),total_slots=valid.size)
write(H/'diagnostic.json',dict(positive_B=key,results=out))
