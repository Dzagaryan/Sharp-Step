"""If the camera accepts a revised ROI before readout, test readdressing it at the previous motor tick without trim."""
import cv2
import numpy as np
from evaluate import D,WIDTHS,est,read,write
cv2.setNumThreads(1)
def one(k):
    p=D/'runs'/k/'zero';d=read(p/'decision.json');g=read(D/'readout'/(k+'.json'))[0]
    assert g['dose']==0.
    future=cv2.imread(str(D/'readout'/(k+'-zero.png')),cv2.IMREAD_GRAYSCALE)
    with np.load(p/'optical-prefix.npz') as z:before=z[max(z.files,key=lambda t:int(t[5:]))]
    patch=cv2.getRectSubPix(before,(5,15),tuple(map(float,d['tracking']['last_xy'])))
    base=d['readout']['target_xy'][0];results={}
    for mode in ('fixed','sensor','plan'):
        center=base if mode=='fixed' or not d['tracking']['seen'] else base+d['estimates_native_px'][mode]
        err=min(48.,abs(g['truth'][0]-center)/2) if g['visible'] else 48.;res=[]
        for w in WIDTHS:
            c=int(np.rint(center));l=int(np.clip(c-w//2,0,384));end=int(np.clip(c+(w+1)//2,0,384))
            valid=False;correct=False
            if d['tracking']['seen'] and patch.std()>1.e-3 and end-l>=5:
                scores=cv2.matchTemplate(future[:,l:end],patch,cv2.TM_CCOEFF_NORMED);_,mx,_,loc=cv2.minMaxLoc(scores)
                valid=bool(mx>=.65);correct=bool(valid and g['visible'] and np.linalg.norm(np.array([loc[0]+l+2,loc[1]+7])-g['truth'])<=3.)
            if mode=='fixed':assert correct==g['measured'][str(w)]['accurate'] and valid==g['measured'][str(w)]['accepted']
            res.append(correct)
        results[mode]=dict(loss=err,correct=res)
    return results
def main():
    d=read(D/'design.json');r={s['clip_id']:one(s['clip_id']) for s in d['clips']};physical={x['key']:x for x in read(D/'audit/branch-results.json')}
    for s in d['clips']:
        k=s['clip_id'];g=physical[k];a=g['arm']['plan'];raw=read(D/'readout'/(k+'.json'))[a]
        r[k]['fixed_physical_plan']=dict(loss=g['outcomes'][a]['loss'],correct=[raw['measured'][str(w)]['accurate'] for w in WIDTHS])
    metrics={};pairs={}
    for name in next(iter(r.values())).keys():
        vals=np.array([[s['loss'],*[float(v) for v in s['correct']]] for s in [x[name] for x in r.values()]])
        metrics[name]=dict(mean_abs_px192=float(vals[:,0].mean()),correct_by_width=vals[:,1:].sum(0).astype(int).tolist())
    grps={f:[r[s['clip_id']] for s in d['clips'] if s['family']==f] for f in d['families']}
    for mode in ('sensor','plan'):
        pairs[mode]=dict(gain_vs_physical_plan=est([np.mean([x['fixed_physical_plan']['loss']-x[mode]['loss'] for x in g]) for g in grps.values()]),
              correct_vs_physical_plan_pp=[est([100*np.mean([float(x[mode]['correct'][j])-float(x['fixed_physical_plan']['correct'][j]) for x in g]) for g in grps.values()]) for j,w in enumerate(WIDTHS)])
    packet_gain=dict(loss=est([np.mean([x['sensor']['loss']-x['plan']['loss'] for x in group]) for group in grps.values()]),
                     correct_pp=[est([100*np.mean([float(x['plan']['correct'][j])-float(x['sensor']['correct'][j]) for x in group]) for group in grps.values()]) for j in range(len(WIDTHS))])
    write(D/'relocate.json',dict(widths=WIDTHS,means=metrics,comparisons=pairs,packet_increment_over_sensor=packet_gain,raw=r))
if __name__=='__main__':main()
