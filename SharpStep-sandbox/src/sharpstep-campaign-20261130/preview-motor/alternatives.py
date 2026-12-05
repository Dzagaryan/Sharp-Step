"""Replay previously frozen causal geometric alternatives on actual physically executed dose lanes."""
import numpy as np
from evaluate import D,MODE,read,est,write
from controller import angular,measured_rotation,frame_indices,MID,F
shift=read(D.parent/'selection.json')['px_native_per_rad_s']*np.array([0.,-.30,.30])
coef=np.asarray(read(D.parent.parent/'causal-peer-audit/transfer-audit.json')['three_axis'])
def sign_index(error,good):
    return int(np.argmin(abs(error+shift))) if good else 0
def one(r):
    p=D/'runs'/r['key']/'zero';d=read(p/'decision.json');cut=d['t'];goal=cut+.055
    frame,old,now=frame_indices(cut)
    with np.load(p/'physics/trajectory.npz') as z:
        ok=z['time_s']<=cut+1e-9;t=z['time_s'][ok];g=z['imu'][0,ok,:3]
    assert np.isclose(t[-1],cut)
    latest=np.array([d['tracking']['last_xy']]);prev=np.array([d['tracking']['prior']]);good=d['tracking']['seen']
    prevrot=measured_rotation(t,g,old,now,cut);rot=measured_rotation(t,g,now,goal,cut)
    relative=latest-angular(prevrot,prev)
    if not good:relative[:]=0
    straight=angular(rot,latest)+relative*((goal-now)/(now-old))
    target=d['readout']['target_xy'][0];anchor=float(straight[0,0]-target)
    x,y=(latest[0]-MID)/F
    grad=F*np.array([y,-x*y,1+x*x])@coef
    u=d['true_yaw'];ridge=d['estimates_native_px']['sensor']
    predictors=dict(gyro=anchor,gyro3=anchor+grad*u,half=(anchor+ridge)/2,half3=(anchor+ridge)/2+grad*u,ridge3=ridge+grad*u)
    losses={m:r['outcomes'][sign_index(v,good)]['loss'] for m,v in predictors.items()}
    arms={m:sign_index(v,good) for m,v in predictors.items()}
    vals=[d['estimates_native_px']['hyp'+str(j)] for j in range(3)]
    actual=int(np.argmin(abs(np.array([-abs(d['base']),0,abs(d['base'])])-u)))
    allcost=[r['outcomes'][sign_index(value,good)]['loss'] for value in vals]
    assert np.isclose(allcost[actual],r['outcomes'][r['arm']['plan']]['loss'])
    for mode in ('plan','sensor'):
        losses[mode]=r['outcomes'][r['arm'][mode]]['loss']
    losses['uniform_unrelated']=float(np.mean(allcost));losses['uniform_wrong']=float(np.mean([v for j,v in enumerate(allcost) if j!=actual]))
    return dict(key=r['key'],family=r['family'],arms=arms,losses=losses)
def main():
    records=[one(r) for r in read(D/'audit/branch-results.json')];fams=sorted(set(r['family'] for r in records))
    values={m:np.array([np.mean([r['losses'][m] for r in records if r['family']==f]) for f in fams]) for m in records[0]['losses']}
    pair={}
    for m,b in [('gyro3','gyro'),('half3','half'),('ridge3','sensor'),('plan','gyro'),('plan','half'),('plan','gyro3'),('plan','half3'),('plan','ridge3'),('plan','uniform_unrelated'),('plan','uniform_wrong')]:
        pair[m+'_vs_'+b]=est(values[b]-values[m])
    d=values['uniform_wrong']-values['plan'];n=values['uniform_wrong']-values['sensor']
    inds=np.random.default_rng(6312040).integers(len(d),size=(20000,len(d)));den=d[inds].mean(1);num=n[inds].mean(1)
    write(D/'alternatives.json',dict(means={k:float(v.mean()) for k,v in values.items()},gain=pair,
             reliability_breakeven=float(n.mean()/d.mean()),reliability_ci=np.percentile((num/den)[np.abs(den)>1.e-12],[2.5,97.5]).tolist(),raw=records))
if __name__=='__main__':main()
