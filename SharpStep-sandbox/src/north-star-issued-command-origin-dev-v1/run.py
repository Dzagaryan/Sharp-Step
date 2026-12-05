import argparse,importlib.util,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
OLD=H.parent/'north-star-wide-modality-forecast-dev-v1'
sys.path.insert(0,str(OLD))
s=importlib.util.spec_from_file_location('original_ablation',OLD/'run.py');orig=importlib.util.module_from_spec(s);s.loader.exec_module(orig)
fit=orig.fit;feat=orig.feat
MODES=['R','Y','Q','J','RY','RQ','RJ']
COL={'Y':np.array([0,13]),'Q':np.r_[np.arange(1,13),np.arange(14,26)],'J':np.arange(26)}

def arrays(r):
    old=r['x'];m={}
    if 'R' in old:m['R']=np.asarray(old['R'])
    for name,cols in COL.items():
        if 'J' in old:
            m[name]=np.asarray(old['J'])[cols]
            if 'R' in old:m['R'+name]=np.r_[m['R'],m[name]]
        if 'J_center' in old:m[name+'_center']=np.asarray(old['J_center'])[cols]
    return m

def origin(base,spec):
    p=base/'cases'/(spec['clip_id']+'-base');rows=feat.read(p/'branch.json')['applied']
    with np.load(p/'actors.npz') as a:bus=a['body_request'].astype(float);joint=a['joint_target'].astype(float);ts=a['time_s'];acts=a['raw_actor']
    with np.load(p/'physics/trajectory.npz') as z:
        np.testing.assert_array_equal(z['body_command_m_s_rad_s'][0,1:],bus)
        np.testing.assert_array_equal(z['joint_target_issued_rad'][0,1:],joint)
        np.testing.assert_allclose(z['joint_target_issued_s'][1:],ts,atol=1e-9,rtol=0)
    assert spec.get('heading_target') is None
    wp=np.array(spec['command_waypoints']);plan=np.column_stack([np.interp(ts,wp[:,0],wp[:,i]) for i in range(1,4)])
    np.testing.assert_allclose(bus[:,:2],plan[:,:2],atol=1e-8,rtol=0)
    design=feat.read(base/'design.json');yaw=0.;expected=[]
    for a in rows:
        if a['u'] is not None:yaw=float(np.clip(-2.4*((a['u']-191.5)/220.8-design['angular_reference_tangent']),-.7,.7))
        expected.append(yaw)
    err=float(np.max(abs(bus[:,2]-expected)));assert err<=1e-7
    return dict(route=spec['clip_id'],ticks=len(ts),scheduled_unique=[np.unique(plan[:,i]).tolist() for i in range(3)],
       actual_unique=[len(np.unique(bus[:,i])) for i in range(3)],actual_min=bus.min(0).tolist(),actual_max=bus.max(0).tolist(),actual_sd=bus.std(0).tolist(),
       joint_min=joint.min(0).tolist(),joint_max=joint.max(0).tolist(),joint_sd=joint.std(0).tolist(),joint_unique=[len(np.unique(joint[:,i])) for i in range(12)],
       yaw_vs_observed_visual_rule_max_error=err,yaw_differs_from_plan=int(np.sum(abs(bus[:,2]-plan[:,2])>1e-7)),actor_shape=list(acts.shape),waypoints=wp.tolist())

def execute(out):
    out.mkdir(exist_ok=True,parents=True);sets={};traces={}
    for split,base in [('TRAIN',feat.W),('DEV',feat.A)]:
        specs=feat.read(base/'design.json')['clips'];traces[split]=[origin(base,s) for s in specs]
        records=[r for s in specs for r in feat.examples(split,s['clip_id'])];sets[split]=records
        for r in records:r['available']=arrays(r);r['common']=orig.common(r)
    models={};old=feat.read(OLD/'fitted.json')
    for k in MODES:
        rows=[(r['available'][k],r['y']) for r in sets['TRAIN'] if r['common']]
        assert len(rows)==282;models[k]=fit(rows,0)
        if k in ['R','J','RJ']:
            for key in models[k]:np.testing.assert_allclose(models[k][key],old[k][key],rtol=0,atol=1e-12)
    prior=feat.read(OLD/'predictions.json');metrics={};pred={}
    for split,rr in sets.items():
        pred[split]=[];metrics[split]={}
        for r,o in zip(rr,prior[split],strict=True):
            assert (r['i'],r['route'],r['y'])==(o['i'],o['route'],o['y'])
            risks={k:orig.probability(models[k.removesuffix('_center')],v) for k,v in r['available'].items()}
            for k in ['R','J','RJ','J_center']:
                assert (k in risks)==(k in o['risk'])
                if k in risks:np.testing.assert_allclose(risks[k],o['risk'][k],atol=1e-13,rtol=0)
            pred[split].append(dict(route=r['route'],frame=r['i'],tick=r['tick'],label=r['y'],c=r['scheduled'],common=r['common'],source=r['src'],risk=risks))
        rows=pred[split]
        for stage in ('common','own'):
            group={};metrics[split][stage]=group
            for k in MODES+['Y_center','Q_center','J_center']:
                eligible=[r for r in rows if k in r['risk'] and (stage=='own' or r['common'])]
                def measure(rr):return orig.metrics([r['label'] for r in rr],[r['risk'][k] for r in rr])
                group[k]=dict(pooled=measure(eligible),routes={s:measure([r for r in eligible if r['route']==s]) for s in sorted(set(r['route'] for r in rows))})
    g=metrics['DEV']['common'];diff={}
    for a,b in [('J','Y'),('J','Q'),('Q','Y'),('RJ','RY'),('RJ','RQ'),('RQ','RY'),('RY','R'),('RQ','R'),('RJ','R'),('Y_center','Q_center'),('J_center','Y_center'),('J_center','Q_center')]:
        d={}
        for k in ('log_loss','brier','auc','ap'):
            vals={s:(g[a]['routes'][s][k]-g[b]['routes'][s][k])*(-1 if k in ['log_loss','brier'] else 1) for s in sorted(g[a]['routes']) if g[a]['routes'][s][k] is not None and g[b]['routes'][s][k] is not None}
            d[k]=dict(per_route=vals,**orig.stat(list(vals.values())))
        diff[a+' vs '+b]=d
    for key,data in [('models',models),('predictions',pred),('origin',traces),('results',dict(metrics=metrics,paired=diff))]:orig.out(out/(key+'.json'),data)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);a=p.parse_args();execute(a.out)
