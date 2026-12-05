from pathlib import Path
import hashlib
import json
import sys
import joblib
import numpy as np
from scipy.spatial.transform import Rotation
from bank import HERE,OLD,source,original
from fit import SIZES,read,event_truth,forecasts,combine
import memory
from observer import Observer

def optical(p):
    p=np.asarray(p);r=Rotation.from_rotvec(p[:,3:]).as_matrix()
    ray=np.einsum('npi,nij->npj',original.PIXELS[None]-p[:,None,:3],r)
    return np.array([96.,54.])-120*ray[:,:,1:]/ray[:,:,:1]
def distance(a,b):
    return np.linalg.norm(a-b,axis=-1).mean(axis=-1)
def mean(v):return float(np.mean(v))
def summ(values):
    rng=np.random.default_rng(1284627)
    indices=rng.integers(len(values),size=(20000,len(values)))
    v=np.array(values)
    return dict(mean=mean(v),ci95=np.quantile(v[indices].mean(axis=1),[.025,.975]).tolist(),median=float(np.median(v)),positive=int((v>0).sum()))
def metrics(y,z,m,d):
    a,b,p=map(optical,(y,z,m));am,bm=optical(m-d),optical(m+d)
    true_mid=(a+b)/2;true_d=(b-a)/2;pred_d=(bm-am)/2
    blind=(distance(a,p)+distance(b,p))/2
    informed=(distance(a,am)+distance(b,bm))/2
    wrong=(distance(a,bm)+distance(b,am))/2
    radius=distance(b,a)/2
    oracle_error=distance(true_mid,p)
    partial=distance(true_d,pred_d)
    miderr=p-true_mid
    nm=np.linalg.norm(miderr,axis=-1);nr=np.linalg.norm(true_d,axis=-1);nd=np.linalg.norm(pred_d,axis=-1)
    ca=np.sum(miderr*true_d,axis=-1)/np.maximum(1e-9,nm*nr)
    cd=np.sum(pred_d*true_d,axis=-1)/np.maximum(1e-9,nd*nr)
    out=dict(blind=blind,informed=informed,gain=blind-informed,wrong=wrong,wrong_gain=wrong-informed,
             projected_center_nonlinearity=distance(p,(am+bm)/2),
             radius=radius,separation=radius*2,midpoint_epe=oracle_error,
             oracle_response_gain=blind-oracle_error,delta_epe=partial,delta_gain=radius-partial,
             oracle_midpoint_with_fitted_response=partial,perfect_readback=0*partial,
             absolute_cos_midpoint_error_response=np.abs(ca).mean(1),signed_cos_response=cd.mean(1),
             midpoint_error_above_radius=(nm>nr).mean(1),word_improves_both=((distance(a,p)>distance(a,am))&(distance(b,p)>distance(b,bm))).astype(float))
    for prob in (.01,.1):
        complete=(1-prob)*distance(a,am)+prob*distance(b,bm)
        stay=(1-prob)*distance(a,am)+prob*distance(b,am)
        weighted=optical(m+(2*prob-1)*d)
        weighted_risk=(1-prob)*distance(a,weighted)+prob*distance(b,weighted)
        out[f'rare_{prob}_informed']=complete
        out[f'rare_{prob}_gain_to_nominal']=stay-complete
        out[f'rare_{prob}_gain_to_weighted']=weighted_risk-complete
        out[f'rare_{prob}_oracle_bound']=prob*radius*2
    return out,dict(policy=a,hold=b,mid=p,policy_hat=am,hold_hat=bm)
def legacy(split):
    src=source(split);obs=Observer()
    sp=json.loads((src/'design.json').read_text())['clips'][::2]
    allm=[];alld=[]
    for row in sp:
        cap=src/'captures'/row['clip_id'];m=original.read_np(cap/'motor.npz');s=original.read_np(cap/'physics/trajectory.npz')
        j=original.ix(m['time_s'],row['fork']);i=original.ix(s['time_s'],row['fork'])
        args=(m['actor_input'][j],m['previous'][j],s['imu'][0,i-8:i+1],s['joints'][0,i-4],s['contacts_n'][0,i-3:i+1],
              s['foot_position_b_m'][0,i],m['scale'],m['offset'],m['order'])
        a=obs.forecast(*args,m['proposal'][j]);b=obs.forecast(*args,m['previous'][j])
        a=np.stack([a[k] for k in (20,50)]);b=np.stack([b[k] for k in (20,50)])
        allm.append((a+b)/2);alld.append((b-a)/2)
    return np.array(allm),np.array(alld)
def precompute(model,data,old,split):
    nom,direct,diff,stats=forecasts(model,data)
    heads=joblib.load(HERE/'models'/f"adapt-{model['size']}.joblib")
    nom.update(memory.use(model,data,heads,split))
    diff['legacy']=old[1]
    return nom,direct,diff,stats
def mids(common,direct,selected,old_mid):
    tab={'legacy':old_mid,'direct':direct}
    for model,n in common.items():
        tab[model+'_nominal']=n
        center=n+selected
        tab[model+'_prior']=center;tab[model+'_blend']=(3*center+direct)/4
    return tab
def write(p,x):
    (HERE/p).write_text(json.dumps(x,indent=2)+'\n')
def hashfile(p):return hashlib.sha256((HERE/p).read_bytes()).hexdigest()
def validation():
    b=read('validation');old=legacy('validation')
    y,z=event_truth(b);curve={};recipes={}
    for size in SIZES:
        model=joblib.load(HERE/'models'/f'{size}.joblib')
        memory.fit_adapt(model,combine(size),size)
        nom,direct,diffs,stats=precompute(model,b,old,'validation')
        per={};recipe={}
        for h in (0,1):
            # Differential chosen by its own conditional effect about a common reference forecast.
            y0=y[:,h];z0=z[:,h];ref=nom['ensemble'][:,h]
            diff_cv={k:mean(metrics(y0,z0,ref,d[:,h])[0]['delta_epe']) for k,d in diffs.items()}
            key=min(diff_cv,key=diff_cv.get);dd=diffs[key]
            prior=mids(nom,direct,dd,old[0])
            blind_cv={k:mean(metrics(y0,z0,m[:,h],dd[:,h])[0]['blind']) for k,m in prior.items()}
            best=min(blind_cv,key=blind_cv.get);m=prior[best][:,h]
            output,points=metrics(y0,z0,m,dd[:,h])
            baseline={}
            for name,d in diffs.items():
                stat,_=metrics(y0,z0,m,d[:,h])
                baseline[name]={k:mean(stat[k]) for k in ('gain','delta_epe','wrong_gain')}
            k=str((20,50)[h])
            per[k]=dict(baseline=best,response=key,estimates={k:summ(v) for k,v in output.items()},
                        blind_cv=blind_cv,delta_cv=diff_cv,all_responses=baseline)
            recipe[k]=dict(baseline=best,response=key)
        curve[str(size)]=dict(horizons=per,fkstats={k:mean(v) for k,v in stats.items()})
        recipes[str(size)]=recipe
    write('validation/scale.json',curve)
    selected=recipes['174']
    write('frozen.json',dict(train_families=174,selected=selected,sha256={p:hashfile(p) for p in
          ('models/174.joblib','models/adapt-174.joblib','memory.py','CONTACT-DETAIL.md','MEMORY.md','bank.py','fit.py','physical.py','predictors.py','study.py','PROTOCOL.md','validation/scale.json')}))
def test():
    f=json.loads((HERE/'frozen.json').read_text())
    for p,s in f['sha256'].items():assert hashfile(p)==s,p
    b=read('test');m=joblib.load(HERE/'models/174.joblib');old=legacy('test')
    y,z=event_truth(b);nom,direct,dd,stats=precompute(m,b,old,'test');report={};tables=[];points={}
    for hi,h in enumerate((20,50)):
        select=f['selected'][str(h)]
        diff=dd[select['response']]
        p=mids(nom,direct,diff,old[0])[select['baseline']]
        output,pts=metrics(y[:,hi],z[:,hi],p[:,hi],diff[:,hi])
        report[str(h)]={k:summ(v) for k,v in output.items()}
        for name,val in pts.items():points[str(h)+'_'+name]=val
        for name,val in dict(mid=p[:,hi],delta=diff[:,hi],actual_policy=y[:,hi],actual_hold=z[:,hi]).items():points[str(h)+'_pose_'+name]=val
        alternatives={}
        for k,d in dd.items():
            val,_=metrics(y[:,hi],z[:,hi],p[:,hi],d[:,hi])
            alternatives[k]={name:summ(val[name]) for name in ('gain','delta_gain','signed_cos_response')}
        report[str(h)]['same_midpoint_responses']=alternatives
        original_result,_=metrics(y[:,hi],z[:,hi],old[0][:,hi],old[1][:,hi])
        report[str(h)]['old_to_new_common']=summ(original_result['blind']-output['blind'])
        report[str(h)]['old_to_new_read']=summ(original_result['informed']-output['informed'])
        for i,k in enumerate(b['id']):tables.append(dict(id=k,horizon=h,terrain=b['terrain'][i],**{key:float(v[i]) for key,v in output.items()}))
    write('test/results.json',dict(horizons=report,fkstats={k:summ(v) for k,v in stats.items()},training_fk_basis_condition=m['condition']))
    write('test/families.json',tables);np.savez_compressed(HERE/'test/predictions.npz',id=b['id'],**points)
if __name__=='__main__':validation() if sys.argv[1]=='validation' else test()
