"""Общие 360 ID и парные варианты прогноза на собственных физических путях."""
import importlib.util,itertools,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent
P=H.parent/'north-star-affine-ready-notify-dev-v1'
s=importlib.util.spec_from_file_location('old_ready_stats',P/'summarize.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
D=read(H/'design.json')
def effect(v):
    x=np.asarray(v,float);r=np.random.default_rng(D['bootstrap_seed'])
    if not len(x):return dict(n=0,mean=None,ci=None)
    return dict(n=len(x),mean=float(x.mean()),ci=np.quantile(x[r.integers(0,len(x),(20000,len(x)))].mean(1),[.025,.975]).tolist(),values=x.tolist(),wins=int((x>0).sum()),ties=int((x==0).sum()))
def band(rows):
    b=old.pool(rows);y=[r['hold_act_error'] for r in rows]
    def ms(key):
        v=[r[key] for r in rows if r[key] is not None]
        return dict(p95=old.old.quant(v),min=float(min(v)) if v else None,max=float(max(v)) if v else None,n=len(v))
    b.update(raw_hold_act_penalty=float(np.mean([8. if x is None else min(x,8.) for x in y])),raw_hold_correct=sum(x is not None and x<=1.5 for x in y),predict_p95_ms=ms('predict_ms')['p95'],predict_duration=ms('predict_ms'),most_recent_sensor_age=ms('sample_to_motor_ms'),most_recent_command_age=ms('command_to_motor_ms'))
    return b
def delivery_age(rid,arm):
    path=H/'cases'/(rid+'-'+arm);acts=read(path/'events.json')['acts']
    rec={}
    with np.load(path/'delivery.npz') as z:
        for name,field in [('gyro','last_sensor_native'),('command','last_command_native')]:
            t=z[name+'_native'];h=z[name+'_host'];ms=[]
            for a in acts:
                if a['selected'] is None or a['selected']>=60 or a[field] is None:continue
                k=int(np.argmin(abs(t-a[field])));assert t[k]==a[field] and h[k]<=a['poll_host']
                ms.append(1000*(a['poll_host']-h[k]))
            rec[name]=dict(n=len(ms),p95_host_ms=old.old.quant(ms),range_ms=[min(ms),max(ms)] if ms else [])
    return rec
def main(folder):
    cases={};rows={};pairs={};names=[c['route'] for c in D['clips'] if not c['repeat']]
    for n,a in D['assignments']:
        k=n+'-'+a;o=read(H/folder/(k+'.json'));rs=o['rows'];rows[k]=rs
        cases[k]=dict(anchor=o['anchor'],qualified_anchor=o['initial_qualified'],witness=o['physical_ray'],health=o['clock'],delivery_host_age=delivery_age(n,a),retired=o['retired'],motors=o['actual_actions'],primary=band(rs[:60]),tail=band(rs[60:]),all72=band(rs))
    for c in D['clips']:
        n=c['clip_id'];pairs[n]={}
        for a,b in itertools.combinations(D['arms'],2):
            with patch.object(old,'H',H):v=old.motions(n,a,b,cases)
            t=v['motors']['raw_actor']['first'];z1=H/'cases'/(n+'-'+a);z2=H/'cases'/(n+'-'+b)
            with np.load(z1/'vision/frames.npz') as x,np.load(z2/'vision/frames.npz') as y:
                l=72 if t is None else int(np.searchsorted(x['subframe_s'][:,-1],t/50+1e-10,side='right'))
                for key in ('raw','enhanced'):np.testing.assert_array_equal(x[key][:l],y[key][:l])
            X=cases[n+'-'+a]['anchor'];Y=cases[n+'-'+b]['anchor'];v['same_central_xyz']=bool(X and Y and X.get('exact_valid') and Y.get('exact_valid') and np.linalg.norm(np.array(X['exact_xyz'])-Y['exact_xyz'])<.0001)
            v['n_prefix_verified']=l;pairs[n][a+'_vs_'+b]=v
    primary={a:band([r for n in names for r in rows[n+'-'+a][:60]]) for a in D['arms']}
    paired={};gates={}
    for a,b in [('H','GI'),('GI','GCI'),('H','C'),('GI','C')]:
        aa='ready-'+a;bb='ready-'+b;key=b+'_minus_'+a;m={}
        for field,sgn in [('correct_and_in_33ms',1),('correct_at_use',1),('act_penalty',-1),('act_aim_deg',-1),('p95_common_ms',-1)]:
            pairs0=[(cases[n+'-'+aa]['primary'][field],cases[n+'-'+bb]['primary'][field]) for n in names]
            m[field]=effect([sgn*(y-x) for x,y in pairs0 if x is not None and y is not None])
        paired[key]=m;ra=sum(cases[n+'-'+aa]['primary']['correct_and_in_33ms']>=57 for n in names);rb=sum(cases[n+'-'+bb]['primary']['correct_and_in_33ms']>=57 for n in names)
        g=dict(extra_six=primary[bb]['correct_and_in_33ms']-primary[aa]['correct_and_in_33ms']>=6,lower_penalty=primary[bb]['act_penalty']<primary[aa]['act_penalty'],reliable_kept=rb>=ra,new_p95_in_budget=primary[bb]['p95_common_ms'] is not None and primary[bb]['p95_common_ms']<=1000/30)
        g['passed']=all(g.values());g['reliable_initial']=ra;g['reliable_new']=rb;gates[key]=g
    replay={}
    for a in D['arms']:
        n=names[0];u=H/'cases'/(n+'-'+a);v=H/'cases'/(n+'-repeat-'+a)
        with np.load(u/'actors.npz') as x,np.load(v/'actors.npz') as y:
            diff=np.any(x['raw_actor']!=y['raw_actor'],axis=1).sum()
        with np.load(u/'vision/frames.npz') as x,np.load(v/'vision/frames.npz') as y:
            images=np.any(x['enhanced']!=y['enhanced'],axis=(1,2,3)).sum()
        replay[a]=dict(different_12D=int(diff),different_RGB=int(images))
    return dict(primary=primary,paired=paired,gate=gates,pairs=pairs,cases=cases,repeat=replay)
if __name__=='__main__':
    v=main(sys.argv[1]);p=H/'results.json'
    if '--check' in sys.argv:assert v==read(p)
    else:p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
