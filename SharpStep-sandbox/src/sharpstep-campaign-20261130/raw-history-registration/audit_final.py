from analysis_reg import *
import hashlib,platform,subprocess
from scipy import stats
def main():
    con=D/'confirm';spec=read(con/'design.json')['clips']
    previous=[v for p in (D.parent/'cfa-independent/design.json',D.parent/'mosaic-fusion/confirm/design.json') for v in read(p)['clips']]
    for name in ('seed','scene_seed','trajectory_group_id'):
        assert len({v[name] for v in spec+previous})==105
    world=[]
    seen=[]
    for c in spec:
        k=c['clip_id'];p=con/'motion'/(k+'.npz');h=hashlib.sha256(p.read_bytes()).hexdigest();seen.append(h)
        outcome=read(con/'outcomes'/(k+'.json'));assert outcome['motion_sha256']==h
        starts=read(con/'images'/k/'complete.json')['windows'];assert starts==[38,98]
        vals=[]
        for s in starts:
            q=read(con/'scores'/k/f'{s}.json');assert min(q['age_ms'])>=-1e-8 and max(q['age_ms'])<=5.001
            vals.append(q['result']['rgb-past']['epe']-q['result']['sweep']['epe'])
            with np.load(con/'images'/k/f'{s}.npz') as ar:
                assert set(ar.files)=={'raw_50','centers'} and ar['raw_50'].shape==(12,216,384)
                assert ar['raw_50'].max()<=4095
        world.append(np.mean(vals))
    assert len(set(seen))==30
    v=np.asarray(world);sd=float(np.std(v,ddof=1));tci=stats.t.interval(.95,df=len(v)-1,loc=v.mean(),scale=sd/np.sqrt(len(v)))
    signed=np.random.default_rng(411046).choice([-1.,1.],size=(120000,len(v)))*v[None]
    p=(np.count_nonzero(abs(signed.mean(1))>=abs(v.mean()))+1)/(len(signed)+1)
    write(D/'audit.json',dict(disjoint_motion_seeds=105,disjoint_scene_seeds=105,distinct_new_logs=len(set(seen)),frames=720,all_windows_complete=True,accessible_only_observed_channels=True,gyro_receipt_cutoffs_valid=True,
         primary_epe_sd=sd,descriptive_t_interval=list(tci),descriptive_two_sided_sign_flip_p=p,
         cpu_model=subprocess.check_output(['lscpu'],text=True).split('Model name:')[1].splitlines()[0].strip(),platform=platform.platform()))
    panels={sc:{} for sc in ('0','1')}
    for sc in panels:
        for m in ['sweep','fixed4','rgb-past','half-direct','post-visual']:
            q=[]
            for key in range(1,16):
                w=[read(con/'panel-scores'/f'{key:04d}'/f'{s}.json')[sc]['result'][m] for s in (38,98)]
                ar={}
                for scope in ('panel','background'):
                    z=[a['tracks'][scope] for a in w if a['tracks'][scope]['n']>0]
                    ar[scope]={f:float(np.mean([a[f] for a in z])) if z else None for f in ('epe','ret')}
                q.append(ar)
            panels[sc][m]={scope:{f:float(np.mean([a[scope][f] for a in q if a[scope][f] is not None])) for f in ('epe','ret')} for scope in ('panel','background')}
    write(con/'panel-absolute.json',panels)
if __name__=='__main__':main()
