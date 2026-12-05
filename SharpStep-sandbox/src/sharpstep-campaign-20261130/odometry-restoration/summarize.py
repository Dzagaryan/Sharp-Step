from common import *
def avg(x):
    vals=[v for v in x if v is not None]
    return np.mean(vals) if vals else None
def summarize():
    rng=np.random.default_rng(216488);bs=rng.integers(15,size=(50000,15));overall={}
    for l,ms in LIGHTS:
        routes=[];diag=[];costs={}
        for spec in specs()[30:45]:
            key=spec['clip_id']
            neural=read(BASE/'temporal-network/evaluation/val/841135'/key/f'{l}.json')['windows']
            rows=[]
            for start in (38,98):
                obj=read(HERE/'evaluate'/key/f'{start}-{l}.json');diag.append(obj['diagnostics'])
                row={}
                for m,d in obj['methods'].items():
                    costs.setdefault(m,[]).extend(d['cost_ms'])
                    row[m]=dict(full=d['four'][0],crop=d['four'][1],near_db=d['four'][2],mse=d['four'][3],pair=d['pair'][0],flow=obj['flows'][m][0],near_flow=obj['flows'][m][1])
                    for phase in ('standard','gaussian'):
                        for region in ('all','near'):
                            t=d['tracks'][phase].get(region)
                            for measure in ('epe','ret'):
                                row[m][f'{phase}_{region}_{measure}']=t[measure] if t else None
                row['single']=dict(full=obj['raw'][0],crop=obj['raw'][1],near_db=obj['raw'][2],mse=obj['raw'][3])
                for method in ('rgb','video','motion'):
                    n=neural[str(start)][f'{ms}-{method}']
                    metrics=n['rgb'];row['network_'+method]=dict(full=metrics['db'][0],crop=metrics['db'][1],mse=metrics['mse'][0])
                    for phase in ('standard','gaussian'):
                        for region in ('all','near'):
                            t=n['tracks'][phase].get(region)
                            for measure in ('epe','ret'):
                                row['network_'+method][f'{phase}_{region}_{measure}']=t[measure] if t else None
                rows.append(row)
            routes.append({k:{field:avg([x[k][field] for x in rows]) for field in v.keys()} for k,v in rows[0].items()})
        means={k:{field:avg([r[k][field] for r in routes]) for field in v} for k,v in routes[0].items()}
        for v in means.values():v['pooled']=10*np.log10(255**2/v['mse'])
        comparisons={}
        for a,b in [('fixed','gyro'),('fixed','command'),('stereo','fixed'),('stereo','gyro'),('stereo','dis'),('stereo_dis','dis'),('stereo_dis','gyro_dis'),('fixed_dis','dis'),
                    ('gyro_dis','dis'),('oracle','dis'),('oracle_visible','dis'),('oracle_visible','stereo'),('oracle_pose_stereo','stereo'),('encoder_true_depth','stereo'),
                    ('oracle_pose_fixed','fixed'),('oracle','stereo'),('oracle_dis','dis'),('stereo_dis','network_video'),('stereo_dis','network_motion'),('oracle_visible','network_motion'),('network_motion','network_video')]:
            out={}
            for f in set(means[a]) & set(means[b]):
                if f in ('pooled','mse'):continue
                ar=np.array([r[a].get(f) for r in routes],dtype=float);bv=np.array([r[b].get(f) for r in routes],dtype=float)
                valid=np.isfinite(ar*bv)
                if not valid.any():continue
                ar,bv=ar[valid],bv[valid]
                sample=bs if valid.all() else np.random.default_rng(216488).integers(len(ar),size=(50000,len(ar)))
                delta=(bv-ar) if (f.endswith('epe') or 'flow' in f) else (ar-bv)
                out[f]=[delta.mean(),*np.quantile(delta[sample].mean(1),[.025,.975])]
            am,bm=[np.array([r[n]['mse'] for r in routes]) for n in (a,b)]
            out['pooled']=[10*np.log10(bm.mean()/am.mean()),*np.quantile(10*np.log10(bm[bs].mean(1)/am[bs].mean(1)),[.025,.975])]
            comparisons[f'{a}-{b}']=out
        stats={k:avg([t[k] for t in diag]) for k in diag[0] if not isinstance(diag[0][k],list)}
        stats['stereo_ms']=np.quantile(np.concatenate([t['stereo_ms'] for t in diag]),[.5,.95]).tolist()
        cpu={m:np.quantile(t,[.5,.95]).tolist() for m,t in costs.items()}
        overall[l]=dict(means=means,comparisons=comparisons,per_route=routes,right_and_odom=stats,cpu_ms=cpu,track_denominator={scope:sum(any(row is not None for row in [r['stereo']['standard_'+scope+'_epe']]) for r in routes) for scope in ('all','near')})
    write(HERE/'results.json',overall)
if __name__=='__main__':summarize()
