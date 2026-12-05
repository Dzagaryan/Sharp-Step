from study import *
from pathlib import Path
KEYS=('sensor','current','prior_change','swap_old','swap_older','integrated','constant')
METRICS=('px192_1m','deg_stim','mm_tsif')
def ci(a):
    a=np.asarray(a,'f8')
    if not len(a):return None
    ids=np.random.default_rng(349171).integers(len(a),size=(40000,len(a)));dist=a[ids].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(dist,[.025,.975]).tolist(),missions=len(a),win=int((a>0).sum()),range_loo=[float((a.sum()-a.max())/(len(a)-1)),float((a.sum()-a.min())/(len(a)-1))] if len(a)>1 else None)
def quant(arr):
    v=np.concatenate(arr);weights=np.concatenate([np.full(len(x),1/(len(arr)*len(x))) for x in arr]);idx=np.argsort(v)
    return {str(q):float(np.interp(q,np.cumsum(weights[idx]),v[idx])) for q in [.5,.9]}
def main():
    nd=DES['grandtour']['holdout'];data={n:dict(np.load(HERE/'predictions'/(n+'.npz'))) for n in nd}
    result={};by={}
    for cut in CUTS:
        result[cut]={};by[cut]={}
        for n,d in data.items():
            ncut=np.sum(d['next_packet_s']<=cut*.001+1e-8)
            by[cut][n]=dict(n=len(d['t']),new_packets_at_cut=int(ncut),new_packets_by_target=int(np.sum(d['next_packet_s']<=.080+1e-8)),next_strong_changes_at_cut=int(np.sum(d['next_change_s']<=cut*.001+1e-8)),next_strong_changes_by_target=int(np.sum(d['next_change_s']<=.080+1e-8)),methods={m:d[f'{cut}_{m}_error'].mean(0).tolist() if len(d['t']) else None for m in KEYS})
        for mask in ('all','x','y','yaw'):
            subset={n:(np.ones(len(d['t']),bool) if mask=='all' else d['axis'][:,('x','y','yaw').index(mask)]) for n,d in data.items()}
            rows={n:{m:d[f'{cut}_{m}_error'][subset[n]] for m in KEYS} for n,d in data.items() if subset[n].any()}
            if not rows:result[cut][mask]=dict(n=0,missions=0);continue
            summary={m:{v:dict(mean=float(np.mean([r[m][:,i].mean() for r in rows.values()])),**quant([r[m][:,i] for r in rows.values()])) for i,v in enumerate(METRICS)} for m in KEYS}
            pairs=[(m,'current') for m in KEYS if m!='current']+[('constant','integrated'),('integrated','sensor'),('constant','sensor')]
            effects={f'{a}-{b}':{v:ci([np.mean(r[a][:,i]-r[b][:,i]) for r in rows.values()]) for i,v in enumerate(METRICS)} for a,b in pairs}
            result[cut][mask]=dict(n=sum(q.sum() for q in subset.values()).item(),missions=len(rows),measurements=summary,paired_effects=effects)
    fading={}
    for i,k in enumerate(METRICS):
        d=[(s['5_sensor_error'][:,i]-s['5_current_error'][:,i]).mean()-(s['60_sensor_error'][:,i]-s['60_current_error'][:,i]).mean() for s in data.values() if len(s['t'])]
        fading[k]=ci(d)
    source={n:read(HERE/'derived'/n/'manifest.json') for split in DES['grandtour'].values() for n in split}
    write(HERE/'results.json',dict(units=list(METRICS),by_cut=result,mission=by,delta_early_minus_late=fading,sources=source))
    for c in CUTS:
        r=result[c]['all'];print(c,r['n'],r['missions'],[(m,r['paired_effects']['sensor-current'][m]['mean'],r['paired_effects']['sensor-current'][m]['ci95']) for m in METRICS],flush=True)
if __name__=='__main__':main()
