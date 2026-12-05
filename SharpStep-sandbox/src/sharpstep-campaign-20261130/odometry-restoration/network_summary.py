from common import *
def process(folder):
    overall={}
    for l,ms in (LIGHTS if folder=='network' else (LIGHTS[0],LIGHTS[2])):
        families=[]
        for spec in specs()[30:45]:
            key=spec['clip_id'];obs=[];counts=[]
            for start in (38,98):
                a=read(HERE/folder/key/f'{start}-{l}.json')
                if folder!='network':a.update({m:d for m,d in read(HERE/'network'/key/f'{start}-{l}.json').items()})
                row={}
                for m,d in a.items():
                    v=d['rgb'];row[m]=dict(full=v[0],crop=v[1],near2_db=v[2],mse=v[3])
                    for phase in ('standard','gaussian'):
                        for region in ('all','near'):
                            z=d['tracks'][phase].get(region)
                            for measure in ('epe','ret'):
                                row[m][f'{phase}_{region}_{measure}']=z[measure] if z else None
                obs.append(row)
            families.append({m:{k:np.nanmean([np.nan if r[m][k] is None else r[m][k] for r in obs]) if any(r[m][k] is not None for r in obs) else None for k in d} for m,d in obs[0].items()})
        means={m:{k:np.nanmean([np.nan if r[m][k] is None else r[m][k] for r in families]) for k in d} for m,d in families[0].items()}
        pairs=[('stereo_dis','dis'),('stereo_dis','gyro_dis'),('oracle_visible','dis'),('oracle_visible','stereo_dis')]
        if folder!='network':pairs += [('clock_stereo_dis','dis'),('clock_stereo_dis','gyro_dis'),('clock_stereo_dis','stereo_dis'),('clock_stereo_dis','clock_gyro_dis'),('clock_gyro_dis','gyro_dis'),('clock_fixed_dis','clock_gyro_dis'),('clock_stereo_dis','clock_fixed_dis'),('clock_plain','dis'),('clock_gyro_dis','clock_plain')]
        contrasts={}
        for m,b in pairs:
            row={}
            for k in means[m]:
                x=np.array([r[m][k] for r in families],dtype=float);y=np.array([r[b][k] for r in families],dtype=float)
                ok=np.isfinite(x*y);x=x[ok];y=y[ok]
                rng=np.random.default_rng(216488);idx=rng.integers(len(x),size=(50000,len(x)))
                if k=='mse':
                    val=10*np.log10(y.mean()/x.mean());boot=10*np.log10(y[idx].mean(1)/x[idx].mean(1))
                else:
                    diff=(y-x) if k.endswith('epe') else (x-y)
                    val=diff.mean();boot=diff[idx].mean(1)
                row['pooled' if k=='mse' else k]=[val,*np.quantile(boot,[.025,.975]),len(x)]
            contrasts[f'{m}-{b}']=row
        overall[l]=dict(means=means,contrasts=contrasts,by_route=families)
    write(HERE/(folder+'-summary.json'),overall)
if __name__=='__main__':process(sys.argv[1])
