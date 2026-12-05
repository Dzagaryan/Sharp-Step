from landmarks import *
def main():
    out={}
    for phase in ('dev','transfer','fresh'):
        rr=[];group=read(HERE/(phase+'-audit.json'))
        for _,src,f,spec in jobs(phase):
            rates={}
            for b in ('keep','reverse'):
                loc=src/'physical'/spec[b]['clip_id'];wire=read(loc/'wire.json')['events'];q=next(e['packet'] for e in wire if e['kind']=='observer')
                with np.load(loc/'physics/trajectory.npz') as z:t=z['time_s']-q['apply_sim_s'];rates[b]=z['imu'][0,:,2]
            diff=(rates['keep']-rates['reverse'])*np.sign(spec['keep']['packet']['yaw_rad_s'])
            steady=diff[(t>=.18-1e-8)&(t<=.34+1e-8)].mean();times={}
            for fra in (.10,.50,.90):
                good=(t>=-1e-8)&(t<=.34+1e-8)&(diff>=fra*steady);v=np.flatnonzero(good[:-2]&good[1:-1]&good[2:])
                times[int(fra*100)]=int(round(t[v[0]]*1000)) if len(v) else None
            meta=next(x for x in group['clocks'] if x['family']==f);case=group['families'][f]
            rr.append(dict(family=f,steady_rad_s=float(steady),fraction_at_35=float(diff[np.argmin(abs(t-.035))]/steady),response=times,age_ms=round(meta['frame_age_ms'],4),gain=case['ridge'][0]-case['learned'][0]))
        med={k:float(np.median([r['response'][k] for r in rr if r['response'][k] is not None])) for k in (10,50,90)}
        span={k:np.quantile([r['response'][k] for r in rr if r['response'][k] is not None],[0,.25,.75,1]).tolist() for k in med}
        age={k:stats([r['gain'] for r in rr if r['age_ms']==k]) for k in sorted({r['age_ms'] for r in rr})}
        out[phase]=dict(median=med,q0_q25_q75_q100=span,n=len(rr),by_age=age,rows=rr)
    save(HERE/'response-time.json',out)
if __name__=='__main__':main()
