from study import *
from data import grand,truth,inputs
sys.path.insert(0,str(HERE))
from analyze import ci
def prep(n,holdout):
    s=grand(n)
    with np.load(HERE/'derived'/n/'events.npz') as z:e=dict(z)
    ids=e['id'];real=e['t'];t=real-.100;cut=20
    # Previous message was already available at the fictitious decision. New content is deliberately retrospective.
    avail=s['ct'][ids-1]<=real-.080+1e-10
    y,vy=truth(s,t,n);x,sens=inputs(s,t,e['old'],e['u'],e['older'],cut)
    ok=avail&vy&sens
    q=dict(**x,target=y,old=e['old'],u=e['u'],older=e['older'],changed=e['changed'],id=e['id'])
    return {k:v[ok] for k,v in q.items()},ok
def main():
    tr=[prep(n,False)[0] for n in DES['grandtour']['train']]
    f=read(HERE/'FROZEN.json');lam=f['selection']['20']['lambda_'];models={m:fit(suff(tr,m,f['half_mass_per_group']),lam) for m in ['sensor','current']}
    wp=HERE/'placebo-weights.npz';np.savez_compressed(wp,**{m+'_'+k:v for m,d in models.items() for k,v in d.items()})
    write(HERE/'placebo-freeze.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),weights=digest(wp),code=digest(HERE/'placebo.py'),registered=digest(HERE/'PLACEBO.md'),lambda_=lam))
    rows={}
    for n in DES['grandtour']['holdout']:
        p,k=prep(n,True);es={m:error(p['target'],pred(p,m,w)) for m,w in models.items()};d=es['sensor']-es['current']
        with np.load(HERE/'predictions'/(n+'.npz')) as z:
            primary=(z['20_sensor_error'][k]-z['20_current_error'][k]);assert np.array_equal(p['id'],z['id'][k])
        rows[n]=dict(n=int(k.sum()),original=int(len(k)),early_association=d.mean(0).tolist(),actual_association=primary.mean(0).tolist(),difference=(primary-d).mean(0).tolist())
    write(HERE/'placebo-results.json',dict(rows=rows,summary={tag:{quantity:ci([v[tag][i] for v in rows.values()]) for i,quantity in enumerate(['px192_1m','deg_stim','mm_tsif'])} for tag in ('early_association','actual_association','difference')}))
if __name__=='__main__':main()
