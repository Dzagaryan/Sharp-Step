from estimator import *
def main():
    original=[read(p) for p in sorted((OLD/'train-scores').glob('*.json'))]
    frozen=read(OLD/'model.json')['params']
    for scheme in WEIGHT_SCHEMES:
        reproduced=fit(original,scheme)
        for k in COLS:
            for field in ('mean_x','sd_x','z_offset','bias','w'):
                np.testing.assert_allclose(reproduced[k][field],frozen[k][field],rtol=1e-10,atol=1e-12)
    runs=[read(p) for p in sorted((HERE/'train-by-route').glob('*.json'))]
    data=[d for r in runs for d in r['data']]
    assert len(runs)==40 and len(data)==480 and sum(bool(r['eligible']) for r in data)==259
    assert sum(r['legacy_metrics_exact'] for r in runs)==40
    assert sum(r['eligible'] for r in data)==6029
    groups=sorted({c['group'] for c in data});results={};models={}
    for scheme in WEIGHT_SCHEMES:
        loo=[]
        for g in groups:
            params=fit([c for c in data if c['group']!=g],scheme)
            loo.extend(outcome(params,c) for c in data if c['group']==g)
        params=fit(data,scheme)
        models[scheme]=dict(params=params,common_mask=choice(predict(params,None,False)))
        results[scheme]=dict(summary=report(loo),cases=loo)
    warm=np.array([r['features']['vector'] for r in data if r['features']['vector'] is not None])
    save(HERE/'models.json',dict(features=NAMES,masks=MASKS,cols=COLS,schemes=models,
                                 warm_range=[warm.min(axis=0).tolist(),warm.max(axis=0).tolist()]))
    save(HERE/'loo.json',results)
if __name__=='__main__':main()
