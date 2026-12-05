from learning import *
def main():
    data=[]
    for path in sorted((FULL/'train-by-route').glob('*.json')):
        d=read(path);images=read(HERE/'training-history'/path.name)
        for a,im in zip(d['data'],images['windows'],strict=True):
            assert a['start']==im['start'] and abs(a['features']['cutoff']-im['cutoff_s'])<1e-9
            data.append(augment(a,im['history']))
    assert len(data)==480 and sum(r['features']['vector'] is None for r in data)==40
    prior_loo={r['case']:r for r in read(FULL/'loo.json')['route']['cases']}
    out=[]
    groups=sorted({r['group'] for r in data})
    for g in groups:
        other=[r for r in data if r['group']!=g];p=fit_rgb(other)
        out.extend(scored(p,r,prior_loo[r['case']]) for r in data if r['group']==g)
    p=fit_rgb(data);warm=np.array([r['features']['vector'] for r in data if r['features']['vector'] is not None])
    save(HERE/'model.json',dict(params=p,features=list(NAMES)+list(RGB_NAMES),range=[warm.min(axis=0).tolist(),warm.max(axis=0).tolist()],
                common_mask=choice(predict(p,None,False))))
    save(HERE/'loo.json',dict(summary=describe(out),cases=out))

if __name__=='__main__':main()
