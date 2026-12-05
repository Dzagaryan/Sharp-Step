from landmarks import *
def main():
    r=read(HERE/'fresh-audit.json');meta=read(CMD/'independent/design.json')['families'];new={v['family']:v for v in meta}
    a=np.array([r['families'][s['family']]['ridge'][0]-r['families'][s['family']]['learned'][0] for s in meta]);b=np.array([r['families'][s['family']]['three_ridge'][0]-r['families'][s['family']]['learned'][0] for s in meta])
    strata={}
    for key in ('range','surface','apply_s'):
        for lv in sorted({m[key] for m in meta}):strata[f'{key}={lv}']=stats(a[[m[key]==lv for m in meta]])
    pairs={}
    for name,x in [('causal',a),('complex_vs_3d',b)]:
        pair=(x[:18]+x[18:])/2
        # same 18 source command template families, separate seeds/scene and amplitude
        pairs[name]=stats(pair)
    match=read(CMD/'independent/match-results.json')
    observed=[read(p) for p in sorted((CMD/'independent/matches').glob('*.json'))];assert len(observed)==36
    summaries={}
    for key in match['means']:
        e=[[q['methods'][key]['epe'] for q in o['branches']] for o in observed]
        t=[[q['methods'][key]['time_ms'] for q in o['branches']] for o in observed]
        np.testing.assert_allclose(np.mean(e),match['means'][key][0],rtol=0,atol=1e-12)
        summaries[key]=dict(epe=float(np.mean(e)),ret=match['means'][key][1],mean_ms=float(np.mean(t)),p95_ms=float(np.percentile(t,95)))
    save(HERE/'diagnostics.json',dict(template_clusters=pairs,strata=strata,late_matching=summaries,
         same_support_fraction=sum(x[1] for x in r['coverage'].values())/sum(x[0] for x in r['coverage'].values())))
if __name__=='__main__':main()
