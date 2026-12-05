"""Descriptive comparisons after the registered 90-route futility stop."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent / "compact-confirm"
SECONDARY = STUDY / "loss-study/independent-90"
sys.path.insert(0, str(STUDY / "portable"))
from scorer import causal_fields, namesha

def read(path):
    return json.loads(path.read_text())

def db(mse):
    return float(10 * np.log10(255**2 / mse))

def stats(values):
    v = np.asarray(values, dtype="f8")
    avg = float(v.mean())
    se = v.std(ddof=1) / np.sqrt(len(v))
    width = float(t.ppf(.975, len(v)-1) * se)
    return dict(n=int(len(v)), mean=avg, ci95_descriptive=[avg-width, avg+width],
                favorable=int(np.sum(v>0)), q05=float(np.quantile(v,.05)),
                q50=float(np.median(v)), q95=float(np.quantile(v,.95)))

def route_values(frame_rows, method):
    values = [r["methods"][method] for r in frame_rows]
    return dict(psnr=float(np.mean([v["psnr"] for v in values])),
                crop8=float(np.mean([v["crop8"] for v in values])),
                ssim=float(np.mean([v["ssim"] for v in values])),
                pooled=db(sum(v["sse"] for v in values)/sum(v["n"] for v in values)))

def differences(summary, pair):
    a,b=pair
    return {measure:stats([r[a][measure]-r[b][measure] for r in summary])
            for measure in ('psnr','pooled','ssim','crop8')}

def relative_output(rows, pair):
    a,b=pair
    byroute={}
    for row in rows:
        byroute.setdefault(row['key'],[]).append(row)
    data=[]
    for entry in byroute.values():
        data.append({m:route_values(entry,m) for m in pair})
    v=np.array([row['methods'][a]['psnr']-row['methods'][b]['psnr'] for row in rows])
    return dict(frames=len(rows), routes=len(data), frame_mixture_delta=float(v.mean()),
                within_bin_route_mean=differences(data,pair)['psnr'])

def main():
    state=read(ROOT / 'look-90.json')
    assert state['decision']=='futility' and state['assigned']==90
    run_specs=read(ROOT/'design.json')['clips']
    methods=['candidate','inverse_weighted','rgb','deepgyro','first_blind','photon']
    pairs=[('inverse_weighted','candidate'),('inverse_weighted','deepgyro'),('candidate','deepgyro'),
           ('inverse_weighted','rgb'),('candidate','rgb'),('inverse_weighted','first_blind'),
           ('candidate','first_blind'),('candidate','photon')]
    threshold=read(STUDY/'diagnostics.json')['thresholds']['blur_trail_p75_train_tertile_px']
    metadata={s['clip_id']:s for s in run_specs}
    flat=[]
    for index in range(1,91):
        key=f'{index:03}'
        x=read(ROOT/f'scores/{key}.json')
        y=read(SECONDARY/f'rows/{key}.json')
        assert [r['frame'] for r in x]==[r['frame'] for r in y]
        with np.load(ROOT/f'motion/{key}.npz') as native:
            guides,_=causal_fields(native['time_s'],native['imu'],[r['center_s'] for r in x])
        for primary,alternative,g in zip(x,y,guides):
            assert namesha(g)==primary['input_field_sha256']==alternative['guide_sha']
            trail=float(np.quantile(np.sqrt(np.square(g.astype('f4') - 128).sum(axis=0)),.75))
            row=dict(key=key,frame=primary['frame'],surface=metadata[key]['surface'],
                     profile=metadata[key]['profile'],trail=trail,strong=trail>=threshold,
                     methods={**primary['methods'],**alternative['methods']})
            flat.append(row)
    summaries=[]
    for key in sorted({r['key'] for r in flat}):
        rows=[r for r in flat if r['key']==key]
        summaries.append(dict(key=key,surface=metadata[key]['surface'],profile=metadata[key]['profile'],
                              strong_frames=sum(r['strong'] for r in rows),
                              **{m:route_values(rows,m) for m in methods}))
    result=dict(stopping_method=state['decision'],threshold=threshold,
                route_means={m:{measure:float(np.mean([r[m][measure] for r in summaries]))
                                for measure in ('psnr','pooled','crop8','ssim')} for m in methods},
                pooled_over_all_pixels={m:db(sum(r['methods'][m]['sse'] for r in flat)/
                                            sum(r['methods'][m]['n'] for r in flat)) for m in methods},
                differences={},strata={},groups={},tails={})
    for pair in pairs:
        a,b=pair
        name=f'{a}-{b}'
        result['differences'][name]=differences(summaries,pair)
        result['strata'][name]={key:relative_output([r for r in flat if r['strong']==strong],pair)
                                for key,strong in [('lower',False),('strong',True)]}
        result['groups'][name]={}
        for group in ('profile','surface'):
            result['groups'][name][group]={name:differences([r for r in summaries if r[group]==name],pair)['psnr']
                                           for name in sorted({r[group] for r in summaries})}
        ordered=sorted(flat,key=lambda r:r['methods'][a]['psnr']-r['methods'][b]['psnr'])
        diff=lambda r:r['methods'][a]['psnr']-r['methods'][b]['psnr']
        route_diff=lambda r:r[a]['psnr']-r[b]['psnr']
        def frame_case(r):
            return {**{k:r[k] for k in ('key','frame','surface','profile','trail')},
                    'psnr':{m:r['methods'][m]['psnr'] for m in methods},'delta':diff(r)}
        def route_case(r):
            return {**{k:r[k] for k in ('key','surface','profile','strong_frames')},
                    'mean_psnr':{m:r[m]['psnr'] for m in methods},'delta':route_diff(r)}
        vals=np.array([diff(r) for r in ordered])
        result['tails'][name]=dict(worst_frames=[frame_case(r) for r in ordered[:3]],
                                   best_frames=[frame_case(r) for r in ordered[-3:][::-1]],
                                   worst_routes=[route_case(r) for r in sorted(summaries,key=route_diff)[:3]],
                                   frame_quantiles=np.quantile(vals,[.01,.05,.50,.95,.99]).tolist(),
                                   frame_q_levels=[.01,.05,.50,.95,.99],
                                   frames_below_minus_1=int(np.sum(vals < -1)),
                                   frames_above_plus_1=int(np.sum(vals > 1)),
                                   frames_positive=int(np.sum(vals > 0)))
    result['route_rows']=summaries
    off=state['comparisons']['observed']
    for pair in ['candidate-deepgyro','candidate-first_blind','candidate-rgb']:
        for stat,official_name in [('psnr','psnr'),('pooled','pooled_psnr'),('ssim','ssim'),('crop8','crop8')]:
            np.testing.assert_allclose(result['differences'][pair][stat]['mean'],off[pair][official_name]['mean'],
                                       rtol=0,atol=1e-12)
    (HERE/'secondary-and-tails.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    np.savez_compressed(HERE/'frame-deltas.npz',
        ids=np.array([int(r['key']) for r in flat]),frames=np.array([r['frame'] for r in flat]),
        trail=np.array([r['trail'] for r in flat]),methods=np.array(methods),
        psnr=np.array([[r['methods'][m]['psnr'] for m in methods] for r in flat]))
    print('Wrote 90 independent routes, 900 matched fields, and descriptive post-opening comparisons.')

if __name__ == '__main__':
    main()
