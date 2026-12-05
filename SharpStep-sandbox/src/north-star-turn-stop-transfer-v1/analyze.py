"""Route-weighted decomposition of a previously observed train-to-transfer gap."""
import numpy as np
from collect_transfer import HERE, OLD, NEW, CENTER, BRANCHES, FRACTIONS, read, save

TIMES = {ms:CENTER + ms*FRACTIONS/1000 for ms in (2, 8)}
BOUNDS = np.unique(np.r_[CENTER-1/60, TIMES[2], TIMES[8], CENTER, CENTER+1/60])
assert len(BOUNDS) == 51
ARMS = ('C','S2','S8')
METRICS = ('full','crop')


def scores(table, phase, branch, schedule):
    if schedule == 'uniform':
        events = [(float((r-l)*30), float((r+l)/2)) for l,r in zip(BOUNDS[:-1],BOUNDS[1:])]
    elif schedule == 'actual':
        events = [(1.,phase)]
    else:
        events = [(1., -1. if schedule=='stop' else 5.)]
    out = {}
    for arm in ARMS:
        ms = 8 if arm == 'S8' or (arm == 'C' and branch == 'hold') else 2
        values = {k:0. for k in METRICS}
        for weight, event in events:
            n = str(int((TIMES[ms]>=event).sum()))
            color = 'stop' if CENTER>=event else 'go'
            for k in METRICS:
                values[k] += weight*table[str(ms)][n][k+'_'+color+'_db']
        out[arm] = values
    return out


def stats(series):
    x=np.asarray(series)
    return dict(mean=float(x.mean()), median=float(np.median(x)), minimum=float(x.min()),
                third=float(np.sort(x)[2]), maximum=float(x.max()), count_half=int((x>=.5).sum()))


def cell(routes, cohort, schedule):
    results = []
    for route, items in routes.items():
        groups = {b:scores(items[b][cohort], items[b]['phase'], b, schedule) for b in BRANCHES}
        values = {arm:{m:float(np.mean([groups[b][arm][m] for b in BRANCHES])) for m in METRICS} for arm in ARMS}
        gaps = {m:values['C'][m]-max(values['S8'][m], values['S2'][m]) for m in METRICS}
        levers = {m:{name:float(np.mean([groups[b]['S2'][m]-groups[b]['S8'][m] for b in subset]))
                     for name,subset in (('turn',BRANCHES[:2]),('hold',BRANCHES[2:]))} for m in METRICS}
        results.append(dict(route=route, arms=values, gap=gaps, s2_minus_s8=levers))
    return dict(routes=results,
                gaps={m:stats([r['gap'][m] for r in results]) for m in METRICS},
                both_half=sum(all(r['gap'][m]>=.5 for m in METRICS) for r in results),
                levers={m:{b:float(np.mean([r['s2_minus_s8'][m][b] for r in results])) for b in ('hold','turn')} for m in METRICS})


def summarize_geometry(data):
    out={}
    for cohort in ('old','new'):
        out[cohort]={}
        for name, subset in (('turn', BRANCHES[:2]),('hold', BRANCHES[2:])):
            rows=[d['geometry'][cohort] for d in data if d['branch'] in subset]
            blur={ms:{k:float(np.mean([r['blur'][ms][k] for r in rows]))
                      for k in ('median_px','p95_px','path_mm','rotation_deg')} for ms in ('2','8')}
            photo={state:{k:float(np.mean([r['brightness'][state][k] for r in rows])) for k in ('mean_dn','panel_px')} for state in ('go','stop')}
            out[cohort][name]=dict(blur=blur, brightness=photo)
    return out


def main():
    files = sorted((HERE/'cases').glob('*.json'))
    assert len(files)==36
    data=[read(p) for p in files]
    routes={}
    for d in data:
        route,branch = d['name'].rsplit('-',1)
        routes.setdefault(route,{})[branch]=dict(old=read(OLD/'cases'/(d['old_name']+'.json'))['mixtures'],
                                                new=d['new_table'], phase=d['phase'])
    assert len(routes)==12 and all(len(v)==3 for v in routes.values())
    cells={c+'_'+s:cell(routes,c,s) for c in ('old','new') for s in ('uniform','actual','go','stop')}
    decomposition={}
    for m in METRICS:
        ou, oa, nu, na = [cells[k]['gaps'][m]['mean'] for k in ('old_uniform','old_actual','new_uniform','new_actual')]
        decomposition[m]=dict(total=na-ou, phase_on_old=oa-ou, phase_on_new=na-nu,
                              cohort_at_actual=na-oa, cohort_at_uniform=nu-ou,
                              interaction=(na-nu)-(oa-ou), average_phase_effect=((oa-ou)+(na-nu))/2,
                              average_cohort_effect=((na-oa)+(nu-ou))/2)
    archived = read(OLD/'paired-quality.json')['quality']
    native = read(NEW/'image-system-results.json')['gap_distribution']
    for m in METRICS:
        assert abs(cells['old_uniform']['gaps'][m]['mean']-archived[m]['average_frame36_db'])<1e-8
        assert abs(cells['new_actual']['gaps'][m]['mean']-native[m+'_db_f36']['mean'])<1e-8
    qa=[q for d in data for q in d['qa']]
    save(HERE/'results.json',dict(center_s=CENTER,uniform_phase_bins=50,independent_states_per_cohort=12,
        input_pairs=len(data),compared_native_images=len(qa),psnr_max_abs_diff_db=max(max(q['psnr_residual_db'].values()) for q in qa),
        raw_sha_matches=sum(q['raw_sha_match'] for q in qa),enhanced_sha_matches=sum(q['enhanced_sha_match'] for q in qa),
        cells=cells,decomposition=decomposition,geometry=summarize_geometry(data)))


if __name__=='__main__':
    main()
