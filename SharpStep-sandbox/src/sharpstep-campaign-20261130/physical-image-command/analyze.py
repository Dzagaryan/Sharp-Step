from prediction import *
from itertools import product
def ci(x):
    v=np.array([v for v in x if v is not None]);n=len(v)
    if not n:return [None,None,None,0]
    if n==1:return [float(v[0]),None,None,1]
    draw=np.array(list(product(range(n),repeat=n)),int);return [float(v.mean()),*np.quantile(v[draw].mean(1),[.025,.975]),len(v)]
def go(mode):
    rows=[parse(P/'score'/mode/(t+'.json')) for t in SPEC['holdout']];groups=list(rows[0]['window_populations']);out={}
    for group in groups:
        a={};delta={};tail={}
        for arm in rows[0]['methods']:
            r=[x['methods'][arm][group] for x in rows]
            a[arm]=ci([v['EPE_cap20'] for v in r]);tail[arm]=[ci([v['median_p90_p99'][j] if v['median_p90_p99'] else None for v in r])[0] for j in (0,1,2)]+[ci([v['miss2'] for v in r])[0]]
        for who,ref in [('current',k) for k in ('last','gyro','flow','physics_vision','isolated_state','body','old','metadata','lagged','decoy','swap_old','swap_decoy')]+[('late_rgb_current','late_rgb_'+k) for k in ('last','gyro','flow','old')]:
            if who not in a:continue
            u=[x['methods'][ref][group]['EPE_cap20'] for x in rows];v=[x['methods'][who][group]['EPE_cap20'] for x in rows]
            q=[x-y if x is not None and y is not None else None for x,y in zip(u,v)]
            delta[who+' vs '+ref]=dict(gain=ci(q),by_route=q)
        count=[r['methods']['old'][group]['windows'] for r in rows];anchors=[r['methods']['old'][group]['points'] for r in rows]
        out[group]=dict(methods=a,tail=tail,paired=delta,windows=count,points=anchors)
    return dict(order=list(SPEC['holdout']),groups=out,counts={name:[r[name] for r in rows] for name in ('source','fb','ncc','verified','past','all_windows','eligible','valid_without_labels','eligible_command_age_ms')})
def main():
    result={}
    for m in ['pre50','pre25','delay20','late_imu']:
        rows=[P/'score'/m/(tag+'.json') for tag in SPEC['holdout']]
        while not all(p.is_file() for p in rows):time.sleep(.4)
        result[m]=go(m)
    result['pre75']={t:parse(P/'score/pre75'/(t+'.json')) for t in SPEC['holdout']}
    write(P/'results.json',result)
    for m in ('pre50','delay20','pre25','late_imu'):
        for g in ('all','changed','changed_after_last','command_available'):
            v=result[m]['groups'][g];a=v['paired'];print(m,g,sum(v['windows']),sum(v['points']),a['current vs old']['gain'][:3],a['current vs metadata']['gain'][:3],v['methods']['old'][0],v['methods']['current'][0])
        if 'late_rgb_current vs late_rgb_old' in a:print(m,'after RGB',result[m]['groups']['all']['paired']['late_rgb_current vs late_rgb_old'])
if __name__=='__main__':main()
