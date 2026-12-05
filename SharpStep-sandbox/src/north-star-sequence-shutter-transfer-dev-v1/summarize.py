"""Count every assigned route, with one vote per initial state (one third per sibling)."""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.stats import t

H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def ci(vals):
    n=len(vals)
    if not n:return dict(n=0,mean=None,interval=None)
    m=float(np.mean(vals));w=float(t.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n)) if n>1 else 0.
    return dict(n=n,mean=m,interval=[m-w,m+w])
def main(folder,dest):
    allrows=[read(p) for p in sorted(folder.glob('*.json'))];assert len(allrows)==36
    grouped={r['route']:{v['branch']:v for v in allrows if v['route']==r['route']} for r in allrows}
    assert len(grouped)==12 and all(set(g)=={'positive','negative','hold'} for g in grouped.values())
    reference=next(iter(grouped.values()))['hold'];modes=list(reference['methods'])
    pairs=[(a,b) for a in ('HP','HPshort8') for b in modes if a!=b]
    pairs.extend([('H','F8'),('H','F20'),('H','onceH'),('Hshort8','H'),('onceHP','onceH'),('sharp_all','F8'),('sharp_all','F20')])
    def values(row,mode,support='common'):
        s=row['methods'][mode];tr=s['track'].get(support,{})
        return dict(epe=tr.get('epe'),retention=tr.get('retention'),full=s['photo']['full']['db'],crop8=s['photo']['crop8']['db'],hero_full=s['photo']['full']['frame36_db'],hero_crop8=s['photo']['crop8']['frame36_db'])
    stats={};diff={};by_state={}
    for mode in modes:
        per={rid:{k:(mean(v) if all(a is not None for a in v) else None) for k in values(reference,mode) for v in [[values(x,mode)[k] for x in rr.values()]]} for rid,rr in grouped.items()}
        by_state[mode]=per;stats[mode]={k:ci([v[k] for v in per.values() if v[k] is not None]) for k in per[next(iter(per))]}
    for a,b in pairs:
        key=a+' vs '+b;diff[key]={}
        for support in ('common','visible'):
            contrast={}
            for k in values(reference,a,support):
                units={};sgn=-1 if k=='epe' else 1
                for rid,group in grouped.items():
                    vals=[(values(row,a,support)[k],values(row,b,support)[k]) for row in group.values()]
                    if all(x is not None and y is not None for x,y in vals):units[rid]=float(np.mean([(x-y)*sgn for x,y in vals]))
                contrast[k]=dict(per_route=units,**ci(list(units.values())))
            diff[key][support]=contrast
    sums={k:sum(r[k] for r in allrows) for k in ('verified','detected','visible','eligible')}
    sums.update(routes=len(grouped),branches=len(allrows),families_supported=sum(all(x['eligible']>0 for x in group.values()) for group in grouped.values()),windows_supported=sum(r['eligible']>0 for r in allrows))
    period_counts={};per_frame={};per_case={}
    short={a:sum(ms==10 or ms==8 for r in allrows for ms in r['methods'][a]['schedule']) for a in ('H','HP','Hshort8','HPshort8')}
    for r in allrows:
        delta=[w['frame'] for w in r['choices'] if w['H']!=w['HP']]
        per_case[r['route']+'-'+r['branch']]=delta
        for w in r['choices']:
            tag='before' if w['lock_before_apply'] else 'after'
            for table,key in [(period_counts,tag),(per_frame,str(w['frame']))]:
                count=table.setdefault(key,dict(decisions=0,turn=0,H_short=0,HP_short=0,overrides=0,override_with_post_apply_sensor=0,override_with_post_apply_joint=0,overrides_no_post_apply_sensor=0))
                count['decisions']+=1;count['turn']+=int(r['branch']!='hold')
                count['H_short']+=int(w['H']==10);count['HP_short']+=int(w['HP']==10)
                if w['H']!=w['HP']:
                    count['overrides']+=1
                    any_after=any(v['after_apply'] for v in w['latest'].values())
                    count['override_with_post_apply_sensor']+=int(any_after)
                    count['override_with_post_apply_joint']+=int(w['latest']['joint_encoders']['after_apply'])
                    count['overrides_no_post_apply_sensor']+=int(not any_after)
            assert (w['H']!=w['HP'])==(w['active'] and w['H']==20)
        for a in modes:
            for b in modes:
                if r['methods'][a]['schedule']==r['methods'][b]['schedule']:assert r['methods'][a]['output_sha']==r['methods'][b]['output_sha']
    for group in grouped.values():
        assert len({v['witness']['strict_signature'] for v in group.values()})==1
        assert len({v['choices'][0]['score'] for v in group.values()})==1
    gates={}
    limits=dict(epe=.020,retention=-.03,full=-.10,crop8=-.10)
    for a,bs in [('HP',['H','F8','raw8','F10','F20']),('HPshort8',['Hshort8','F8','raw8','F20'])]:
        for b in bs:
            key=a+' vs '+b;q=diff[key]['common'];gates[key]={k:dict(mean_pass=q[k]['mean']>=x,lower_pass=q[k]['interval'][0]>=x) for k,x in limits.items()}
    sums.update(native_motor_ticks=sum(len(r['native_motor']) for r in allrows),native_sensor_packets=sum(r['ledger_count'] for r in allrows),three_shutter_poses=sums['verified']*3*24)
    pattern=dict(short=short,per_frame=per_frame,periods=period_counts,overrides_by_run=per_case)
    excluded=[dict(route=r['route'],branch=r['branch'],reason='no continuously visible sharp-qualified near points',detected=r['detected'],visible=r['visible']) for r in allrows if not r['eligible']]
    dest.write_text(json.dumps(dict(coverage=sums,excluded=excluded,patterns=pattern,stats=stats,contrasts=diff,gates=gates,by_state=by_state),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,default=H/'scores');p.add_argument('--out',type=Path,default=H/'results.json');a=p.parse_args();main(a.scores,a.out)
