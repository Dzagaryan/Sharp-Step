from pathlib import Path
import argparse,json,collections
import numpy as np
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=1,sort_keys=True,allow_nan=False)+'\n')
def assess(z,clone_ok):
    measures={a:v['geometry'] for a,v in z.items()};base=measures['baseline'];x=measures['skip'];a0=base['original']
    pre=clone_ok and all(z[q]['audit']['prefix_exact'] for q in ('d1','d2','skip'))
    correct=bool(a0 and a0['error_px'] is not None and a0['error_px']<=1.5)
    eligible=all(m['qualified_anchor'] and m['visible_pair_centers']==10 for m in measures.values())
    observed=[]
    for dose in ('baseline','d1','d2'):
        m=measures[dose];rec=m['actual']
        if rec and m['harm'] is not None:observed.append((dose,rec['sim_age_ms'],m['harm']))
    bracket=None
    if not pre:reason='prefix_mismatch'
    elif not base['qualified_anchor']:reason='unqualified_initial_static_point'
    elif not correct:reason='incorrect_or_missing_original'
    elif not eligible:reason='insufficient_joint_visibility'
    elif not x['harm']:reason='removal_not_harmful_on_300ms'
    else:
        after_harm=False;nonmonotone=False
        for _,age,harm in observed:
            if after_harm and not harm:nonmonotone=True
            after_harm|=harm
        if nonmonotone:reason='nonmonotonic_doses'
        else:
            enum={'baseline':0,'d1':1,'d2':2}
            for (q,lo,aa),(p,hi,bb) in zip(observed,observed[1:]):
                if not aa and bb and enum[p]==enum[q]+1 and hi>lo:bracket=[lo,hi];break
            reason='bounded' if bracket else 'harmful_removal_no_adjacent_received_crossover'
    motors={q:z[q]['audit']['actions'] for q in ('d1','d2','skip')}
    return dict(frame=base['frame'],source=base['source_tick'],actual={q:m['actual'] for q,m in measures.items()},common_prefix=pre,original_correct=correct,qualified=base['qualified_anchor'],full_300ms_visibility=eligible,reason=reason,
        confirmed_timely=bracket is not None and a0['sim_age_ms']<=bracket[0]+1e-7,bounds_ms=bracket,
        removal_harm=x['harm'],observed_max_worse_px={q:m['max_worse_source_px'] for q,m in measures.items()},supported_centers={q:m['visible_pair_centers'] for q,m in measures.items()},deferred_newly_invisible={q:m['only_treatment_hidden'] for q,m in measures.items()},
        changed_12D={q:d['joint_target']['count'] for q,d in motors.items()},first_changed_12D_tick={q:d['joint_target']['first'] for q,d in motors.items()},max_joint_target_L2_rad={q:d['joint_target']['max_norm'] for q,d in motors.items()},
        selected_outcome={q:('applied' if measures[q]['actual'] is not None else ('excluded' if q=='skip' else 'superseded')) for q in ('d1','d2','skip')},
        conditional_safe_received_through_ms=max([age for _,age,harm in observed if not harm],default=None) if pre and eligible and correct else None)
def cohort(entries,denom):
    b=sum(x['bounds_ms'] is not None for x in entries);early=sum(x['confirmed_timely'] for x in entries)
    return dict(denominator=denom,tested=len(entries),unprobed=denom-len(entries),bounded=b,confirmed_timely=early,confirmed_late=b-early,unknown=denom-b,
        lower_upper_fraction=[early/denom,(denom-(b-early))/denom],reason=dict(collections.Counter(x['reason'] for x in entries)),correct_original=sum(x['original_correct'] for x in entries),full_300ms_visible=sum(x['full_300ms_visibility'] for x in entries),
        removal_testable=sum(x['removal_harm'] is not None for x in entries),harmful_removals=sum(x['removal_harm'] is True for x in entries),
        changed_12d_after_removal=sum(x['changed_12D']['skip']>0 for x in entries),
        scope_doses={q:dict(applied=sum(x['actual'][q] is not None for x in entries),censored=sum(x['actual'][q] is None for x in entries),
                            changed_12D=sum(x['changed_12D'][q]>0 for x in entries)) for q in ('d1','d2')})
def summarize(src):
    design=read(D/'design.json');rows={};right=[];special=[];allv=[];rx=[]
    for route,pr in design['probes'].items():
        rec=read(src/(route+'.json'));cl=rec['clone'];items={int(f):assess(d,cl['full_exact']) for f,d in rec['probes'].items()}
        right.append(items[pr['random']])
        if pr['sensitive'] is not None:special.append(items[pr['sensitive']])
        allv.extend(items.values());rows[route]=dict(clone_exact=cl['full_exact'],random=pr['random'],sensitive=pr['sensitive'],items=items,cohort_60=cohort(list(items.values()),60))
        for f,q in rec['probes'].items():
            for name in ('d1','d2','skip'):
                r=q[name];rx.append(dict(rt=r['wall']['rtf'],fps=r['wall']['fps'],prefix=r['audit']['prefix_exact'],other_ids=r['audit']['all_other_admissions_equal'],ack=r['acks']))
    obs=[p for q in allv for p in [q['observed_max_worse_px']['skip']] if p is not None]
    return dict(routes=rows,random=cohort(right,6),sensitive=cohort(special,6),all360=cohort(allv,360),cases=42,clones_exact=sum(i['clone_exact'] for i in rows.values()),matched_prefix=sum(i['prefix'] for i in rx),all_other_admissions_equal=sum(i['other_ids'] for i in rx),treatments=len(rx),
        max_supported_removal_worsening=max(obs) if obs else None,rtf_treatment_range=[min(i['rt'] for i in rx),max(i['rt'] for i in rx)],fps_treatment_range=[min(i['fps'] for i in rx),max(i['fps'] for i in rx)],ack_treatment_range=[min(i['ack'] for i in rx),max(i['ack'] for i in rx)])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();save(a.dest,summarize(a.src))
