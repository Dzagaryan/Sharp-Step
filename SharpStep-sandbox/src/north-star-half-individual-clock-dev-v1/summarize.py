"""Собственные дозы half, строгий срок и отдельный знаменатель каждого из четырёх состояний."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common_clock import ROOT,SOURCE,read,src

PRE=ROOT.parent/'north-star-rsfull-clock-policy-transfer-dev-v1'
sp=importlib.util.spec_from_file_location('published_deadline_logic',PRE/'summarize.py')
rules=importlib.util.module_from_spec(sp);sp.loader.exec_module(rules)
D=read(ROOT/'design.json')
def main():
    result={'routes':{},'health':{}}
    for rid,arm in D['assignments']:
        a=read(ROOT/'scores'/f'{rid}-{arm}.json')
        result['health'][f'{rid}-{arm}']={k:a[k] for k in ('qualified','rtf','fps','p95_debt','end_debt','receipts','primary_receipts','common_p95','observed_p95')}
    for c in D['clips']:
        rid=c['clip_id'];key=rid+'-half'
        source=src(rid,'half');cloned=ROOT/'cases'/(key+'-clone');ev=read(source/'events.json')['acts']
        proof=rules.clone(rid,'half')
        for a,b in zip(ev,read(cloned/'events.json')['acts'],strict=True):
            assert a['half_uv']==b['half_uv']==b['control_uv']
        z0=read(ROOT/'scores'/f'{key}-clone.json')
        groups={}
        for name,tag in [('event','e'),('uniform','u')]:
            f=D['probes'][key][name]
            if f is None:groups[name]={'absent':True};continue
            k0=next((a['tick'] for a in ev if a['selected']==f),None)
            if k0 is None:groups[name]={'frame':f,'unreceived':True};continue
            cells={}
            for label,arm in [('clone','clone'),('1',tag+'1'),('2',tag+'2'),('X',tag+'X')]:
                z=read(ROOT/'scores'/f'{key}-{arm}.json')
                with patch.object(rules.old,'ROOT',ROOT):r=rules.old.condition(key,arm,f,k0,z0,z,D)
                q=z['frames'][f]
                r['working_use_error_wide_px']=q['working_use_error_px']
                first=next((v for v in r['centers'] if v.get('absolute_tracking_worsening_original_px',0)>4),None)
                r['first_observed_harm_frame']=None if first is None else first['i']
                motor=read(ROOT/'cases'/f'{key}-{arm}'/'events.json')['acts']
                r['first_competing_rgb_after_default_slot']=next((dict(frame=a['selected'],tick=a['tick']) for a in motor[k0:] if a['selected'] is not None and a['selected']>f),None)
                cells[label]=r
            with np.load(source/'wall-clock.npz') as w:ch=float(np.interp((f+.5)/30,w['time_s'],w['host_s']))
            groups[name]={'frame':f,'native_slot':k0,'risk':ev[k0]['risk'],'trigger':ev[k0]['trigger'],'natural_host_age_ms':1000*(ev[k0]['applied_host']-ch),'doses':cells,'deadline':rules.bounds(cells)}
        eligible={r['i'] for r in z0['frames'][:60] if r['correct'] and r['at_use_correct']}
        direct={v['frame'] for v in groups.values() if v.get('deadline',{}).get('type')=='direct'}&eligible
        arb={v['frame'] for v in groups.values() if v.get('deadline',{}).get('type')=='arbitration'}&eligible
        result['routes'][rid]=dict(clone=proof,groups=groups,flow=dict(planned=60,confirmed_direct=sorted(direct),confirmed_arbitration=sorted(arb),maximum_fresh=len(eligible),unknown_direct=sorted(eligible-direct)))
    pools={}
    for name,cond in [('archive',lambda rid:rid.startswith('anticipate')),('prospective',lambda rid:rid.startswith('half-prospect')),('all',lambda rid:True)]:
        rows=[v for rid,v in result['routes'].items() if cond(rid)]
        data={}
        for g in ('event','uniform'):
            probes=[r['groups'][g] for r in rows]
            data[g]=dict(assigned=len(probes),direct=sum(p.get('deadline',{}).get('type')=='direct' for p in probes),arbitration=sum(p.get('deadline',{}).get('type')=='arbitration' for p in probes),
                        fully_visible_all_doses=sum(all(x['n_joint_visible']==10 for x in p['doses'].values()) for p in probes if 'doses' in p))
        data['flow']=dict(planned=sum(r['flow']['planned'] for r in rows),strict_lower=sum(len(r['flow']['confirmed_direct']) for r in rows),arb_lower=sum(len(r['flow']['confirmed_direct'])+len(r['flow']['confirmed_arbitration']) for r in rows),fresh_upper=sum(r['flow']['maximum_fresh'] for r in rows))
        pools[name]=data
    result['pools']=pools
    return result
if __name__=='__main__':
    r=main();p=ROOT/'results.json'
    if '--check' in sys.argv:assert read(p)==r
    else:p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
