"""Independent enumeration of the fitted comparator families with native sparse receipts."""
import json,math,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=json.loads((ROOT/'results.json').read_text())
def cv(x):return math.inf if x=='infinite' else -math.inf if x=='-infinite' else x
def fixed(a,b,extra):
    return (a['epe']<=(b['epe']-0.02 if extra else b['epe']+0.02) and a['retention']>=b['retention']-.03 and a['full']>=b['full']-.10 and a['crop']>=b['crop']-.10)
checks=[]
for scope,grp in OUT['scopes'].items():
    m=grp['metrics']
    for clock,policies in grp['selection'].items():
        latency=lambda a:cv(m[a]['p95'][clock])
        for name,data in policies.items():
            eligible=[n for n in sorted(m) if n[0] in 'LS' and m[n]['pace']]
            ref=[a for a in eligible if name!='budget' or latency(a)<=1000/30]
            ref.sort(key=lambda a:m[a]['epe']);strong=ref[0] if ref else None;assert strong==data['strong']
            fasts=[a for a in eligible if strong and fixed(m[a],m[strong],False) and (name=='without_budget' or latency(a)<=1000/30)]
            fasts.sort(key=latency);fast=fasts[0] if fasts else None;assert fast==data['fast']
            for a in ('C0','C7'):
                got=data['candidates'][a]['joint'];expect=None if fast is None else (latency(a)<=1000/30 and latency(fast)>=latency(a)+5 and fixed(m[a],m[strong],True))
                assert expect==got,(scope,clock,name,a)
                checks.append(expect)
assert len(checks)==126
print(json.dumps({'scopes':len(OUT['scopes']),'candidate_gate_checks':len(checks),'no_comparator':checks.count(None),'passed':checks.count(True)},sort_keys=True))
