"""Independent integer clock in units of one sixth millisecond with exhaustive offset counting."""
from pathlib import Path
from fractions import Fraction
import json
R=Path(__file__).resolve().parent
v=json.loads((R/'bound.json').read_text());ticks=list(range(20))
def whole(k,unit):return ((k+unit-1)//unit)*unit
# Event time, samples and publication are in 1/6 ms. Add a half-unit offset for open intervals.
def pair(k):
    e=k*30;mat={}
    for j in range(-1,5):
        o=200*j+100
        mat[j]=sum(o-23+2*u>=e for u in range(24))
    return min(j for j in mat if mat[j]>0),min(j for j in mat if mat[j]==24),mat
pairs=[pair(k) for k in ticks]
for k,((a,b,h),r) in enumerate(zip(pairs,v['phase_table'])):
    assert (a,b,h[a])==(r['first_any_frame'],r['first_full_frame'],r['first_any_new'])
    assert r['counts_in_block']==[h[j] for j in range(3)]
modes={}
for m in ('optical','native'):
    def rd(j):
        return 200*j+124 if m=='optical' else whole(200*j+123,30)
    sphere=[];boundary=[]
    # 240 half-units per motor period. Endpoints have zero Lebesgue measure.
    for z in range(120):
        lo=2*z
        calc=lambda phi:[(whole(2*rd(b)+phi,240)-whole(2*rd(a)+phi,240))//12 for a,b,_ in pairs]
        x=calc(lo+1);y=calc(lo)
        sphere+=x;boundary.append(sum(y)/20)
        if z==0:assert list(map(float,y))==v['grid_models'][m]['phase_zero']['per_case']
    assert Fraction(sum(sphere),len(sphere))==Fraction(v['grid_models'][m]['exact_mean'])
    assert all(x in (0,20,40) for x in sphere);assert max(sphere)==v['max_motor_gain_ms']
    assert v['grid_models'][m]['range_mean']==[min(boundary),max(boundary)]
    modes[m]=dict(interval_probe_count=120,offset_event_combinations=2400,mean_ms=sum(sphere)/len(sphere),max_ms=max(sphere))
print(json.dumps(dict(exact_optics=20,integer_checks=modes),sort_keys=True))
