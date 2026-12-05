"""Serialize registered scores (including NumPy scalars) and assess separate strength control."""
import json
import numpy as np
import score
from score import ROOT, read, geometry, signals, Renderer, D, compare_prefix, ARC, digest

r={str(n):score.do_probe(n) for n in D['probes']}
def encode(o):
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o))
(ROOT/'results.json').write_text(json.dumps(r,default=encode,allow_nan=False,indent=2)+'\n')
P=ROOT/'cases/119-positive'
B=ROOT/'cases/119-base'
assert (P/'end.txt').exists()
pp,bp=signals(P),signals(B)
a,b=read(P/'branch.json'),read(B/'branch.json')
f=a['fork_tick'];assert f==b['fork_tick']
pref=compare_prefix(pp,ARC,f/50)
assert pref['exact_raw_actor'] and pref['passed'] and a['frames']['119']['enhanced']==b['frames']['119']['enhanced']
c=119.5/30
vt=c+np.arange(10)/30
view=Renderer.from_pose(np.array([0.,0.,.45]),np.eye(3),D['route']['scene_seed'],True)
ac,ax,*_=geometry(pp,vt,view);bc,bx,*_=geometry(bp,vt,view)
for k,row in enumerate(a['applied']):
    j=np.searchsorted(pp['body_command_policy_use_s'],k/50-1e-9)
    assert digest(pp['raw_actor'][k])==row['actor_sha']
    assert abs(pp['body_command_m_s_rad_s'][0,j,2]-row['actual_yaw'])<1e-8
    assert bool(row.get('positive_hold'))==(f<=k<f+10)
    if f<=k<f+10: assert row['actual_yaw']==.5
common=(ac>=25)&(bc>=25)
peak=float(abs(ax[common]-bx[common]).max()) if common.any() else None
res=dict(probe=119,fork_tick=f,actual_12d_writes=len(a['applied']),matched_prefix=pref,common_support=int(common.sum()),
         applied_duration_ms=200,command_yaw_rad_s=.5,peak_px=peak,positive=bool(common.all() and peak>4))
(ROOT/'sensitivity.json').write_text(json.dumps(res,default=encode,indent=2,allow_nan=False)+'\n')
print('positive',res['common_support'],peak)
for n,x in r.items():
 print(n,[(a,z['actual_age_ms'],z['support'],z['peak_visible_error_px'],z['peak_position_m'],len(z['changed_actor_ticks'])) for a,z in x['arms'].items()])
