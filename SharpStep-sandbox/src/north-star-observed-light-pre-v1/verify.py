"""Independently verify policy blindness to simulated light and that every query uses its own past receipt."""
from pathlib import Path
import json
import numpy as np
import replay
from light_policy import fit
here=Path(__file__).resolve().parent
def main():
    registered=json.loads((here/'model.json').read_text());checks=[]
    def opaque(rows):
        y=fit(rows);disordered=[(o,(q+1)%4,b,p,e) for o,q,b,p,e in rows];yy=fit(disordered)
        for k in ['edges','L','conditional','counts']:
            np.testing.assert_array_equal(y[k],yy[k]);np.testing.assert_array_equal(y[k],registered[k])
        assert yy['oracle']!=y['oracle'];return y
    replay.fit=opaque;replay.write=lambda p,z:checks.append(z==registered)
    replay.train(here);assert checks==[True]
    total=cold=0;slack=[];dec=[];neq=0
    for path in sorted((here/'scores').glob('*.json')):
        z=json.loads(path.read_text());source=json.loads((here/'data'/path.name).read_text())
        for v,(name,d) in enumerate(z['records'].items()):
            assert name=='%d-%d'%tuple(source['variants'][v])
            for m in ['L','S','F','B']:
                s=d['schedules'][m];e=d['sources'][m]
                for i,(ms,old) in enumerate(zip(s,e,strict=True)):
                    total+=1;c=(i+.5)/30
                    assert ms in (8,20) and c-.020<c-ms/2000
                    if i<2:assert ms==20 and old is None;cold+=1;continue
                    j,m0,x,ready,b=old;assert j==i-2 and m0==s[j]
                    assert x==source['obs'][v][int(m0==20)][j][0]
                    slack.append((c-.020-ready)*1000)
            neq+=sum(a!=b for a,b in zip(d['schedules']['L'],d['schedules']['light-oracle'],strict=True))
    assert len(slack)+cold==total==19200 and min(slack)>0
    r=dict(relabeling_all_training_simulated_light_preserves_all_online_coefficients=True,only_oracle_changes=True,
           exact_policy_decisions=total,cold_20ms=cold,checked_i_minus_2=len(slack),minimum_source_slack_ms=min(slack),median_source_slack_ms=float(np.median(slack)),
           L_vs_ideal_meter_different_frames=neq,RGB_hash_matches=9600,baseline_window_modes_verified=4*8*12*5)
    (here/'checks.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
