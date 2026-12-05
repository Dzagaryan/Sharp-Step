"""Independent guardrail and data-integrity audit of the completed exposure trial."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REG=json.loads((HERE/'registration.json').read_text())
DES=json.loads((HERE/'design.json').read_text())['clips']
SUMMARY=json.loads((HERE/'summary.json').read_text())
for record in (HERE/'registration.sha256').read_text().splitlines():
    digest,file=record.split();assert sha256((HERE/file).read_bytes()).hexdigest()==digest
assert len(DES)==45 and len(set(d['seed'] for d in DES))==45 and all(d['split']=='confirmation' for d in DES)
arms={'fixed','sensors','sensors_body','oracle_raw_only'}
frames=photos=0
eligible,changed={n:0 for n in (100,1000,10000)},{n:0 for n in (100,1000,10000)}
motion_sha={}
for r in DES:
    key=r['clip_id']
    c=json.loads((HERE/'clips'/f'{key}.json').read_text())
    assert c['seed']==r['seed'] and c['group']==r['trajectory_group_id']
    m=HERE/'motion'/f'{key}.npz'
    motion_sha[key]=sha256(m.read_bytes()).hexdigest()
    assert c['motion_sha256']==motion_sha[key]
    by={}
    for w in c['windows_by_light']:
        start=w['frame_ids'][0];light=w['light']
        entry=by.setdefault(start,[])
        assert light not in entry and start in REG['windows']['start_frames_inclusive']
        entry.append(light)
        assert w['frame_ids']==list(range(start,start+14))
        assert set(w['shutters_ms'])==arms and all(len(v)==14 and set(v)<=set([2,8,16]) for v in w['shutters_ms'].values())
        choices=w['shutters_ms']; assert len(set(choices['fixed']))==1
        assert w['max_pre_prefix_diff']<1e-12 and w['max_post_prefix_diff']<1e-6
        assert w['n_sharp_eligible']<=w['n_geometrically_visible']<=w['n_near_initial']
        eligible[light]+=w['n_sharp_eligible']
        changed[light]+=int(np.count_nonzero(np.array(choices['sensors'][2:])!=np.array(choices['sensors_body'][2:])))
        for k,s in w['cells'].items():
            assert len(s['frame_psnr_db'])==12 and np.isfinite(s['frame_psnr_db']).all()
            assert 0<=s['error_sum_px192']<=2*w['n_sharp_eligible']+1e-6 and 0<=s['retained']<=w['n_sharp_eligible']
        photos+=12
    assert all(set(v)=={100,1000,10000} for v in by.values()) and len(by)==4
    frames+=12*len(by)
assert photos==6480 and frames==2160
assert len(set(eligible.values()))==1
for light,g in SUMMARY['light'].items():
    assert g['eligible_tracks']==eligible[int(light)] and g['pre_decisions_changed']==changed[int(light)]
    if light=='1000':
        status=g['primary_1000_gate']['status']
        if not g['all_eligible']:assert status=='inconclusive_tracking_support'
        else:assert (status=='passed') == all(g['primary_1000_gate']['guards'].values())
report={'passed':True,'distinct_trajectories':len(DES),'unique_centers':frames,
        'light_frame_conditions':photos,'sharp_track_eligible':eligible,'pre_changed':changed,'individual_motion_sha256':motion_sha}
(HERE/'result-audit.json').write_text(json.dumps(report,indent=2)+'\n')
files=['design.json','registration.json','summary.json','motion-audit.json','result-audit.json','experiment.py','summarize.py','audit_results.py','readiness.py','readiness.json','report.py','README.md']
files.extend(f"clips/{d['clip_id']}.json" for d in DES)
(HERE/'result-sha256.txt').write_text(''.join(f'{sha256((HERE/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
print('PASS',frames,photos,eligible)
