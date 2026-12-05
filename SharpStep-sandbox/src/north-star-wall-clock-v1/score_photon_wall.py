"""Join delivered enhanced RGB to the actual motor action; score noise, restore, timing and quality."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from summarize import ROOT, LIMIT_MS, q95, review
STAND=ROOT.parents[1];sys.path.insert(0,str(STAND/'control_gs'))
from render import Renderer,to_uint8,write_json
from score_visual_servo import image_metrics
from visual_servo import ServoVision

ARMS=('motion_c-photon_c','motion_s-photon_s','fixed8-photon')

def analyze(case):
    out=case/'vision/photon-score.json'
    if out.is_file():return json.loads(out.read_text())
    vision=case/'vision';native=review(case);wall=json.loads((vision/'wall-clock.json').read_text());controller=json.loads((vision/'controller.json').read_text());raw=json.loads((vision/'photon-stages.json').read_text())
    stamps=raw['frames'];epoch=wall['epoch_monotonic_s'];tc,tw=np.array(wall['ticks']).T
    with np.load(vision/'frames.npz') as f:pos,rot=(f[k] for k in ('origin','rotation'))
    camera=Renderer.from_pose(pos[0],rot[0],controller['seed'],True);sharp=[];z=[]
    for p,r in zip(pos,rot):camera.paint(p,r);sharp.append(to_uint8(camera.linear));z.append(camera.depth.copy())
    with np.load(vision/'photon-rgb.npz') as array:noisy,enhanced=array['noisy_rgb'],array['enhanced_rgb']
    cv2.setNumThreads(1)
    quality=image_metrics(dict(target=np.array(sharp),raw=noisy,output=enhanced,depth_z_m=np.array(z),origin=pos,rotation=rot))
    stages={k:[] for k in ('center_to_linear','noise_emulation','restore','detector','center_to_enhanced','enhanced_to_action','maps_lead_before_shutter','camera_program_lead_before_shutter')}
    open_at=[];delivered=[];used=[]
    programmed_before=0;maps_before=0
    np.testing.assert_allclose([r['center_s'] for r in controller['rows']],(np.arange(36)+.5)/30,rtol=0,atol=1e-12)
    for i,(state,s,w) in enumerate(zip(controller['rows'],stamps,wall['frames'])):
        assert s['frame_id']==i and s['exposure_ms'] in (2,8) and state['exposure_ms']==s['exposure_ms']
        assert hashlib.sha256(enhanced[i]).hexdigest()==s['enhanced_rgb_sha256'] and hashlib.sha256(noisy[i]).hexdigest()==s['noisy_rgb_sha256']
        detect=ServoVision.find_box(enhanced[i]);assert (detect is None and state['target_u_px'] is None) or abs(detect-state['target_u_px'])<1e-8
        c=epoch+w['observed_center_s'];opening=epoch+np.interp(state['center_s']-s['exposure_ms']/2000.,tc,tw);prog=raw['preparation'][str(i)]
        stages['center_to_linear'].append((s['wall_linear_ready']-c)*1e3);stages['noise_emulation'].append((s['wall_noisy_ready']-s['wall_linear_ready'])*1e3)
        stages['restore'].append((s['wall_enhanced_ready']-s['wall_noisy_ready'])*1e3);stages['detector'].append((s['wall_target_ready']-s['wall_enhanced_ready'])*1e3)
        stages['center_to_enhanced'].append((s['wall_enhanced_ready']-c)*1e3);stages['enhanced_to_action'].append((epoch+w['host_used_s']-s['wall_enhanced_ready'])*1e3 if w['host_used_s'] is not None else np.inf)
        stages['maps_lead_before_shutter'].append((opening-prog['wall_maps_ready'])*1e3);stages['camera_program_lead_before_shutter'].append((opening-prog['wall_camera_choice_ready'])*1e3)
        maps_before+=prog['wall_maps_ready']<=opening;programmed_before+=prog['wall_camera_choice_ready']<=opening
        delivered.append(s['wall_enhanced_ready']);open_at.append(opening);used.append(w['host_used_s'])
        assert w['host_used_s'] is None or epoch+w['host_used_s']>=s['wall_target_ready']
    deadlines=[w['scheduled_center_to_use_ms'] for w in wall['frames']]
    def metric(v):
        a=np.array(v);return dict(p50_ms=float(np.percentile(a,50)) if np.isfinite(np.percentile(a,50)) else None,p95_ms=q95(a))
    row=dict(capture=raw['capture'],restoration=raw['restoration'],light=raw['light'],frames=len(stamps),native=native,quality=quality,
             maps_before_open=int(maps_before),programmed_before_open=int(programmed_before),exposure_2ms=sum(s['exposure_ms']==2 for s in stamps),
             stage={k:metric(v) for k,v in stages.items()},latencies_ms_missing_as_null=deadlines,
             enhanced_rgb_rate_hz=(len(delivered)-1)/(delivered[-1]-delivered[0]),finite_action_hash_verified=len(controller['applied']))
    write_json(out,row);return row


def aggregate(root):
    results={};pairs={};rng=np.random.default_rng(289583)
    for arm in ARMS:
        by_seed={}
        for i in range(1,13):
            fold=root/f'{i:02d}-{arm}'
            if (fold/'vision/wall-clock.json').is_file():by_seed[f'{i:02d}']=analyze(fold)
        if not by_seed:continue
        all_rows=list(by_seed.values());n=sum(v['frames'] for v in all_rows);applied=sum(v['native']['applied'] for v in all_rows);lat=[x if x is not None else np.inf for r in all_rows for x in r['latencies_ms_missing_as_null']]
        stage={k:float(np.median([v['stage'][k]['p95_ms'] for v in all_rows if v['stage'][k]['p95_ms'] is not None])) for k in all_rows[0]['stage']}
        quality={key:{m:float(np.mean([v['quality'][key][m] for v in all_rows if v['quality'][key][m] is not None])) for m in all_rows[0]['quality'][key]} for key in ('raw','output')}
        results[arm]=dict(routes=len(all_rows),frames=n,applied=applied,within_nominal_budget=sum(r['native']['within_nominal_budget'] for r in all_rows),
                    qualifying_routes=sum(r['native']['qualified_actuator_deadline'] for r in all_rows),p95_scheduled_center_to_apply_ms=q95(lat),
                    enhanced_rgb_rate_hz_range=[min(r['enhanced_rgb_rate_hz'] for r in all_rows),max(r['enhanced_rgb_rate_hz'] for r in all_rows)],
                    maps_before_open=sum(r['maps_before_open'] for r in all_rows),programmed_before_open=sum(r['programmed_before_open'] for r in all_rows),
                    two_ms_frames=sum(r['exposure_2ms'] for r in all_rows),stage_median_of_route_p95_ms=stage,mean_route_quality=quality,by_seed=by_seed)
    for cmp in ARMS[1:]:
        if ARMS[0] not in results or cmp not in results: continue
        a,b=(results[k]['by_seed'] for k in (ARMS[0],cmp));ids=sorted(set(a)&set(b));values={}
        if not ids:continue
        for key,getter in {'latency_advantage_ms':lambda x:x['native']['scheduled_center_to_applied_p95_ms'],
                           'quality_gain_db':lambda x:x['quality']['output']['mean_frame_psnr_db']}.items():
            vals=[((b[k],a[k]) if key=='latency_advantage_ms' else (a[k],b[k])) for k in ids]
            if any(getter(x) is None or getter(y) is None for x,y in vals):values[key]=None;continue
            d=np.array([getter(x)-getter(y) for x,y in vals]);bs=rng.choice(d,(10000,len(d))).mean(axis=1);values[key]={'mean':float(d.mean()),'paired_bootstrap_95':np.percentile(bs,[2.5,97.5]).tolist()}
        pairs[cmp]=dict(n=len(ids),**values)
    return dict(arms=results,paired_C_vs=pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path);a=p.parse_args()
    if a.case:analyze(a.case)
    else:
        report=aggregate(ROOT/'photon-cases');write_json(ROOT/'photon-wall-results.json',report)
        for key,val in report['arms'].items():print(key,val['routes'],val['frames'],val['applied'],val['p95_scheduled_center_to_apply_ms'],val['within_nominal_budget'])
