"""Declare paired assignments and conditions before seeing outcomes."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
old=json.loads((here.parent/'north-star-full-frame-motor-confirm-v1/design.json').read_text())
keep=['duration_s','warmup_s','sample_hz','control_hz','observer_transport_ms','camera_offset_m','frames','fps','light','anchor','size','knot_s','amplitude','target_rgb','wide_fx_px','cx_px','cy_px','angular_reference_tangent']
d={k:old[k] for k in keep}
d.update(readout_ms=12,subframes=8,primary_frame_ids=list(range(6,66)),sensor_profiles={
 'fast':[[200,200,200],[0,0,0]],'slowimu':[[10,200,200],[20,0,0]],
 'slowenc':[[200,20,200],[0,20,0]],'slowfoot':[[200,200,10],[0,0,20]]})
rng=np.random.default_rng(82452600)
d['clips']=[]
for i,(surface,vel) in enumerate(zip(['flat','wave','uneven','flat'],[.12,.32,.24,.55])):
    route=dict(old['clips'][0]);name=f'rates{i+1:02d}'
    route.update(clip_id=name,route=name,split='development',surface=surface,seed=int(rng.integers(1,2**30)),scene_seed=int(rng.integers(1,2**30)),world_seed=int(rng.integers(1,2**30)),offsets=[0.]+rng.uniform(-.48,.48,4).tolist(),initial_pose=dict(x=float(rng.uniform(-.12,-.04)),y=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.015,.015))),phase=i%2,
     profile='moving marker yaw under live optical feedback',command_waypoints=[[-2.,0.,0.,0.],[-1.6,0.,0.,0.],[-.4,vel,0.,0.],[.65,vel,0.,0.],[1.1,vel*(.5 if i%2 else 1.),.025*i,0.],[2.48,vel,0.,0.]])
    d['clips'].append(route)
arms=['A']+[m+'-'+c for c in d['sensor_profiles'] for m in ['B','V']]
# Complete one paired route early; randomize within blocks to reduce timing drift.
d['assignments']=[[r['clip_id'],a] for r in d['clips'] for a in rng.permutation(arms).tolist()]
(here/'design.json').write_text(json.dumps(d,indent=2)+'\n')
