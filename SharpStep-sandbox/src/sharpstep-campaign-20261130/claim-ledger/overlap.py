"""Audit identities from assigned seed/scene or recorded mission and native left-frame indices."""
from pathlib import Path
from itertools import combinations
import ast, json
from collections import Counter
H=Path(__file__).resolve().parent
B=H.parent
def read(p):return json.loads((B/p).read_text())
def clips(p):return read(p)['clips']
designs={s:clips(s+'/design.json') for s in ['twist-forecast','twist-transfer','command-to-landmark/independent','pointing-model/optimized','target-mount/repair/confirm','causal-frame-fusion/independent','restoration-confirm','fast-confirm','odometry-restoration/local-residual/independent','fiducial-reading/native']}
for n in ['deadline','third','geometry','zone']:designs['fiducial/'+n]=clips('fiducial-reading/'+n+'-design.json')
fast=designs['fast-confirm']
designs.update({'timely-point':fast[2::5],'camera-domain native':fast[3::5],'fiducial/foils':fast[30:],'fiducial/background':fast})
# Source IDs in the route tables are verified against actual selected native captures.
def required_ids(path):return {p.stem for p in (B/path).glob('*.json')}
assert required_ids('fiducial-reading/foils-events')=={s['clip_id'] for s in designs['fiducial/foils']}
assert required_ids('fiducial-reading/background')=={s['clip_id'] for s in fast}
seedsets={n:{(s['seed'],s['scene_seed']) for s in rows} for n,rows in designs.items()}
main=list(designs)[:10];assert all(not(seedsets[a]&seedsets[b]) for a,b in combinations(main,2))
from csv import DictReader
with (B/'target-mount/live-test-frames.csv').open() as f:mount={q['family'] for q in DictReader(f)}
with (B/'target-mount/repair/opened/frames.csv').open() as f:opened={q['family'] for q in DictReader(f)}
with (B/'target-mount/tracked-vision/confirm-routes.csv').open() as f:tracked={q['family'] for q in DictReader(f)}
assert mount==opened=={s['family'] for s in designs['command-to-landmark/independent']}
assert tracked=={s['family'] for s in designs['target-mount/repair/confirm']}
camera=read('camera-domain-training/folds.json')
phys=read('physical-twist-forecast/design.json')['grandtour']
cam_names=set.union(*map(set,camera.values()))
assert all(set(phys[a]).isdisjoint(phys[b]) for a,b in combinations(phys,2))
syntax=ast.parse((B/'camera-domain-training/camera.py').read_text())
starts={n.targets[0].id:ast.literal_eval(n.value) for n in syntax.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['TRAIN','TEST']}
frames={k:{i for s in vv for i in range(s,s+12)} for k,vv in starts.items()}
sets={}
for name,p,key,field in [('odom tested','odometry-restoration/physical-transfer/design.json','long','left'),('stereo correspondence','physical-stereo-correspondence/design.json','long','left'),('temporal rescue','physical-temporal-rescue/design.json','holdout','ids'),('streaming pose','physical-streaming-pose/design.json','new','ids'),('codec pose','physical-codec-pose/design.json','new','ids'),('burst','odometry-restoration/physical-burst/design.json','long','packets')]:
 ws=read(p)[key];ws=ws['windows'] if isinstance(ws,dict) else ws
 sets[name]={i for row in ws for v in row[field] for i in (v if isinstance(v,list) else [v])}
a=dict(native_sizes={n:len(v) for n,v in seedsets.items()},separate_native_designs=main,exact_native_overlap={a+' | '+b:len(va&vb) for (a,va),(b,vb) in combinations(seedsets.items(),2) if va&vb},mount_source=dict(primary_and_opened_vs_command_to_landmark=len(mount),tracked_confirm_vs_repair_confirm=len(tracked)),camera_missions={k:sorted(cam_names&set(v)) for k,v in phys.items()},held_missions_by_date=dict(Counter(k[:10] for k in phys['holdout'])),camera_source_frames=dict(train=len(frames['TRAIN']),test=len(frames['TEST']),shared=sorted(frames['TRAIN']&frames['TEST'])),native_left_frames_in_one_long_ride={k:len(v) for k,v in sets.items()},same_octosense_ride_shared_exact_native_left_frames={n:len(v&sets['odom tested']) for n,v in sets.items() if n!='odom tested'})
(H/'overlap.json').write_text(json.dumps(a,indent=2)+'\n')
