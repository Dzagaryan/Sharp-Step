"""Freeze only previously generated reference datasets and the finite pilot design."""
import json,hashlib,os
from pathlib import Path
p=Path(__file__).resolve().parent;d=json.loads((p/'design.json').read_text());b=p.parent/d['source']
paths=[p/n for n in ('design.json','pilot.py','measure.sh','score.py','offline_qa.py','offline-qa.json','physics-54.json','physics-119.json','physics-661.json','freeze.py')]+[b/'registration.sha256']
for clip in d['clips']:
 f=b/'cases'/(clip['clip_id']+'-'+d['reference_arm']);paths.extend(f/s for s in ('physics/trajectory.npz','physics/metadata.json','vision/all-actor-applications.npz','vision/photon-stages.json','vision/frames.npz','vision/controller.json'))
paths.extend(p.parents[1]/s for s in ('control_gs/motions_isaac.py','control_gs/render.py','control_gs/visual_servo.py','control_gs/photon_restore.py','assets/go2-rough/policy.pt','runs/north-star-wall-clock-v1/tile_noise.py'))
with (p/'registration.sha256').open('x') as out:
 for f in paths:
  with f.open('rb') as src:dig=hashlib.file_digest(src,'sha256').hexdigest()
  out.write(dig+'  '+os.path.relpath(f,p)+'\n')
