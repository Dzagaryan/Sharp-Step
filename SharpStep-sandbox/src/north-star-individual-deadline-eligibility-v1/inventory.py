import hashlib,json,os
from pathlib import Path

here=Path(__file__).resolve().parent
runs=here.parent
archive=runs/'north-star-half-individual-clock-dev-v1'
native=runs/'north-star-half-horizon-marker-dev-v1'
d=json.loads((archive/'design.json').read_text())
paths={archive/'design.json',archive/'registration.sha256',archive/'completed.sha256',runs/'north-star-moving-target-deadline-dev-v1/world.py',runs/'north-star-collider-scene-dev-v1/scene_v2.py',runs.parent/'control_gs/render.py'}
paths.add(runs.parent/'control_gs/scene.cpp')
for route,arm in d['assignments']:
    case=archive/'cases'/(route+'-'+arm)
    for file in ('events.json','actors.npz','physical-target.npz','physics/trajectory.npz','vision/motor-rgb.npz','vision/frames.npz'):
        paths.add(case/file)
    paths.add(archive/'scores'/(case.name+'.json'))
    for file in ('events.json','wall-clock.npz'): paths.add(native/'cases'/(route+'-half')/file)
for name in ('north-star-frame-deadline-dev-v1','north-star-anticipation-individual-clock-dev-v1','north-star-rsfull-single-frame-clock-dev-v1','north-star-rsfull-clock-policy-transfer-dev-v1','north-star-half-individual-clock-dev-v1','north-star-visual-correction-deadline-dev-v1','north-star-ready-point-deadline-dev-v1'):
    paths.add(runs/name/'README.md')
with (here/'inputs.sha256').open('w') as out:
    for path in sorted(paths):
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        out.write(f'{digest}  {os.path.relpath(path,here)}\n')

