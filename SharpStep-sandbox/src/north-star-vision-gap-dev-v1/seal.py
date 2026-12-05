"""Опечатывание нативных записей и входов исследования."""
import hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parent
def seal(paths,label):
    with (root/label).open('w') as m:
        for p in sorted(paths):
            with p.open('rb') as f:z=hashlib.file_digest(f,'sha256')
            m.write(f'{z.hexdigest()}  {p}\n')
d=json.load(open('design.json'))
sources=[]
for route in set(d['probes'].values()):
    path=Path('..')/d['source']/'cases'/f"{route}-{d['arm']}"
    for nm in ('vision/frames.npz','vision/controller.json','vision/task-yaw.json','vision/all-actor-applications.npz','vision/photon-stages.json','physics/trajectory.npz','physics-colliders.json'):
        sources.append(path/nm)
sources.extend(Path(x) for x in ('../../assets/go2-rough/SHA256SUMS','../../assets/go2-rough/policy.pt','../../control_gs/visual_servo.py','../../control_gs/photon_restore.py','../../control_gs/render.py','../north-star-wall-clock-v1/tile_noise.py'))
seal(sources,'references.sha256')
seal([p for p in Path('cases').rglob('*') if p.is_file()],'physical.sha256')
seal([Path(p) for p in ('scope.sha256','registration.sha256','collector.sha256','scoring.sha256','references.sha256','physical.sha256','README.md','results.json','centers.csv','report.py','seal.py','reproduce.sh')],'completed.sha256')
