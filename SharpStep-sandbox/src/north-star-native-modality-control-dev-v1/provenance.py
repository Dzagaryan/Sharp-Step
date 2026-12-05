import hashlib,json,os
from pathlib import Path
H=Path(__file__).resolve().parent
def sh(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((H/'design.json').read_text());rows=d['pilot']+(d['prospective'] if json.loads((H/'pilot-gate.json').read_text())['passed'] else [])
paths=set()
for route,arm in rows:
    case=H/'cases'/(route+'-'+arm)
    paths.update(case/y for y in ['actors.npz','events.json','ingress.json','physical-target.npz','physics/trajectory.npz','physics/metadata.json','target-witness.json','vision/adc14.npy','vision/frames.npz','vision/motor-rgb.npz','wall-clock.npz','started.txt','finished.txt'])
(H/'cases.sha256').write_text(''.join(sh(p)+'  '+os.path.relpath(p,H)+'\n' for p in sorted(paths)))
