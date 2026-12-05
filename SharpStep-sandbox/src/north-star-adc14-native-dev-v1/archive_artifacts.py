"""Hash all interventions and all streams; include 14-bit electrical codes when present."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;A=R.parent/'north-star-light-switch-live-v1'
d=json.loads((R/'design.json').read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=['actual-actions.npz','body-truth.npz','bus.json','controller.json','identity.json','physics-colliders.json','physics/trajectory.npz','physics/metadata.json','acquisition-evidence.json','vision/camera.json','vision/camera.npz','vision/centers.npz','vision/exposure-clock.npz','vision/motor-rgb.npz','vision/optical-ingress.json','vision/poll-events.json','wall-clock.json','wall-clock.npz','started.txt','finished.txt']
if 'adc14' in R.name:files.append('vision/adc14.npy')
paths=[Path('cases')/'-'.join(row)/f for row in d['order'] for f in files]
(R/'cases.sha256').write_text(''.join(f'{digest(R/p)}  {p}\n' for p in paths))
