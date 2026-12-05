from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
src=R.parent/'north-star-mixed-material-phase-confirm-v1'
assert (src/'station-released-utc.txt').exists()
d=json.loads((src/'design.json').read_text());assert len(d['assignments'])==80
files=[src/'station-released-utc.txt',src/'design.json',src/'implementation.sha256',src/'registration.sha256']
for x in d['main_order']:
    p=src/'cases'/'-'.join(x)
    for n in ('finished.txt','actors.npz','physics/trajectory.npz','physical-target.npz','material-witness.json','vision/frames.npz','vision/motor-rgb.npz','events.json'):files.append(p/n)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(R/'inputs.sha256').write_text(''.join(sha(p)+'  ../'+str(p.relative_to(R.parent))+'\n' for p in sorted(files)))
