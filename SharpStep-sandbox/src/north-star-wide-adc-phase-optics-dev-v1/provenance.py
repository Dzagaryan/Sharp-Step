import argparse,json,hashlib,os
from pathlib import Path
H=Path(__file__).resolve().parent;N=H.parent/'north-star-wide-adc-phase-live-dev-v1'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(root):
    paths={N/'design.json',N/'implementation.sha256',N/'registration.sha256',N/'audit.py',H.parent/'north-star-moving-target-deadline-dev-v1/world.py',H.parent.parent/'control_gs/render.py',
           H.parent/'north-star-collider-scene-dev-v1/scene_v2.py',H.parent/'north-star-collider-scene-dev-v1/design.json',H.parent.parent/'restoration/evaluate_feature_tracks.py'}
    for record in (root/'records').glob('*.json'):
        p=N/'cases'/record.stem;paths.add(N/'cases-scores'/record.name)
        paths.update(p/k for k in ('finished.txt','material-witness.json','physics/trajectory.npz','physical-target.npz','vision/frames.npz','vision/motor-rgb.npz','events.json','actors.npz'))
    return ''.join(f'{digest(p)}  {os.path.relpath(p,H)}\n' for p in sorted(paths))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);a=p.parse_args();(a.out/'inputs.sha256').write_text(manifest(a.out))
