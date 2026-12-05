"""Manifest all files read from every completed scored path."""
from pathlib import Path
import argparse,hashlib,json,os
ROOT=Path(__file__).resolve().parent
HISTORY=ROOT.parent/'north-star-moving-target-anticipation-dev-v1'
NATIVE=ROOT.parent/'north-star-wide-adc-servo-integration-dev-v1'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs(files):
    paths={HISTORY/'design.json',NATIVE/'design.json',ROOT.parent.parent/'control_gs/render.py',
           ROOT.parent/'north-star-collider-scene-dev-v1/design.json',ROOT.parent/'north-star-collider-scene-dev-v1/scene_v2.py'}
    paths.update(HISTORY/'cases/anticipate-01-S'/k for k in ('images.npz','branch.json','optical-state.npz','physics/trajectory.npz','physical-target.npz'))
    for f in files:
        v=json.loads(f.read_text())
        for a in v['primary']['arms']:
            path=NATIVE/'cases'/(v['route']+'-'+a)
            paths.update(path/k for k in ('actors.npz','events.json','vision/frames.npz','vision/motor-rgb.npz','physics/trajectory.npz','physical-target.npz','finished.txt'))
    return ''.join(digest(path)+'  '+os.path.relpath(path,ROOT)+'\n' for path in sorted(paths))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('files',nargs='+',type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();a.out.write_text(inputs(a.files))
