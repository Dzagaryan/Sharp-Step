from hashlib import sha256
from common import HERE,LIVE,PRE,RUNS,read
import os
def filehash(p):
    with p.open('rb') as f:return __import__('hashlib').file_digest(f,'sha256').hexdigest()
paths=[LIVE/n for n in ['design.json','weighted.so','weighted.cpp','live.py','live_weighted.py','registration.sha256','integration.sha256']]
paths.extend([PRE/'light_policy.py',PRE/'model.json',RUNS/'north-star-original-pre-blur-v1/study.py',RUNS/'north-star-fresh-exposure-policy-v1/policy.py',RUNS/'north-star-original-pre-blur-v1/predictions.json',RUNS/'north-star-chroma-exact-bench-v1/fast_chroma.py',RUNS/'north-star-chroma-exact-bench-v1/chroma.so',RUNS/'north-star-directional-luma-optics-dev-v1/operators.py',RUNS/'north-star-readout-bench-v1/optimized.py',RUNS.parent/'control_gs/photon_restore.py',RUNS.parent/'restoration/evaluate_feature_tracks.py'])
for row in read(LIVE/'design.json')['order']:
    if row[2]=='F8':
        case=LIVE/'cases'/'-'.join(row)
        paths.extend(case/f for f in ['physics/trajectory.npz','actual-actions.npz','acquisition-evidence.json','vision/centers.npz','vision/camera.npz','vision/camera.json','vision/exposure-clock.npz','finished.txt'])
(HERE/'sources.sha256').write_text(''.join(f'{filehash(p)}  {os.path.relpath(p,HERE)}\n' for p in paths))
