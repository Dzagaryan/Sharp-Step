"""Check frame provenance, input separation and FLU/optical scoring convention."""
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from run import HERE,LIVE,KEYS,M,distance
from visual_odometry import K

rng=np.random.default_rng(266772)
x=rng.uniform([-1,-.5,2.],[1,.5,4.],(60,3))
world0=Rotation.from_euler('ZYX',[8.,-2.,3.],degrees=True).as_matrix()
world1=Rotation.from_euler('ZYX',[10.,-3.,2.],degrees=True).as_matrix()
actual=M@world1.T@world0@M.T
t=np.array([-.09,.012,-.08])
y=x@actual.T+t
def project(p):
    u=p@K.T
    return u[:,:2]/u[:,2,None]
skew=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0.]])
E=skew@actual
n,found,_,_=cv2.recoverPose(E,project(x),project(y),K)
assert n==len(x) and distance(found,actual)<1e-7
score=json.loads((HERE/'summary.json').read_text())
hash_count=0;interval_count=0
for p in sorted((HERE/'routes').glob('*.json')):
    doc=json.loads(p.read_text())
    for name in KEYS:
        arm=doc['arms'][name]
        native=LIVE/doc['clip_id']/'1000'/name/'vision'
        for filename,key in [('frames.npz','saved_rgb_sha256'),('controller.json','controller_sha256')]:
            assert sha256((native/filename).read_bytes()).hexdigest()==arm[key]
            hash_count+=1
        for key in ('raw','output'):
            intervals=arm[key]['intervals'];assert len(intervals)==7
            assert [v['start_id'] for v in intervals]==list(range(0,35,5))
            for v in intervals:
                assert np.isfinite(v['rotation_error_deg']) and v['rotation_error_deg']>=0.
                if v['status']!='ok':
                    assert np.array_equal(v['rotation'],np.eye(3))
                    assert abs(v['rotation_error_deg']-v['actual_rotation_deg'])<1e-10
            assert sum(v['status']!='ok' for v in intervals)==arm[key]['lost']
            interval_count+=7
assert hash_count==168 and interval_count==1176
result={'passed':True,'source_archives_and_clock_files_sha256':hash_count,'intervals_checked_including_failures':interval_count,
        'synthetic_optical_direction_recoverPose_error_deg':distance(found,actual),'native_reference_orientation_discrepancy_deg':score['max_saved_vs_native_SLERP_rotation_deg']}
(HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
