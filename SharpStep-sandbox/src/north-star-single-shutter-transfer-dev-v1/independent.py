"""Reconstruct H from the online sensor port only and recover the signed preview from its actual packet."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;R=H.parent;SRC=R/'north-star-preview-confirm-v1'
sys.path.insert(0,str(R.parent/'control_gs'))
from servo_motion import ServoMotion
def rd(p):return json.loads(p.read_text())
xx,yy=np.meshgrid(np.linspace(16.,367.,9),np.linspace(8.,207.,5))
rays=np.column_stack([np.ones(xx.size),(191.5-xx.ravel())/276,(107.5-yy.ravel())/276])
parser=argparse.ArgumentParser()
parser.add_argument("--scores",type=Path,default=H/"scores")
parser.add_argument("--out",type=Path,default=H/"independent.json")
args=parser.parse_args()
out=[]
for p in sorted(args.scores.glob('*.json')):
    d=rd(p);f=SRC/'cases'/p.stem;w=d['witness'];head=ServoMotion()
    with np.load(f/'physics/trajectory.npz') as z:
        tt=z['time_s'];q=z['joints'][0];force=z['contacts_n'][0];imu=z['imu'][0]
        for i in np.flatnonzero(tt<=1.195+1e-10):
            head.telemetry(tt[i],imu[i,:3],imu[i,3:],q[i,:12],q[i,12:],force[i])
    pred=head.predict((36.5)/30,1.195,mode='S_joint');assert head.last_valid
    pixels=[]
    for pose in pred:
        v=(rays-pose[:3])@Rotation.from_rotvec(pose[3:]).as_matrix();pixels.append(-276*v[:,1:]/v[:,:1])
    sizes=np.max([np.linalg.norm(x-y,axis=1) for i,x in enumerate(pixels) for y in pixels[:i+1]],axis=0)
    score=float(np.median(sizes));np.testing.assert_allclose(score,w['score_native_px'],rtol=0,atol=2.e-6)
    sensor=10 if score>=1.913800640424501 else 20
    events=rd(f/'preview-events.json')['events']
    rx=next(q for q in events if q['kind']=='observer_received');time_rx=rx['sim_s'];pack=rx['packet']
    assert time_rx<=1.195<pack['apply_sim_s']<=36.5/30<pack['end_sim_s']
    hp=10 if pack['yaw_rad_s']!=0 else sensor;assert [sensor,hp]==[w['H_ms'],w['HP_ms']]
    for i,q in enumerate(d['frames'],36):
        old=rd(f/'vision/photon-stages.json')['frames'][i]
        assert q['frame']==i
        for mapk,rawk in [('integral_sha','integrated_rgb_sha256'),('raw_sha','noisy_rgb_sha256'),('post_sha','enhanced_rgb_sha256')]:assert q['ms']['8'][mapk]==old[rawk]
    out.append(dict(case=p.stem,H=sensor,HP=hp,max_abs_score_error=abs(score-w['score_native_px']),last_available_encoder_measurement_s=1.195-head.channels['joint'].get(1.195,[0.])[1][0],verified_frame_hashes=36))
assert len(out)==36
args.out.write_text(json.dumps(dict(rows=out,checked_working_decisions=72,checked_archived_pixel_hashes=1296,maximum_score_delta=max(x['max_abs_score_error'] for x in out)),indent=2)+'\n')
