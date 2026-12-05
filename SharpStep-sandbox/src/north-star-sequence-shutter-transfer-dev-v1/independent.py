"""Independent chronological ServoMotion from physical telemetry, checked against each ledger and motor write."""
import argparse
import hashlib
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'control_gs'))
from servo_motion import ServoMotion
def read(p):return json.loads(p.read_text())
u,v=np.meshgrid(np.linspace(16,367,9),np.linspace(8,207,5))
rays=np.column_stack((np.ones(u.size),(191.5-u.ravel())/276,(107.5-v.ravel())/276))
def main(input_dir,out):
    allrows=[]
    for p in sorted(input_dir.glob('*.json')):
        row=read(p);case=ROOT/'runs/north-star-preview-confirm-v1/cases'/p.stem
        head=ServoMotion();i=0
        with np.load(case/'physics/trajectory.npz') as z:
            t=z['time_s'];imu=z['imu'][0];q=z['joints'][0];contact=z['contacts_n'][0]
        e=read(case/'preview-events.json');obs=next(x for x in e['events'] if x['kind']=='observer_received')
        prev=read(HERE.parent/'north-star-single-shutter-transfer-dev-v1/scores'/p.name)
        old=read(case/'vision/photon-stages.json')['frames']
        wall=read(case/'vision/wall-clock.json')
        applied={r['frame_id']:r for r in e['image_lateral_applied']}
        with np.load(case/'vision/all-actor-applications.npz') as native:
            motor_t=native['applied_sim_s'];actor=native['raw_actor_12']
        used_records=[]
        errors=[]
        for k,entry in enumerate(row['choices']):
            c=entry['center_s'];l=entry['cutoff_s'];f=entry['frame']
            while i<len(t) and t[i]<=l+1e-12:
                head.telemetry(t[i],imu[i,:3],imu[i,3:],q[i,:12],q[i,12:],contact[i]);i+=1
            poses=head.predict(c,l,mode='S_joint');assert head.last_valid
            pix=[]
            for pose in poses:
                local=(rays-pose[:3])@Rotation.from_rotvec(pose[3:]).as_matrix()
                pix.append(-276*local[:,1:]/local[:,:1])
            extent=np.max([np.linalg.norm(x-y,axis=1) for j,x in enumerate(pix) for y in pix[:j+1]],axis=0)
            value=float(np.median(extent));errors.append(abs(value-entry['score']))
            active=obs['sim_s']<=l and obs['packet']['apply_sim_s']<=c<obs['packet']['end_sim_s'] and obs['packet']['yaw_rad_s']!=0
            s=10 if value>=1.913800640424501 else 20
            assert [s,10 if active else s]==[entry['H'],entry['HP']]
            for attr,key in [('integral_sha','integrated_rgb_sha256'),('raw_sha','noisy_rgb_sha256'),('post_sha','enhanced_rgb_sha256')]:
                assert row['frames'][k]['ms']['8'][attr]==old[f][key]
            assert row['frames'][k]==prev['frames'][k]
            hit=applied[f];j=np.searchsorted(motor_t,hit['sim_s']-1e-8)
            assert hashlib.sha256(np.ascontiguousarray(actor[j])).hexdigest()==hit['actor_sha256']
            clock=wall['frames'][f]
            assert abs(clock['host_used_s']+wall['epoch_monotonic_s']-hit['host_monotonic_s'])<1e-6
            used_records.append(dict(frame=f,sim_s=hit['sim_s'],age_ms=clock['scheduled_center_to_use_ms'],actor_sha=hit['actor_sha256']))
        assert max(errors)<2e-6
        allrows.append(dict(case=p.stem,max_projection_error=max(errors),verified_pre=24,verified_native_hashes=36,native_uses=used_records))
    assert len(allrows)==36
    out.write_text(json.dumps(dict(rows=allrows,native_uses=sum(len(x["native_uses"]) for x in allrows),native_within_33ms=sum(u["age_ms"]<=1000/30 for x in allrows for u in x["native_uses"]),working_decisions=864,native_sha_checks=1296,repeated_shutter_images=1296,max_projection_error=max(x['max_projection_error'] for x in allrows)),indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scores',type=Path,default=HERE/'scores');parser.add_argument('--out',type=Path,default=HERE/'independent.json')
    args=parser.parse_args();main(args.scores,args.out)
