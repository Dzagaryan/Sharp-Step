"""Audit independently released GS corpus motion files, their event clocks and source provenance."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from motions import CORPUS, read, sha


def audit(package):
    design_path = package/'design.json'
    design = read(design_path)
    source_hash = sha(CORPUS/'motion/provenance/record_corpus.py')
    design_hash = sha(design_path)
    signoff = package/('design.sha256' if (package/'design.sha256').exists() else 'registration.sha256')
    assert f'{design_hash}  design.json' in signoff.read_text().splitlines()
    all_rows = []
    for spec in design['clips']:
        clip = spec['clip_id']
        motion_file = package/'motion'/f'{clip}.npz'
        meta = read(motion_file.with_suffix('.json'))
        checks = [('seed','seed'),('split','split'),('profile','scenario'),('surface','surface'),('scene_seed','scene_seed'),('trajectory_group_id','trajectory_group_id')]
        assert all(spec[k] == meta[j] for k,j in checks)
        assert meta['physics_provenance']['recorder_sha256'] == source_hash
        assert meta['physics_provenance']['design_sha256'] == design_hash
        assert meta['motion_sha256'] == sha(motion_file) and meta['physical_measurements']
        with np.load(motion_file,allow_pickle=False) as a:
            t = a['time_s']
            np.testing.assert_allclose(t,np.arange(1001)/200,atol=1e-12,rtol=0)
            np.testing.assert_allclose(a['reference_s'],(np.arange(150)+.5)/30,atol=1e-12,rtol=0)
            contacts = a['contacts_n']
            assert contacts.shape == (1001,4) and np.all(contacts>=0)
            assert a['imu'].shape == (1001,6) and a['joints'].shape == (1001,24)
            assert a['joint_target_issued_rad'].shape == (251,12)
            for name in a.files:
                assert np.isfinite(a[name]).all()
            np.testing.assert_allclose(np.linalg.norm(a['camera_orientation_wxyz'],axis=1),1.,atol=1e-6)
            for stream, ordered in {'body_command': ('issued_s','available_s','policy_use_s'),'joint_target': ('issued_s','available_s','applied_s')}.items():
                arr = [a[f'{stream}_{field}'] for field in ordered]
                assert all(len(x)==251 and np.all(np.diff(x) > 0) for x in arr)
                assert np.all(arr[0] <= arr[1]+1e-12) and np.all(arr[0] <= arr[2]+1e-12)
            np.testing.assert_allclose(a['first_imu_sample_after_application_s']-a['joint_target_applied_s'],.005,atol=1e-12,rtol=0)
            touched = (contacts > 5)
            fractions = touched.mean(axis=0)
            assert np.all(fractions>0) and np.all(fractions<1)
            rot=Rotation.from_quat(a['camera_orientation_wxyz'][:,[1,2,3,0]])
            tilt=np.rad2deg(np.arccos(rot.as_matrix()[:,2,2].clip(-1,1)))
            row=dict(clip_id=clip,seed=spec['seed'],split=spec['split'],surface=spec['surface'],profile=spec['profile'],
                     motion_sha256=meta['motion_sha256'],source_sha256=meta['source_sha256'],foot_contact_fraction_over_5n=fractions.tolist(),
                     camera_z_range_m=[float(a['camera_position_m'][:,2].min()),float(a['camera_position_m'][:,2].max())],
                     maximum_base_tilt_deg=float(tilt.max()),actual_horizontal_path_speed_m_s=meta['dynamics']['mean_horizontal_path_speed_m_s'])
            all_rows.append(row)
    n=len(all_rows)
    for field in ('seed','scene_seed','trajectory_group_id'):
        assert len(set(s[field] for s in design['clips'])) == n
    assert Counter(x['split'] for x in all_rows)==Counter(x['split'] for x in design['clips'])
    assert len(set(x['source_sha256'] for x in all_rows))==n
    report=dict(status='pass',clips=n,splits=dict(Counter(x['split'] for x in all_rows)),native_pose_samples=n*1001,
                unique_camera_frames=n*150,command_events_per_stream=n*251,measured_duration_s=n*5,
                overall_maximum_base_tilt_deg=max(x['maximum_base_tilt_deg'] for x in all_rows),
                overall_min_foot_contact_fraction_over_5n=min(min(x['foot_contact_fraction_over_5n']) for x in all_rows),
                script_sha256=sha(Path(__file__)),recorder_sha256=source_hash,design_sha256=design_hash,trajectories=all_rows)
    file=package/'motion-audit.json'
    file.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('trajectories','script_sha256','recorder_sha256','design_sha256')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',nargs='?',type=Path,default=CORPUS)
    audit(parser.parse_args().package.resolve())
