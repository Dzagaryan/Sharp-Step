"""Bind physically acquired/scored RGB to actual motor images, and count displaced frames."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def verify(files):
    base=HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'
    rows={}
    for p in files:
        measure=json.loads(p.read_text())
        for arm,expected in measure['hashes'].items():
            name=measure['route']+'-'+arm
            if name in rows:continue
            root=base/'cases'/name
            event=json.loads((root/'events.json').read_text())
            with np.load(root/'vision/frames.npz') as f,np.load(root/'vision/motor-rgb.npz') as m,np.load(root/'actors.npz') as act:
                raw,post,ids,used=f['raw'],f['enhanced'],m['frame_id'],m['rgb']
                np.testing.assert_equal(digest(raw),expected['raw']);np.testing.assert_equal(digest(post),expected['post'])
                picked=[a for a in event['acts'] if a['selected'] is not None]
                np.testing.assert_array_equal([a['selected'] for a in picked],ids);np.testing.assert_array_equal(post[ids],used)
                assert list(np.unique(ids))==ids.tolist() and set(ids)<=set(range(72))
                for a in picked:
                    i=a['selected'];assert event['frames'][i]['ready_host']<=a['applied_host']
                    assert abs(act['time_s'][a['tick']]-a['sim'])<1e-8
                    assert abs(act['body_request'][a['tick'],2]-a['yaw'])<2e-6
                rows[name]=dict(scored=72,used_by_actuator=int(len(ids)),actual_motor_rgb_sha=digest(used),
                                ids_missing_before_60=sorted(set(range(60))-set(ids.tolist())),ids_missing_all=sorted(set(range(72))-set(ids.tolist())))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('files',nargs='+',type=Path);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
    args.out.write_text(json.dumps(verify(args.files),indent=2)+'\n')
