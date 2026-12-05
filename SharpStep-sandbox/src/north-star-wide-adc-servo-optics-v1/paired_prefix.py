"""First actual divergence, where full-frame common-view comparisons cease to hold."""
import argparse,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'


def prefix(arr1,arr2,t):
    assert arr1.shape==arr2.shape and arr1.shape[0]==len(t)
    equal=(arr1==arr2).reshape(len(t),-1).all(axis=1)
    idx=np.flatnonzero(~equal)
    first=int(idx[0]) if len(idx) else len(t)
    return dict(prefix_equal_points=first,total=len(t),last_equal_prefix_s=None if first==0 else float(t[first-1]),
                first_difference_s=None if first==len(t) else float(t[first]),all_equal_points=int(sum(equal)))


def measure(paths):
    p={}
    for fn in paths:
        d=json.loads(fn.read_text());aa=list(d['primary']['arms']);dirs=[BASE/'cases'/(d['route']+'-'+a) for a in aa]
        def cmp(filename,fields,clock):
            with np.load(dirs[0]/filename) as a,np.load(dirs[1]/filename) as b:
                t=a[clock];np.testing.assert_array_equal(t,b[clock])
                output={}
                for key in fields:
                    x,y=a[key],b[key]
                    if x.shape[0]==1:x,y=x[0],y[0]
                    output[key]=prefix(x,y,t)
                return output
        p[fn.stem]=dict(motor=cmp('actors.npz',['raw_actor','joint_target','body_request'],'time_s'),
                        physics=cmp('physics/trajectory.npz',['camera_position_m','camera_orientation_wxyz'],'time_s'),
                        target=cmp('physical-target.npz',['measured_xyz'],'time_s'),
                        sequence=cmp('vision/frames.npz',['raw','enhanced'],'centers_s'))
    return p


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('files',nargs='+',type=Path);arg.add_argument('--out',required=True,type=Path);args=arg.parse_args()
    args.out.write_text(json.dumps(measure(args.files),indent=2)+'\n')
