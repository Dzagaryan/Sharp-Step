"""Exhaustive route-grouped coverage of unchanged sharp-reference near LK support."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
STAND=RUNS.parent
sys.path[:0]=[str(STAND/'restoration'),str(STAND/'control_gs'),str(STAND),str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS/'north-star-wall-clock-v1')]
from render import Renderer,to_uint8
from gather_launcher import load
from scene_v2 import textures
from evaluate_feature_tracks import reference_tracks,follow_tracks

cv2.setNumThreads(1)
CORP=RUNS/'go2-gs-corpus-v1'
PREV=RUNS/'north-star-window-train-v1'


def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def measure(gray,depth,p,r,idx):
    clip=list(gray[idx]);d=depth[idx]
    tracks,detected,_=reference_tracks(clip[0],d,p[idx],r[idx],max_depth=1.)
    visible=tracks.shape[1]
    eligible=int(follow_tracks(clip,tracks,2.)[0][-1].sum()) if visible else 0
    return dict(initial=int(detected),geometric=int(visible),eligible=eligible)


def one(spec,previous,expected):
    key=spec['clip'];folder=CORP/'frames'/(key+'.npz');motion=CORP/'motion'/(key+'.npz')
    with np.load(folder) as a:
        ids,ts=a['frame_id'],a['reference_s']
        depth=a['depth_z_m'];solid=a['object_id'];old=a['target']
        start=a['exposure_20ms_start_s'];end=a['exposure_20ms_end_s'];valid=a['depth_valid']
        assert valid.all() and np.isfinite(depth).all() and np.all(depth>0)
        bytes_used=sum(x.nbytes for x in (ids,ts,depth,solid,old,start,end,valid))
        del valid
    with np.load(motion) as a:
        timeline=a['time_s'];ref=a['reference_s']
        assert timeline[0]<=np.min(start) and np.max(end)<=timeline[-1]
        np.testing.assert_array_equal(ref,ts)
    np.testing.assert_array_equal(ids,np.arange(150));np.testing.assert_allclose(ts,(ids+.5)/30,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(start,ts-.010,atol=1e-9,rtol=0);np.testing.assert_allclose(end,ts+.010,atol=1e-9,rtol=0)
    view=Renderer(motion,spec['scene_seed'],True);view.call=load()
    assert view.scene==read(CORP/'scenes'/(key+'.json'))
    p,r=view.poses(ts);original=view.atlas;neutral=textures(spec['scene_seed'])
    orig_gray=[];neut_gray=[];neutral_hash=[]
    for j in range(150):
        view.atlas=original;view.paint(p[j],r[j]);ref=to_uint8(view.linear.astype('f8'))
        np.testing.assert_array_equal(ref,old[j]);np.testing.assert_array_equal(view.depth,depth[j])
        np.testing.assert_array_equal(view.ids,solid[j])
        orig_gray.append(cv2.cvtColor(old[j],cv2.COLOR_RGB2GRAY))
        view.atlas=neutral;view.paint(p[j],r[j]);grayref=to_uint8(view.linear.astype('f8'))
        np.testing.assert_array_equal(view.depth,depth[j]);np.testing.assert_array_equal(view.ids,solid[j])
        neutral_hash.append(sha(grayref));neut_gray.append(cv2.cvtColor(grayref,cv2.COLOR_RGB2GRAY))
    del solid,old
    gg=dict(original=np.stack(orig_gray),neutral=np.stack(neut_gray))
    del orig_gray,neut_gray
    with np.load(PREV/'cases'/(key+'.npz')) as z:
        overlap=z['frame_id'];np.testing.assert_array_equal(overlap,previous['frame_id'])
        np.testing.assert_array_equal(depth[overlap],z['depth'])
        np.testing.assert_array_equal(p[overlap],z['position']);np.testing.assert_array_equal(r[overlap],z['rotation'])
        for j,oldframe in zip(overlap,z['sharp'],strict=True):
            assert sha(oldframe)==neutral_hash[j]
    output=[]
    near=(depth[:,9:-9,9:-9]<=1.).mean(axis=(1,2))
    def row(i):
        idx=slice(i,i+12)
        return dict(start=int(i),end=int(i+11),near_fraction_first=float(near[i]),near_fraction_mean=float(near[idx].mean()),
                    **{a:measure(g,depth,p,r,idx) for a,g in gg.items()})
    for w in spec['windows']:output.append(row(w['start']))
    original_pick=row(int(overlap[0]))
    assert original_pick['neutral']==dict(initial=expected['near_sharp_detected'],geometric=expected['near_geometrically_visible'],eligible=expected['near_sharp_eligible']),(key,original_pick,expected)
    result=dict(clip=key,seed=spec['seed'],profile=spec['profile'],surface=spec['surface'],windows=output,previous=original_pick,
        tail_near_fraction=[float(v) for v in near[144:]],tail_start_s=float(start[144]),tail_end_s=float(end[-1]),
        archive_arrays_uncompressed_bytes=int(bytes_used),source_frame_npz_bytes=folder.stat().st_size,
        cumulative_worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        valid_and_sharp_centers=150,verified_centers_previous=12)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('shard',type=int,choices=(0,1));args=parser.parse_args()
    (HERE/'cases').mkdir(exist_ok=True)
    design=read(HERE/'schedule.json')['cases']
    previous={r['clip']:r for r in read(PREV/'design.json')['cases']};audit={r['clip']:r for r in read(PREV/'audit.json')['cases']}
    for spec in design[args.shard::2]:
        k=spec['clip'];save(HERE/'cases'/(k+'.json'),one(spec,previous[k],audit[k]))
