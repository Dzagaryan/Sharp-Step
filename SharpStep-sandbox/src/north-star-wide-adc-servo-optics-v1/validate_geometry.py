"""Verify reconstructed anchors lie on registered stationary surfaces and denominators close."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def validate(files):
    read=lambda p:json.loads(p.read_text())
    scene=read(HERE.parent/'north-star-collider-scene-dev-v1/design.json')['scene']
    bounds={s['id']:(np.array(s['min_m']),np.array(s['max_m'])) for s in scene['objects'] if s['id']!=3}
    runs={}
    for p in files:
        d=read(p)
        assert [w['first'] for w in d['windows']]==list(range(0,72,12))
        assert len({v['target'] for v in d['hashes'].values()})==1
        assert all(v['raw']!=v['post'] for v in d['hashes'].values())
        worst=0.;npoints=0
        for w in d['windows']:
            n=w['initial']
            pts=np.asarray(w['world_xyz']).reshape(-1,3);tags=np.asarray(w['ids'])
            assert w['dynamic_anchors']==0 and n==len(pts)==len(tags)
            for oid in set(tags):
                assert oid in {1,2,4,5,6}
                xyz=pts[tags==oid]
                if oid==1:
                    dist=abs(xyz[:,2]-scene['bounds_min_m'][2])
                else:
                    lo,hi=bounds.get(oid,(np.array(scene['bounds_min_m']),np.array(scene['bounds_max_m'])))
                    outside=np.maximum(np.maximum(lo-xyz,xyz-hi),0).max(axis=1)
                    face=np.minimum(abs(xyz-lo),abs(xyz-hi)).min(axis=1)
                    dist=np.maximum(outside,face)
                worst=max(worst,float(dist.max(initial=0)))
                assert np.max(dist,initial=0)<2e-5, (p,oid,np.max(dist))
            visible=eligible=np.ones(n,dtype=bool)
            for arm,a in w['arms'].items():
                v=np.asarray(a['visible_mask'],bool);e=np.asarray(a['sharp_track_mask'],bool)
                assert len(v)==len(e)==n and (v>=e).all()
                assert sum(a['geometry_loss'].values())==n-a['geometric']
                visible=visible&v;eligible=eligible&e
            assert visible.sum()==w['common_visible'] and eligible.sum()==w['common_sharp']
            npoints+=n
        runs[p.name]={'backprojected_static_points':npoints,'max_surface_discrepancy_m':worst}
    return runs


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('files',nargs='+',type=Path);parser.add_argument('--out',type=Path);s=parser.parse_args()
    v=json.dumps(validate(s.files),indent=2)+'\n'
    if s.out:s.out.write_text(v)
    else:print(v,end='')
