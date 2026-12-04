"""Continuous-segment check for optical-center entry into visual objects."""
import argparse
import json
from pathlib import Path
import numpy as np


def intersect_segments(poses, lower, upper):
    origin,step=poses[:-1],np.diff(poses,axis=0)
    moved=np.abs(step)>1.e-14
    denominator=np.where(moved,step,1.)
    first,second=(lower-origin)/denominator,(upper-origin)/denominator
    enter=np.where(moved,np.minimum(first,second),-np.inf).max(axis=1)
    leave=np.where(moved,np.maximum(first,second),np.inf).min(axis=1)
    parallel_outside=np.any((~moved)&((origin<lower)|(origin>upper)),axis=1)
    return (~parallel_outside)&(np.maximum(0.,enter)<=np.minimum(1.,leave))


def audit(root, margin):
    results={}
    for entry in json.loads((root/'design.json').read_text())['clips']:
        key=entry['clip_id']
        scene=json.loads((root/'scenes'/f'{key}.json').read_text())
        with np.load(root/'motion'/f'{key}.npz') as data:
            time=data['time_s']
            xyz=(data['camera_position_m'].astype(float)-scene['world_origin_m'])@scene['scene_to_world_R']
        violations=[]
        for obj in scene['objects']:
            hit=intersect_segments(xyz,np.array(obj['min_m'])-margin,np.array(obj['max_m'])+margin)
            if hit.any():
                slots=np.flatnonzero(hit)
                violations.append({'object_id':obj['id'],'intersecting_segments':len(slots),
                                   'time_span_s':[float(time[slots[0]]),float(time[slots[-1]+1])]})
        results[key]=violations
    return {'criterion':'Every continuous piecewise-linear segment of the native optical-center path avoids each visual object AABB expanded on every coordinate by 1 cm.',
            'scope':'Supplementary deterministic QA added after first optical QA detected camera-object intersections. Covers the optical center, not the robot body.',
            'passed':len(results)==60 and not any(results.values()),'axis_clearance_m':margin,'by_clip':results}


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('root',type=Path)
    cmd.add_argument('--output',type=Path,required=True)
    args=cmd.parse_args()
    result=audit(args.root,.01)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS' if result['passed'] else 'FAIL',[k for k,v in result['by_clip'].items() if v])
    raise SystemExit(0 if result['passed'] else 1)
