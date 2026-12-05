"""Secondary, common-landmark evaluation of all four recorded closed-loop arms."""
import argparse,json,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import cv2
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;NATIVE=R/'north-star-dense-point-native-confirm-v1'
spec=spec_from_file_location('frozen_near_evaluation',R/'north-star-ready-point-near-optics-v1/measure.py')
base=module_from_spec(spec);spec.loader.exec_module(base);base.NATIVE=NATIVE
ARMS=['ready-old_lk','ready-old_affine','ready-new_lk','ready-new_affine']
def write(path,d):path.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
def one(route,out):
    geo={};ids={}
    for arm in ARMS:geo[arm],ids[arm]=base.load(route,arm)
    windows=[]
    for start in (0,12,24,36,48):
        xyz,tags=base.optics.landmarks(geo[ARMS[0]],start)
        window=dict(first=start,world_xyz=xyz.tolist(),surface=tags.tolist(),paths={})
        common=np.ones(len(xyz),bool)
        for arm in ARMS:
            g=geo[arm]
            reference=base.optics.track({**g,'gray':{'sharp':g['gray']['sharp']}},start,xyz,tags)
            common&=reference['eligible']
            truth=base.projection(g,start,xyz);received=all(i in ids[arm] for i in range(start,start+12))
            results={k:base.measure_tracker(g['gray']['post'][start:start+12],truth,reference['visible'],affine=k=='affine') for k in ('lk','affine')}
            window['paths'][arm]=dict(all_receipts=received,visible=reference['visible'].tolist(),eligible=reference['eligible'].tolist(),
                                    lost_geometry=reference['lost'],streams={'post':results})
        window['common']=common.tolist();windows.append(window)
    output=dict(route=route,windows=windows,receipts=ids,
        photo={a:{'post':{k:v[:60] for k,v in g['photo']['post'].items()}} for a,g in geo.items()},image_hashes={a:g['hash'] for a,g in geo.items()})
    write(out/(route+'.json'),output)
def lane(arg):
    rs,cpu,out=arg;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    for r in rs:one(r,out)
def main(out,masks):
    design=json.loads((NATIVE/'design.json').read_text());routes=[c['clip_id'] for c in design['clips']]
    assert len(routes)==6 and set(ARMS)==set(design['arms']) and len(design['assignments'])==24
    assert all((NATIVE/'cases'/(r+'-'+a)/'finished.txt').exists() for r,a in design['assignments'])
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as e:list(e.map(lane,[(routes[i::3],cpu,out) for i,cpu in enumerate(masks)]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='23,25,27');a=p.parse_args();main(a.out,list(map(int,a.cpus.split(','))))
