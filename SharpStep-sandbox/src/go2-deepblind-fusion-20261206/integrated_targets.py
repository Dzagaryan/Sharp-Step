"""Build noiseless scalar-in-time radiometry targets on training families only; data are supervision sidecars."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch

from choice_cache import ROOT as BANK
from crossed_exposures import SOURCE, setup, reference, clearance
from data import noisy, read
from photometric_integral import EPS
from photometric_oracle import DEST as ORACLE
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

ROOT=HERE/'integrated-radiometry'


def build(task):
    route, roster=task
    cv2.setNumThreads(1)
    sub=ROOT/'train'/route['key']
    if (sub/'frames.csv').exists():
        return
    sub.mkdir(parents=True,exist_ok=True)
    view_pose,times,_,_,view=setup(route)
    raw,sharp=reference(route)
    dest=np.lib.format.open_memmap(sub/'log.partial.npy',mode='w+',dtype='f4',shape=(len(roster),216,384,3))
    records=[]
    for n,r in enumerate(roster):
        j=int(r['frame'])
        inst,_=clearance.imaging.render.quadrature(np.array([times[j]]),20,48)
        mean=clearance.imaging.kernel(view,*view_pose(inst[0]))
        np.testing.assert_array_equal(noisy(mean,route['scene'],j),raw[j])
        dest[n]=np.log(mean+EPS)-np.log(sharp[j].astype('f4')/255+EPS)
        records.append(dict(family=route['family'],route=route['key'],frame=j,ordinal=n))
    dest.flush()
    del dest
    (sub/'log.partial.npy').replace(sub/'log.npy')
    write_rows(sub/'frames.csv',records)
    print(route['key'],len(records),'training targets',flush=True)


def prepare():
    data=rows(BANK/'cache/train/frames.csv')
    valid=rows(BANK/'cache/validation/frames.csv')
    if len(data)!=2376 or {r['family'] for r in data}&{r['family'] for r in valid}:
        raise ValueError('Invalid supervision roster')
    specs={r['key']:r for r in read(SOURCE/'routes.json')}
    groups={}
    for r in data:
        groups.setdefault(r['route'],[]).append(r)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(specs[k],v) for k,v in sorted(groups.items())]))
    paths=sorted((ROOT/'train').glob('*/frames.csv'))
    replayed=[r for p in paths for r in rows(p)]
    keys=lambda rec:{(r['family'],r['route'],r['frame']) for r in rec}
    if keys(replayed)!=keys(data) or len(replayed)!=len(data):
        raise ValueError('Incomplete training targets')
    save_json(ROOT/'targets.json',dict(frames=len(replayed),families=len({r['family'] for r in data}),
              routes=len(paths),train_images_replayed=len(replayed),files={str(p.relative_to(ROOT)):digest(p.with_name('log.npy')) for p in paths}))


class Targets:
    def __init__(self,group):
        self.group=group
        self.maps={}
        self.ordinal={}
        self.train=group.split=='train'
        for i,j in group.keys:
            if i in self.maps:
                continue
            path=(ROOT/'train' if self.train else ORACLE/'maps')/group.data.routes[i].r['key']
            self.maps[i]=np.load(path/('log.npy' if self.train else 'ratio.npy'),mmap_mode='r')
            self.ordinal[i]={int(r['frame']):int(r['ordinal']) for r in rows(path/'frames.csv')}

    def batch(self,picks,side=None):
        out=[]
        for i,j,x,y in picks:
            key=self.ordinal[i][self.group.data.routes[i].r['ids'][j]]
            row=self.maps[i][key] if self.train else self.maps[i][key,1]
            crop=row[y:y+side if side else None,x:x+side if side else None]
            out.append(crop if self.train else -np.log(crop))
        return torch.as_tensor(np.asarray(out),device='cuda').permute(0,3,1,2)
