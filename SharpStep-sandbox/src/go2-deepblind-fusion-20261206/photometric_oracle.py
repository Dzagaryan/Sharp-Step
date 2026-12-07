"""Privileged radiometry replacement at fixed weights, on validation only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch

from choice_train import Samples
from choice_cohorts import mapping
from convergence_validation import compare
from crossed_exposures import SOURCE, setup, reference, clearance
from data import noisy, read
from exposure_targets import ROOT as ENDPOINTS
from photometric_study import ROOT, SEED, PROGRAMS
from photometric_integral import EPS, PhotometricIntegral, relative_mean
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST=ROOT/'privileged-radiometry'


def build_route(task):
    route, roster=task
    cv2.setNumThreads(1)
    sub=DEST/'maps'/route['key']
    if (sub/'frames.csv').is_file():
        return
    sub.mkdir(parents=True,exist_ok=True)
    old=ENDPOINTS/'validation'/route['key']
    truth_pair=np.load(old/'sides.npy',mmap_mode='r')
    pose,times,centres,rots,view=setup(route)
    raw,truth=reference(route)
    arr=np.lib.format.open_memmap(sub/'ratio.partial.npy',mode='w+',dtype='f4',shape=(len(roster),2,216,384,3))
    records=[]
    for n,r in enumerate(roster):
        j=int(r['frame'])
        view.paint(centres[j],rots[j])
        target=clearance.imaging.render.to_uint8(view.linear)
        np.testing.assert_array_equal(target,truth[j])
        v=target.astype('f4')/255
        first,last=truth_pair[int(r['ordinal'])].astype('f4')/255
        offset=(.5-.5/48)*.020/2
        t=np.asarray(times)[j]
        mid_sum=np.zeros_like(v)
        pp,rr=pose(t+np.asarray([-offset,offset]))
        for pi,ri in zip(pp,rr,strict=True):
            view.paint(pi,ri)
            mid_sum+=clearance.imaging.render.to_uint8(view.linear).astype('f4')/255
        mean5=(first+last+2*v+4*mid_sum)/12
        inst,_=clearance.imaging.render.quadrature(np.array([t]),20,48)
        mean48=clearance.imaging.kernel(view,*pose(inst[0]))
        np.testing.assert_array_equal(noisy(mean48,route['scene'],j),raw[j])
        arr[n,0]=(v+EPS)/(mean5+EPS)
        arr[n,1]=(v+EPS)/(mean48+EPS)
        records.append(dict(route=route['key'],family=route['family'],frame=j,ordinal=n))
    arr.flush()
    del arr
    (sub/'ratio.partial.npy').replace(sub/'ratio.npy')
    write_rows(sub/'frames.csv',records)
    print(route['key'],len(records),'rendered and replayed',flush=True)


def prepare():
    groups={}
    for r in rows(ENDPOINTS/'validation/frames.csv'):
        groups.setdefault(r['route'],[]).append(r)
    specs={r['key']:r for r in read(SOURCE/'routes.json')}
    if sum(map(len,groups.values()))!=1155:
        raise ValueError('Wrong validation roster')
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build_route,[(specs[k],v) for k,v in sorted(groups.items())]))


@torch.inference_mode()
def measure():
    configure()
    data=Samples('validation')
    refs={}
    banks={}
    lookup={}
    for i,j in data.keys:
        if i not in banks:
            sub=DEST/'maps'/data.data.routes[i].r['key']
            banks[i]=np.load(sub/'ratio.npy',mmap_mode='r')
            lookup[i]={int(r['frame']):int(r['ordinal']) for r in rows(sub/'frames.csv')}
    for program in PROGRAMS:
        path=DEST/(program+'.csv')
        if not path.exists():
            model=PhotometricIntegral().cuda().eval()
            model.load_state_dict(torch.load(ROOT/'fits'/f'{program}-full-{SEED}'/'best.pt',map_location='cuda',weights_only=True))
            saved=mapping([r for r in rows(ROOT/'scores'/program/'full.csv') if r['condition']=='native'],'mse')
            gate=[]
            def record_gate(module,args,output):
                gate.append(output[:,12:].tanh())
            handle=model.estimate.register_forward_hook(record_gate)
            table=[]
            for pos in range(0,len(data.keys),3):
                keys=data.keys[pos:pos+3]
                packet,anchor,target=data.batch([(*key,0,0) for key in keys],'full')
                sample=[banks[i][lookup[i][data.data.routes[i].r['ids'][j]]] for i,j in keys]
                maps=torch.as_tensor(np.stack(sample),device=target.device).permute(0,1,4,2,3)
                original,log=model.restore(packet,anchor)
                weight=gate.pop()
                candidates=[(packet[0]+EPS)/relative_mean(log)-EPS,*[(packet[0]+EPS)*m-EPS for m in maps.unbind(1)]]
                block=data.metadata(keys)
                def score(tag,out):
                    mse=(out.clamp(0,1).mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
                    for r,m in zip(block,mse,strict=True):
                        r[tag]=m
                score('native',original)
                score('anchor',anchor)
                for tag,cs in zip(('predicted','true5','true48'),candidates,strict=True):
                    score(tag+'_gate',anchor+weight*(cs-anchor))
                    score(tag+'_alone',cs)
                for r in block:
                    origin=saved[r['family'],r['route'],str(r['frame'])]
                    np.testing.assert_allclose([r['native'],r['predicted_gate']],origin,atol=1.e-8,rtol=0)
                table.extend(block)
            handle.remove()
            write_rows(path,table)
        refs[program]=rows(path)
    output=[]
    for model,table in refs.items():
        for old,new in [('native','true5_gate'),('native','true48_gate'),('true5_gate','true48_gate'),
                        ('predicted_alone','true5_alone'),('true5_alone','true48_alone'),
                        ('true48_gate','true48_alone'),('anchor','true48_alone')]:
            output.append(dict(program=model,before=old,after=new,**compare(mapping(table,old),mapping(table,new))))
    write_rows(DEST/'gains.csv',output)


def main():
    files=(HERE/'photometric_oracle.py',ROOT/'radiometry/sources.json',ENDPOINTS/'targets-registration.json',
           DEST/'protocol.txt',HERE/'crossed_exposures.py')
    registered={str(f.relative_to(HERE)):digest(f) for f in files}
    existing=DEST/'registration.json'
    if existing.exists() and read(existing)!=registered:
        raise ValueError('Privileged radiometry protocol changed')
    save_json(existing,registered)
    prepare()
    measure()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
