"""Measure geometry and restored RGB when the same shutter path is traversed in reverse."""
from collections import defaultdict
import cv2
import numpy as np
import torch

from calibrated_motion import DevelopmentInputs, OpticalFusion, SEED
from convergence_validation import compare
from data import baseline, read
from optical_groups import reblur
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, FLAGS, predictor, motion_maps, save_json, write_rows

ROOT=HERE/'path-direction'
ARMS=('path','full')
SOURCES=('sensors','commands')


def geometry(route):
    truth=2*baseline.projected_pixels(route.truth,1.)
    maps={}
    err={}
    for source,flag in zip(SOURCES,('off','on'),strict=True):
        pose=predictor('feature',route.fold)(route.s,route.c,route.g,FLAGS[flag])
        projected=2*baseline.projected_pixels(pose,1.)
        ordered=((projected-truth)**2).sum(-1).mean((1,2))
        reverse=((projected[:,::-1]-truth)**2).sum(-1).mean((1,2))
        err[source]={'ordered':ordered,'either':np.minimum(ordered,reverse),'reverse_better':reverse<ordered}
        rotation=pose.copy()
        rotation[:,:,:3]=0
        maps[source]=np.stack((motion_maps(pose,False),motion_maps(rotation,False)),axis=1)
    return maps,err


@torch.inference_mode()
def measure(data):
    cv2.setNumThreads(1)
    models={}
    refs={}
    for arm in ARMS:
        model=OpticalFusion('usr').cuda().eval()
        model.load_state_dict(torch.load(HERE/'calibration/fits'/f'usr-{arm}-{SEED}'/'best.pt',weights_only=True))
        models[arm]=model
        refs[arm]={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(HERE/'calibration/maneuver-validation'/('calibration-usr-'+arm+'.csv'))}
    by_route=defaultdict(list)
    for i,j in data.new_hard:
        by_route[i].append(j)
    for i,js in by_route.items():
        route=data.routes[i]
        dest=ROOT/'frames'/(route.r['key']+'.csv')
        if dest.exists():
            continue
        maps,errors=geometry(route)
        np.testing.assert_array_equal(maps['sensors'][:,0],data.paths[i])
        np.testing.assert_array_equal(maps['sensors'][:,1],data.rotation[i])
        records=[]
        for start in range(0,len(js),4):
            chunk=js[start:start+4]
            batch=[dict(family=route.r['family'],route=route.r['key'],frame=route.r['ids'][j]) for j in chunk]
            for k,j in enumerate(chunk):
                for source in SOURCES:
                    for key,v in errors[source].items():
                        batch[k][source+'_'+key]=float(v[j])
                    img=route.x[j].astype('f4')
                    nodes=maps[source][j,0,::2]
                    diff=np.max(np.abs(reblur(img,nodes)-reblur(img,nodes[::-1])))
                    if diff>0.0001:
                        raise ValueError(('Shutter integration is not symmetric',route.r['key'],j,diff))
                    batch[k][source+'_forward_max_abs']=float(diff)
            for arm,model in models.items():
                pack,target=data.batch([(i,j,0,0) for j in chunk],arm)
                truth=target.mul(255).round()
                for source in SOURCES:
                    path=torch.as_tensor(maps[source][chunk],device=truth.device)
                    rgb,xy,_,s,c=pack
                    native=model(rgb,xy,path,s,c)
                    reverse=model(rgb,xy,path.flip(2),s,c)
                    images={'native':native,'reverse':reverse,'mean':(native+reverse)*.5}
                    for tag,image in images.items():
                        mse=(image.clamp(0,1).mul(255).round()-truth).square().mean((1,2,3)).tolist()
                        for r,e in zip(batch,mse,strict=True):
                            if source=='sensors' and tag=='native':
                                delta=abs(e-refs[arm][r['route'],r['frame']])
                                if delta>.005:
                                    raise ValueError(('Native RGB did not replay',arm,r['route'],r['frame'],delta))
                                r[arm+'_archived_mse_delta']=delta
                            r[arm+'_'+source+'_'+tag]=e
            records.extend(batch)
        write_rows(dest,records)
        print(route.r['key'],len(records),flush=True)


def summarize():
    rec=[r for p in sorted((ROOT/'frames').glob('*.csv')) for r in rows(p)]
    key=lambda r:(r['family'],r['route'],r['frame'])
    roster={key(r) for r in rows(HERE/'sharp-hypotheses/cache/validation/frames.csv')}
    if {key(r) for r in rec}!=roster or len(rec)!=1155:
        raise ValueError('Validation population differs')
    labels={key(r):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    result=[]
    for group in ('strong','cmd_response','cmd_near_contact','return_path'):
        selected=[r for r in rec if int(labels[key(r)][group])]
        def add(kind,arm,b,a):
            effect=compare({key(r):float(r[b]) for r in selected},{key(r):float(r[a]) for r in selected})
            if effect['families']<2:
                effect['low']=effect['high']=''
            result.append(dict(group=group,quantity=kind,arm=arm,before=b,after=a,routes=len({r['route'] for r in selected}),**effect))
        for mode in ('ordered','either'):
            add('ray_squared_pixels','predictor','sensors_'+mode,'commands_'+mode)
        for arm in ARMS:
            for src in SOURCES:
                base=arm+'_'+src+'_'
                for mode in ('reverse','mean'):
                    add('restored_rgb8_mse',arm,base+'native',base+mode)
            add('restored_rgb8_mse',arm,arm+'_sensors_native',arm+'_commands_native')
    write_rows(ROOT/'effects.csv',result)
    save_json(ROOT/'coverage.json',dict(frames=len(rec),families=len({r['family'] for r in rec}),
              reverse_is_closer={s:sum(float(r[s+'_reverse_better'])>0 for r in rec) for s in SOURCES},
              max_forward_difference=max(float(r[s+'_forward_max_abs']) for s in SOURCES for r in rec),
              max_archived_rgb_mse_difference=max(float(r[a+'_archived_mse_delta']) for a in ARMS for r in rec)))


def main():
    configure()
    deps=[ROOT/'protocol.txt',HERE/'path_direction.py',HERE/'optical_groups.py',HERE/'development_inputs.py',
          HERE/'groups/maneuvers-development.csv',HERE/'sharp-hypotheses/cache/validation/frames.csv']
    deps += [HERE/'calibration/fits'/f'usr-{a}-{SEED}'/'best.pt' for a in ARMS]
    design={str(p.relative_to(HERE)):digest(p) for p in deps}
    dest=ROOT/'design.json'
    if dest.exists() and read(dest)!=design:
        raise ValueError('Path-order study design changed')
    if not dest.exists():
        save_json(dest,design)
    measure(DevelopmentInputs('development_validation'))
    summarize()


if __name__=='__main__':
    main()
