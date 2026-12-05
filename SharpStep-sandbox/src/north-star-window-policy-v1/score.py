"""Near-track and photometric outcomes for ten predeclared optical outputs."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from window_schedule import absolute,POLICIES

HERE=Path(__file__).resolve().parent
STAND=HERE.parents[1]
sys.path[:0]=[str(STAND/'restoration'),str(STAND)]
from evaluate_feature_tracks import reference_tracks,score_track_endpoints
CACHE=HERE.parent/'north-star-window-optics-v1'/'cases'
HIST=HERE.parent/'north-star-preview-sharp-ceiling-v1'/'scores'
read=absolute.read
save=absolute.save
STARTS=(36,30)
FILTERS=('raw','photon')
cv2.setNumThreads(1)


def window(data,row,start):
    sl=slice(start-30,start-30+12)
    gs={k:data[k][sl] for k in ('sharp','raw2','raw8','photon2','photon8','archive')}
    gray={k:[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in seq] for k,seq in gs.items()}
    depth,origin,rot=(data[k][sl] for k in ('depth','position','rotation'))
    truth,count,_=reference_tracks(gray['sharp'][0],depth,origin,rot,max_depth=1.)
    signatures={}; sequences={'sharp':gray['sharp']}; psnr={}
    for typ in FILTERS:
        for ms in (2,8):
            error=(gs[typ+str(ms)].astype('f4')-gs['sharp'])**2
            for k,area in [('full',error),('crop',error[:,8:-8,8:-8])]:
                psnr[typ,ms,k]=10*np.log10(255**2/area.mean(axis=(1,2,3),dtype='f8'))
    for arm in POLICIES:
        durations=tuple(r['choices'][arm]['ms'] for r in row[sl])
        for typ in FILTERS:
            key=typ+''.join('s' if ms==2 else 'l' for ms in durations)
            if key not in sequences:
                sequences[key]=[gray[typ+str(ms)][i] for i,ms in enumerate(durations)]
            signatures[arm+'_'+typ]=(typ,durations,key)
    key='archived_motion'; sequences[key]=gray['archive']
    signatures['GS8_motion_photon']=('archived',(8,)*12,key)
    error=(gs['archive'].astype('f4')-gs['sharp'])**2
    for k,area in [('full',error),('crop',error[:,8:-8,8:-8])]:
        psnr['archived',8,k]=10*np.log10(255**2/area.mean(axis=(1,2,3),dtype='f8'))
    if truth.shape[1]:
        alive,eligible,errors=score_track_endpoints(sequences,truth,2.,2.)
        n=int(eligible.sum())
    else:
        n=0
    out={}
    for name,(typ,ms,key) in signatures.items():
        out[name]=dict(epe=float(np.mean(errors[key])) if n else None,
            retained=int(alive[key][-1,eligible].sum()) if n else 0,
            retention=float(alive[key][-1,eligible].mean()) if n else None,
            full=float(np.mean([psnr[typ,m,'full'][i] for i,m in enumerate(ms)])),
            crop=float(np.mean([psnr[typ,m,'crop'][i] for i,m in enumerate(ms)])),
            short_count=int(ms.count(2)))
    return dict(candidates=int(count),geometric=int(truth.shape[1]),eligible=n,arms=out)


def one(path):
    name=path.stem
    schedule=read(HERE/'schedules'/(name+'.json'))['rows']
    expected=read(HIST/(name+'.json'))['windows']
    with np.load(path) as f:
        data={k:f[k] for k in ('frame_id','center_s','raw2','raw8','photon2','photon8','sharp','depth','position','rotation')}
    source=HERE.parent/'north-star-preview-confirm-v1'/'cases'/name/'vision'/'photon-rgb.npz'
    with np.load(source) as f:
        data['archive']=f['enhanced_rgb'][30:48]
    np.testing.assert_array_equal(data['frame_id'],list(range(30,48)))
    np.testing.assert_allclose(data['center_s'],[r['center_s'] for r in schedule],rtol=0,atol=1e-10)
    windows={}
    for start in STARTS:
        stats=window(data,schedule,start);old=expected[str(start)];ref=old['support']['original']
        assert stats['eligible']==ref['eligible']
        for k in FILTERS:
            obs=stats['arms']['F8_raw' if k=='raw' else 'GS8_motion_photon']; exp=ref['methods'][k]
            assert obs['retained']==exp['retained']
            if stats['eligible']:
                assert abs(obs['epe']-exp['epe_px192'])<1e-7,(name,k,obs['epe'],exp['epe_px192'])
            for c,kc in [('full','full'),('crop','crop8')]:
                assert abs(obs[c]-old['photo'][k][kc]['frame_mean_db'])<1e-8
        windows[str(start)]=stats
    return dict(case=name,windows=windows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');args=p.parse_args()
    (HERE/'scores').mkdir(exist_ok=True)
    source=CACHE/(args.case+'.npz')
    result=one(source)
    save(HERE/'scores'/(args.case+'.json'),result)
