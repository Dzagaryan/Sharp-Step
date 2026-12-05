from concurrent.futures import ProcessPoolExecutor
from itertools import product
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OPTICS=HERE.parent/'four-stage-rates-optics-v1'
sys.path.insert(0,str(OPTICS))
from run import StreamPredictor,Profile,project_refs,track,psnr
from pipeline import choose_ms,restore,rectify
from summary import interval

CONFIG={'fast':Profile(),'mid':Profile(50,50,50),'slow':Profile(10,20,10,20)}
KEYS=['full_db','crop8_db','epe','retention_pct','raw_db','raw_crop8_db','geom_db','geom_crop8_db']


def worker(rid):
    pred=StreamPredictor(rid);cv2.setNumThreads(1)
    with np.load(OPTICS/'acquisitions'/f'{rid}.npz') as z:d={k:z[k] for k in z}
    truth=project_refs(d)
    routes={};table=[]
    for name,p in CONFIG.items():
        cells={}
        for pre,post in product('AB',repeat=2):
            tag=pre+post
            rows=[];digest=hashlib.sha256();gray=[]
            for k,center in enumerate(d['time']):
                first,_=pred.predict(pre,center-1/30,center,p)
                expo=choose_ms(first);raw=d['raw'+str(expo)][k]
                second,_=pred.predict(post,center+(expo+8)/2000,center,p)
                geo,dx,dy=rectify(raw,second)
                rgb=restore(geo,dx,dy,expo);digest.update(rgb.tobytes())
                q=[*psnr(raw,d['sharp'][k]),*psnr(geo,d['sharp'][k]),*psnr(rgb,d['sharp'][k])]
                rows.append([int(d['frame_id'][k]),int(expo),*q])
                table.append(dict(route=rid,profile=name,pre=pre,post=post,frame=int(d['frame_id'][k]),exposure_ms=expo,
                                  raw_db=q[0],raw_crop8_db=q[1],geom_db=q[2],geom_crop8_db=q[3],full_db=q[4],crop8_db=q[5]))
                gray.append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
            w=[track(gray[s:s+12],gt) for s,gt in zip((0,12),truth,strict=True)]
            x=np.array(rows);n=sum(v['n'] for v in w)
            cell=dict(full_db=x[:,6].mean(),crop8_db=x[:,7].mean(),epe=None if not n else sum(z['epe_sum'] for z in w)/n,
                      retention_pct=None if not n else 100*sum(z['retained'] for z in w)/n,
                      raw_db=x[:,2].mean(),raw_crop8_db=x[:,3].mean(),geom_db=x[:,4].mean(),geom_crop8_db=x[:,5].mean(),
                      short_count=int((x[:,1]==8).sum()),n=n,windows=w,output_sha256=digest.hexdigest())
            if pre==post:
                suffix='200-200-200_d0_p0' if pre=='A' else f'{p.imu_hz}-{p.encoder_hz}-{p.contact_hz}_d{int(p.delay_ms)}_p0'
                main=json.loads((OPTICS/'scores'/str(rid)/f'{pre}_adaptive_{suffix}.json').read_text())
                assert cell['output_sha256']==main['output_sha256'] and w==[v['full'] for v in main['windows']]
                np.testing.assert_array_equal(np.asarray(main['frames'])[:,10:16],x[:,2:8])
            cells[tag]=dict(metrics=cell,expo=x[:,1].astype(int).tolist(),db=x[:,6].tolist(),crop=x[:,7].tolist())
        same=np.equal(cells['AA']['expo'],cells['BB']['expo'])
        for k in ['db','crop']:
            np.testing.assert_array_equal(np.asarray(cells['AA'][k])[same],np.asarray(cells['BA'][k])[same])
            np.testing.assert_array_equal(np.asarray(cells['BB'][k])[same],np.asarray(cells['AB'][k])[same])
        routes[name]=dict(cells={k:c['metrics'] for k,c in cells.items()},agree=int(same.sum()),a8_b20=sum(a==8 and b==20 for a,b in zip(cells['AA']['expo'],cells['BB']['expo'])),
                          a20_b8=sum(a==20 and b==8 for a,b in zip(cells['AA']['expo'],cells['BB']['expo'])))
    return rid,routes,table


def summarize(data):
    out={};fixed=json.loads((HERE.parent/'four-stage-short-control-v1/results.json').read_text())['rows']
    for name in CONFIG:
        records=[data[str(i)][name] for i in range(51,61)]
        grid={};effects={}
        dtypes=('pre_given_Apost','pre_given_Bpost','post_given_Apre','post_given_Bpre','pre_contribution','post_contribution',
                'total','interaction','hybrid_AB_minus_BB','hybrid_BA_minus_BB','photon8_minus_AB','photon20_minus_AB')
        for effect in dtypes:effects[effect]={}
        for cell in ['AA','AB','BA','BB']:
            grid[cell]={k:interval([r['cells'][cell][k] for r in records if r['cells'][cell][k] is not None]) for k in KEYS}
        for k in KEYS:
            use=[(i+51,r) for i,r in enumerate(records) if r['cells']['AA'][k] is not None]
            a,ab,ba,b=np.array([[row['cells'][c][k] for i,row in use] for c in ['AA','AB','BA','BB']])
            preA=ba-a;preB=b-ab;postA=ab-a;postB=b-ba
            pre=(preA+preB)/2;post=(postA+postB)/2
            np.testing.assert_allclose(pre+post,b-a,atol=1e-12)
            for j,v in enumerate([preA,preB,postA,postB,pre,post,b-a,preB-preA,ab-b,ba-b]):
                effects[dtypes[j]][k]=interval(v)
            altkey={'full_db':'full_db','crop8_db':'crop8_db','epe':'epe_px192','retention_pct':'retention_pct'}.get(k)
            if altkey:
                for ckey,arm in [('photon8_minus_AB','Photon8'),('photon20_minus_AB','Photon20')]:
                    effects[ckey][k]=interval(np.array([fixed[str(i)][arm][altkey] for i,r in use])-ab)
        gates={}
        for comp in ['hybrid_AB_minus_BB','hybrid_BA_minus_BB']:
            e=effects[comp]
            gates[comp]=dict(full=e['full_db']['lo']>=-.10,crop=e['crop8_db']['lo']>=-.1,epe=e['epe']['hi']<=.020,
                             retention=e['retention_pct']['lo']>=-3)
        parts={k:100*effects[k+'_contribution']['full_db']['mean']/effects['total']['full_db']['mean'] for k in ['pre','post']}
        out[name]=dict(cells=grid,contrasts=effects,shares_psnr_pct=parts,noninferiority=gates,
                       same_expo=sum(r['agree'] for r in records),a8_b20=sum(r['a8_b20'] for r in records),a20_b8=sum(r['a20_b8'] for r in records))
    return out


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        jobs=list(pool.map(worker,range(51,61)))
    data={str(i):g for i,g,t in jobs}
    frame_rows=[r for i,g,t in jobs for r in t]
    with (HERE/'frames.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(frame_rows[0]));w.writeheader();w.writerows(frame_rows)
    out=dict(routes=data,factorial=summarize(data))
    (HERE/'results.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
