"""Match native archive clocks, then vary only the regular delivery cadence of the IMU."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
CONF=RUNS/'north-star-preview-confirm-v1'
OPTICS=RUNS/'north-star-window-optics-v1'/'cases'
POL=RUNS/'north-star-window-policy-v1'
sys.path.insert(0,str(CONF))
import score_mechanism as m
sys.path.insert(0,str(RUNS/'north-star-command-live-dev-v1'))
from heads import IssuedHead, WEIGHTS
sys.path.insert(0,str(POL))
from window_schedule import absolute, THRESHOLD
from make_schedules import verify_records
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
cv2.setNumThreads(1)
RATES=(10,50,200)
ARMS=('S','P','B','BP')
FRAMES=range(36,48)
BT=m.read(RUNS/'north-star-window-command-live-v1'/'thresholds.json')['heads']['B']['threshold']


def read(p):
    return json.loads(p.read_text())


def one(folder, weights, bweights):
    d=m.take(folder)
    receipts=verify_records(folder,[d[k] for k in ('time_s','imu','joints','contacts_n','foot_position_b_m')])
    packet=d['packet'];k0=d['time_s']
    by_rate={}; arrivals=d['body_command_available_s']; commands=d['body_command_m_s_rad_s']
    truth=m.projected(m.gold(d,8)[36]); old=read(POL/'schedules'/(folder.name+'.json'))['rows']
    for rate in RATES:
        sensor=m.ServoMotion()
        chead=IssuedHead('B',bweights)
        j=0;k=int(np.flatnonzero(arrivals>=-1.e-9)[0]); rows=[]
        for fid in FRAMES:
            center=m.C[fid]; lock=m.LOCK[fid]
            while j<len(k0) and k0[j]<=lock+1.e-10:
                tm=k0[j]
                assert abs(tm-j/200.) < 1.e-8
                if j%(200//rate)==0:
                    sensor.channels['imu'].add(tm,d['imu'][j])
                if j%4==0:
                    sensor.channels['joint'].add(tm,d['joints'][j])
                if j%2==0:
                    sensor.channels['stance'].add(tm,d['contacts_n'][j])
                j+=1
            while k<len(arrivals) and arrivals[k] < lock-1.e-10:
                chead.channels['cmd'].add(arrivals[k],commands[k]);k+=1
            sp=sensor.predict(center,lock,'S_joint')
            bp=chead.predict(center,lock)
            assert sensor.last_valid and chead.last_valid
            imu,age=sensor.channels['imu'].get(lock,[0.])
            expected=np.flatnonzero((np.arange(len(k0))%(200//rate)==0)&(k0+.02<=lock+1.e-12))[-1]
            np.testing.assert_array_equal(imu[0],d['imu'][expected]);assert abs(age[0]-(lock-k0[expected]))<1.e-8
            sshort=absolute.proxy(sp)>=THRESHOLD; bshort=absolute.proxy(bp)>=BT
            active=(packet['arrived_s']<=lock and packet['starts_s']<=center<packet['end_s'] and packet['yaw_rad_s']!=0.)
            ms=dict(zip(ARMS,[2 if flag else 8 for flag in (sshort,sshort or active,bshort,bshort or active)], strict=True))
            if rate==10:
                orig=old[fid-30]
                assert orig['frame_id']==fid
                assert ms['S']==orig['choices']['S']['ms'] and ms['P']==orig['choices']['C_active']['ms']
                assert abs(orig['choices']['S']['score_px']-absolute.proxy(sp))<1.e-8
            row=dict(fid=fid,center=center,cutoff=lock,imu_measure_s=k0[expected],imu_age_ms=1000*age[0],
                     imu_received_s=k0[expected]+.020,cmd_prefix_last_s=chead.channels['cmd'].measured[-1],
                     short_ms=ms)
            if fid==36:
                select=(arrivals>=-1e-9)&(arrivals<lock-1e-10)
                zero=m.correction(center,lock,arrivals[select],commands[select,2],weights,None)
                corr=m.correction(center,lock,arrivals[select],commands[select,2],weights,packet)
                assert np.all(zero==0.)
                errors={}
                for arm,pose in zip(ARMS,(sp,sp+corr,bp+zero,bp+corr),strict=True):
                    path=np.stack([np.interp(np.linspace(-.004,.004,5),m.OFFSETS,c) for c in pose.T],axis=1)
                    errors[arm]=float(np.mean(np.sum((m.projected(path)-truth)**2,axis=-1)))
                row['hero_mse']=errors
            rows.append(row)
        by_rate[rate]=rows
    external=read(POL/'scores'/(folder.name+'.json'))['windows']['36']
    with np.load(OPTICS/(folder.name+'.npz')) as archive:
        sl=slice(6,18)
        np.testing.assert_array_equal(archive['frame_id'][sl],list(FRAMES))
        sharp=archive['sharp'][sl];images={ms:archive['photon'+str(ms)][sl] for ms in (2,8)}
        gray={ms:grayscale(img) for ms,img in images.items()}; still=grayscale(sharp)
        refs,_,_=reference_tracks(still[0],archive['depth'][sl],archive['position'][sl],archive['rotation'][sl],max_depth=1.)
    psn={}
    for ms,img in images.items():
        err=(img.astype('f4')-sharp)**2
        psn[ms]=[10*np.log10(255.**2/region.mean(axis=(1,2,3),dtype='f8')) for region in (err,err[:,8:-8,8:-8])]
    schedules={}; named={'sharp':still}
    for rate,records in by_rate.items():
        for arm in ARMS:
            seq=tuple(row['short_ms'][arm] for row in records);schedules[rate,arm]=seq
            if seq not in named:named[seq]=[gray[ms][i] for i,ms in enumerate(seq)]
    flags,eligible,errs=score_track_endpoints(named,refs,2.,2.)
    n=int(sum(eligible));assert n==external['eligible'] and n>0
    result={}
    for rate,rows in by_rate.items():
        measures={}
        for arm in ARMS:
            seq=schedules[rate,arm]
            photo=[float(np.mean([psn[ms][field][i] for i,ms in enumerate(seq)])) for field in range(2)]
            measures[arm]=dict(epe=float(np.mean(errs[seq])),keep=float(flags[seq][-1,eligible].mean()),short=seq.count(2)/12,
                               full=photo[0],crop=photo[1],hero_mse=rows[0]['hero_mse'][arm])
            if rate==10 and arm in ('S','P'):
                archived=external['arms'][('S' if arm=='S' else 'C_active')+'_photon']
                np.testing.assert_allclose([measures[arm][k] for k in ('epe','keep','full','crop')],
                                           [archived[k] for k in ('epe','retention','full','crop')],rtol=0,atol=1e-8)
        result[rate]=dict(measure=measures,rows=rows,eligible=n,verified_native_packets=len(receipts))
    for arm in ('B','BP'):
        assert result[10]['measure'][arm]==result[50]['measure'][arm]==result[200]['measure'][arm]
    return result


def confidence(x):
    x=np.array(x,dtype=float);assert len(x)==12
    avg=float(x.mean());delta=t.ppf(.975,11)*np.std(x,ddof=1)/np.sqrt(12)
    return dict(mean=avg,ci95=[avg-delta,avg+delta])


def main():
    with np.load(m.FROZEN/'head-preview60.npz') as f:weights={k:f[k] for k in f}
    with np.load(WEIGHTS/'forty-B.npz') as f:bweights=tuple(f[k] for k in ('mean','scale','weights','intercept'))
    old={r['clip_id']:r['rmse_px192'] for r in read(CONF/'mechanism-result.json')['rows']}
    command={r['route']:r['final'] for r in read(CONF/'secondary-command/results.json')['rows']}
    branch_records=[];route_records=[]
    centers=0; sources=0; features=0
    for route in old:
        clips={b:one(CONF/'cases'/(route+'-'+b),weights,bweights) for b in m.BRANCHES}
        for branch,run in clips.items():
            features+=run[10]['eligible'];sources+=run[10]['verified_native_packets']
            for rate,data in run.items():
                for row in data['rows']:
                    centers+=1
                    branch_records.append(dict(route=route,branch=branch,rate=rate,frame=row['fid'],
                         cutoff_s=row['cutoff'],imu_measured_s=row['imu_measure_s'],imu_available_s=row['imu_received_s'],
                         imu_age_ms=row['imu_age_ms'],last_body_command_s=row['cmd_prefix_last_s'],**row['short_ms']))
        for rate in RATES:
            for arm in ARMS:
                vals=[x[rate]['measure'][arm] for x in clips.values()]
                rec=dict(route=route,rate=rate,arm=arm,ray_rmse=float(np.sqrt(np.mean([v['hero_mse'] for v in vals]))),
                         **{k:float(np.mean([v[k] for v in vals])) for k in ('epe','full','crop','keep','short')})
                if rate==10:
                    ref=dict(S=old[route]['sensor'],P=old[route]['preview'],B=command[route]['B_dropped'],BP=command[route]['B_with_plan'])
                    assert abs(rec['ray_rmse']-ref[arm])<1.e-8
                route_records.append(rec)
    for name,records in (('frame-age-and-choice.csv',branch_records),('per-route.csv',route_records)):
        with (ROOT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    by={(r['route'],r['rate'],r['arm']):r for r in route_records}
    metrics=('ray_rmse','epe','short','keep','full','crop')
    def signed(k,ra,arm,rate):
        return (by[ra,rate,'S'][k]-by[ra,rate,arm][k])*(1 if k in ('ray_rmse','epe') else -1)
    averages={rate:{a:{k:float(np.mean([by[ra,rate,a][k] for ra in old]))for k in metrics} for a in ARMS}for rate in RATES}
    effects={rate:{arm:{k:confidence([signed(k,ra,arm,rate) for ra in old])for k in metrics}for arm in ('P','B','BP')}for rate in RATES}
    interactions={arm:{k:confidence([signed(k,ra,arm,10)-signed(k,ra,arm,200)for ra in old])for k in metrics}for arm in ('P','B','BP')}
    ages={}
    for rate in RATES:
        rr=[r for r in branch_records if r['rate']==rate]
        z=[r['imu_age_ms'] for r in rr];hero=[r['imu_age_ms'] for r in rr if r['frame']==36]
        ages[rate]=dict(all_ms=[float(f(z)) for f in (np.min,np.mean,np.max)],hero_ms=float(np.mean(hero)),
                        additional_short_P=sum(r['P']<r['S'] for r in rr))
    result=dict(routes=len(old),rate_frame_records=centers,native_ledgers=sources,near_points=features,ages=ages,
                means=averages,gain_vs_S=effects,interaction_10_minus_200=interactions)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
