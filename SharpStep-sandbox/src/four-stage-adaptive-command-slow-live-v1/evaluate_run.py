"""Physical and optical summaries, causal packet ages and independent shutter witnesses."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t
from receipts import H,D,read,save
from predictor import ARMS,Predictor,NAMES,DIMS
from gyro import gyro_support
CUT={'gain_rgb':5.,'gain_motor':5.,'psnr':-.10,'crop':-.10,'epe':.020,'retention_pp':-3.}
def ci(values):
    n=len(values)
    if n<2 or any(v is None for v in values):return dict(n=n,mean=None,lo=None,hi=None)
    a=np.asarray(values);m=float(a.mean());delta=float(t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n))
    return dict(n=n,mean=m,lo=m-delta,hi=m+delta)
def distribution(v):
    return None if not len(v) else dict(n=len(v),median=float(np.median(v)),p95=float(np.quantile(v,.95,method='inverted_cdf')))
def stage_witness(spec,label,rec):
    src=H/'cases'/f"{spec['clip_id']}-{label}";f=read(src/'events.json')['frames']
    rows=[f[i] for i in D['primary_frame_ids']]
    p=Predictor(label);cmdonly=label=='A-MLP';data={}
    with np.load(src/'received.npz') as z:
        for k,dim in DIMS.items():
            if k+'_t' not in z:continue
            data[k]=(z[k+'_t'],z[k+'_h'],z[k+'_v'])
            times,available,array=data[k];expected=np.maximum(times,z[k+'_callback'])+(0 if k in NAMES else .02)
            np.testing.assert_array_equal(available,expected)
            if k not in NAMES:
                rate=20 if k=='enc' else 10
                np.testing.assert_allclose(times,np.arange(len(times))/rate+.5/rate,rtol=0,atol=1e-10)
        if cmdonly:assert set(data)==set(NAMES)
        else:assert set(data)==set(DIMS)
    with np.load(src/'wall-clock.npz') as w:ep=float(w['epoch'])
    with np.load(src/'physics/trajectory.npz') as z:
        ts=z['time_s'];pos=z['camera_position_m'][0];quat=z['camera_orientation_wxyz'][0][:,[1,2,3,0]]
    centers=np.array([x['center_s'] for x in rows]);hh=.005;orient=Slerp(ts,Rotation.from_quat(quat))
    vel=np.column_stack([(np.interp(centers+hh,ts,v)-np.interp(centers-hh,ts,v))/(2*hh) for v in pos.T])
    r=orient(centers);rlo=orient(centers-hh);rhi=orient(centers+hh)
    linear=r.inv().apply(vel);angular=r.inv().apply(rlo.apply((rlo.inv()*rhi).as_rotvec()/(2*hh)))
    per={};checks=0
    for stage,stamp in [('pre','choose_host'),('post','post_cut_host')]:
        ages={k:[] for k in data};target_ages={k:[] for k in data};linear_err=[];angular_err=[];supported=[]
        for j,x in enumerate(rows):
            cut=x[stamp]-ep;center=x['center_s'];history={};latest={}
            for k,(ts,hs,vs) in data.items():
                n=int(np.searchsorted(hs,cut,side='right'))
                # Logs preserve all measured and delivered packets. A missing physical producer
                # at the exact worker handoff is represented by the packet id the live snapshot saw.
                marker=x[stage+'_packets'].get(k)
                if marker is None:n=0
                else:
                    limit=int(np.searchsorted(ts,marker[0]+1e-10,side='right'));n=min(n,limit)
                    assert n and abs(hs[n-1]-marker[1])<1.e-9 and abs(ts[n-1]-marker[0])<1.e-10 and hs[n-1]<=cut+1.e-9
                    ages[k].append((cut-ts[n-1])*1000);target_ages[k].append((center-ts[n-1])*1000)
                history[k]=(ts[:n],hs[:n],vs[:n])
            pred=p(cut,center,history)
            np.testing.assert_allclose(pred,x[stage+'_twist'],rtol=1.e-11,atol=1.e-11);checks+=1
            linear_err.append(np.linalg.norm(pred[:3]-linear[j]));angular_err.append(np.linalg.norm(pred[3:]-angular[j]))
            if not cmdonly:
                _,distance=gyro_support(history,np.array([cut]),np.array([center]))
                supported.append(bool(distance[0]<=p.limit+1.e-11))
        per[stage]=dict(last_observation_age_at_cut_ms={k:distribution(v) for k,v in ages.items()},target_minus_last_observation_ms={k:distribution(v) for k,v in target_ages.items()},linear_rmse_m_per_s=float(np.sqrt(np.mean(np.square(linear_err)))),angular_rmse_rads=float(np.sqrt(np.mean(np.square(angular_err)))),gyro_supported=sum(supported))
    ms=[x['exposure_ms'] for x in rows]
    for x in rows:
        speed=x['pre_speed_px_s'];budget=1.75 if x['source'] and x['source']['log_estimate']<6 else 1.3
        expected=max([4]+[n for n in (8,12,16) if n<=1000*budget/max(1.,speed)])
        assert expected==x['exposure_ms']
        if x['source']:assert x['source']['source']==x['frame']-2 and x['source']['available_host']<=x['choose_host']
    return dict(predictions_verified=checks,exposure={str(m):ms.count(m) for m in (4,8,12,16)},pre=per['pre'],post=per['post'],pre_on_time=sum(x['prepare_done']<=ep+x['first_row_start_s'] for x in rows),wait_timeouts=sum(x['timeout'] for x in rows))
def main():
    records=[read(H/'scores'/f"{s['clip_id']}.json") for s in D['clips']]
    cases={};per=[];groups={};raw_index={}
    for s,z in zip(D['clips'],records,strict=True):
        rid=s['clip_id']
        for a in ARMS:
            key=rid+'-'+a;u=z['cases'][a];x=stage_witness(s,a,u);assigned=list(u['frames'].values())
            timely=sum(f['applied_ms'] is not None and f['applied_ms']<=1000/30+1e-6 for f in assigned)
            photo=z['photo'][a]
            cases[key]=dict(assigned=u['assigned'],selected=u['selected'],marker=u['markers'],timely=timely,timely_with_marker=sum(f['marker'] and f['applied_ms']<=1000/30+1.e-6 for f in assigned if f['applied_ms'] is not None),engineering=u['engineering'],stability=u['stability'],resets=u['resets'],debt95=u['debt95'],fps=u['fps'],rtf=u['rtf'],terminal_debt=u['terminal_debt'],period95=u['period95'],time=u['p95'],sensor=u['sensor'],photo=photo,witness=x)
            files={}
            for file in ['vision/adc14.npy','vision/frames.npz','vision/warp.npy','vision/motor-rgb.npz','received.npz','row-events.json','events.json','actors.npz','physics/trajectory.npz','wall-clock.npz','station.json']:
                path=H/'cases'/key/file
                with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
                files[file]=dict(path=str(path.relative_to(H)),bytes=path.stat().st_size,sha256=sha)
            raw_index[key]=files
        for name,u in z['pairs'].items():
            aa,bb=name.split('/')
            per.append(dict(start=rid,pair=name,**{k:u[k] for k in CUT},**{k:u[k] for k in ('earlier','same','later','missing','engineering')},common_points=sum(w['common'] for w in u['windows']),supported_windows=sum(w['common']>0 for w in u['windows']),timely_gain=cases[rid+'-'+aa]['timely']-cases[rid+'-'+bb]['timely']))
    for pair in records[0]['pairs']:
        ss=[r for r in per if r['pair']==pair];intervals={k:ci([r[k] for r in ss]) for k in CUT}
        passes={k:bool(v['lo'] is not None and (v['hi']<=CUT[k] if k=='epe' else v['lo']>=CUT[k])) for k,v in intervals.items()}
        good=sum(r['engineering'] for r in ss);support=sum(r['supported_windows']>0 for r in ss)
        groups[pair]=dict(complete=good==support==6 and all(passes.values()),intervals=intervals,gates=passes,engineering_pairs=good,supported=support,tick_counts={k:sum(r[k] for r in ss) for k in ('earlier','same','later','missing')},timely_pp=ci([r['timely_gain']*100/60 for r in ss]))
    save(H/'results.json',dict(groups=groups,cases=cases,paired=per));save(H/'bytes-index.json',raw_index)
    with (H/'route-results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=per[0]);w.writeheader();w.writerows(per)
    with (H/'tables.md').open('w') as f:
        print('| Сравнение | RGB, мс | Применение 12D, мс | PSNR full, дБ | PSNR crop8 | EPE, px | Удержание, п.п. | Прошло |',file=f);print('|---|---:|---:|---:|---:|---:|---:|---:|',file=f)
        for p,g in groups.items():
            cols=[]
            for k,v in g['intervals'].items():
                digs=3 if k in ('psnr','crop','epe') else 2
                cols.append('н/д' if v['lo'] is None else f"{v['mean']:.{digs}f} [{v['lo']:.{digs}f}, {v['hi']:.{digs}f}]")
            print('|',p,'|',' | '.join(cols),'|',f"{sum(g['gates'].values())}/6",'|',file=f)
if __name__=='__main__':main()
