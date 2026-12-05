import os,sys,json,cv2,numpy as np
from design_codec import HERE,BASE,S,nearest,ride_info,write
from check_roi import check
from summarize_codec import load,same,cluster,stats,write as csvwrite
def images(lane,lanes):
    cv2.setNumThreads(1)
    for k,row in enumerate(json.loads((HERE/'reserve.json').read_text())):
        if k%lanes!=lane:continue
        dst=HERE/'roi/extra'/f"{row['b']}-{row['i']}.json"
        if not dst.exists():write(dst,check(row))
def summary():
    d,*_=ride_info('holdout');lt,rt=d['left_t'],d['right_t']
    extra=json.loads((HERE/'reserve.json').read_text());one=json.loads((HERE/'design.json').read_text())['new']
    ex,_=S.ranges('long',d,True)
    p=json.loads((BASE/'physical-stereo-correspondence/design.json').read_text())['long']['windows']
    for w in p:ex[max(w['left'][0]-2,0):w['left'][-1]+3]=True
    clocks=[]
    for group,rows in [('primary',one),('extra',extra)]:
        warm=[];skew=[]
        for r in rows:
            a=np.array(r['ids']);right=np.array(r['right']);start=int(a[0])
            assert np.array_equal(a,start+np.rint(np.arange(37)*100/30).astype(int))
            assert np.array_equal(right,a[[0,12,24]]+2)
            assert not ex[start-11:a[-1]+2].any()
            # Camera frames seen only to reconstruct the codec's reference state before the first landmark.
            warm.append(ex[start//250*250:start].any());skew.extend(((rt[right]-lt[a[[0,12,24]]])*1e3).tolist())
        clocks.append(dict(group=group,n=len(rows),right_minus_left_index=2,sync_abs_max_ms=max(abs(v) for v in skew),
                           sync_abs_p95_ms=stats(np.abs(skew),95),warm_history_touches_prior=int(sum(warm)),
                           geometric_overlaps=0,all_fixed_100_to_30_fraction=1.))
        for r in rows:ex[r['j']-11:r['ids'][-1]+2]=True
    csvwrite('clock-schedule.csv',clocks)
    raw=load('confirm','raw');n=len(raw);assert n==16
    modes=['raw','post-buffer','light','demand-buffer'];metrics=[];times=[];windows=[]
    for m in modes:
        by=load('confirm',m);assert len(by)==16
        for j,r in by.items():
            checks=json.loads((HERE/'roi/extra'/f"{r['b']}-{r['i']}.json").read_text())
            for s,x in zip(('left','right'),r['source']):
                assert all(checks[s][q]==v for q,v in x['crc'].items())
            if m=='demand-buffer':same(r,load('confirm','light')[j])
            windows.append({k:r[k] for k in ('b','i','j','mode','err','angle','inverse','useful','path','receipt','drain','window_cpu_ms','all_cpu_ms','trigger')})
        a=list(by.values());ok=[r for r in a if r['pose'] is not None];gain=cluster([(r['b'],raw[r['j']]['err']-r['err']) for r in a])
        metrics.append(dict(mode=m,n=n,accepted=len(ok),useful=sum(r['useful'] for r in a),error=np.mean([r['err'] for r in a]),improvement=gain[0],low=gain[1],high=gain[2],
                    med_ms=stats([r['receipt'] for r in a],50),p95_ms=stats([r['receipt'] for r in a],95),
                    cpu_ms_per_frame=sum(r['window_cpu_ms'] for r in a)/(37*n),
                    dual_fraction=sum(r['window_cpu_ms'] for r in a)/(2*sum(r['physical_window_ms'] for r in a)),
                    dual_including_warm=sum(r['all_cpu_ms'] for r in a)/(2*sum(r['physical_with_warm_ms'] for r in a))))
        for ms in (10,100/3,100,500):
            good=lambda r:bool(r['useful'] and r['receipt']<=ms)
            err=lambda r:r['err'] if r['receipt']<=ms else r['angle']
            win=cluster([(r['b'],float(good(r))-float(good(raw[r['j']]))) for r in a])
            gain=cluster([(r['b'],err(raw[r['j']])-err(r)) for r in a])
            times.append(dict(mode=m,n=n,ms=ms,received=sum(r['receipt']<=ms for r in a),
                accepted=sum(r['receipt']<=ms and r['pose'] is not None for r in a),useful=sum(map(good,a)),
                raw_failed_rescued=sum(good(r) and raw[r['j']]['pose'] is None for r in a),
                lost_raw_timely=sum(good(raw[r['j']]) and not good(r) for r in a),
                rate_gain=win[0],rate_low=win[1],rate_high=win[2],mean_error=np.mean([err(r) for r in a]),
                gain_deg=gain[0],gain_low=gain[1],gain_high=gain[2]))
    csvwrite('extra-summary.csv',metrics);csvwrite('extra-deadlines.csv',times);csvwrite('extra-windows.csv',windows)
    png=[]
    for subset in ('raw1','stereo3'):
        allf=[v for p in (HERE/'png').glob('*.json') for v in json.loads(p.read_text()) if v['side']==0 or subset=='stereo3' or v['step']==0]
        assert len(allf)==24*(38 if subset=='raw1' else 40)
        duration=sum(r['physical_window_ms'] for r in load('new','raw').values())*.001
        png.append(dict(subset=subset,frames=len(allf),native_y_Mbit_s=sum(v['raw']+22 for v in allf)*8e-6/duration,
                    png_Mbit_s=sum(v['bytes']+22 for v in allf)*8e-6/duration,mean_bytes=np.mean([v['bytes'] for v in allf]),
                    CPU_enc_ms=np.mean([v['pack_ms'] for v in allf]),CPU_dec_ms=np.mean([v['unpack_ms'] for v in allf]),
                    CPU_enc_p95=stats([v['pack_ms'] for v in allf],95),CPU_dec_p95=stats([v['unpack_ms'] for v in allf],95)))
    csvwrite('lossless-rates.csv',png)
if __name__=='__main__':
    if len(sys.argv)>1:images(int(sys.argv[1]),int(sys.argv[2]))
    else:summary()
