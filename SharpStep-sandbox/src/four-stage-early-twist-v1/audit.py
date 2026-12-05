"""Seal the feature prefix at the first observation of the exposure center on every used stream."""
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'four-stage-rates-live-v1'))
from pixel_audit import restore
from streams import predict_received


def load_streams(src,design,route,arm):
    name=route['clip_id']
    case=src/'cases'/f'{name}-{arm}'
    events=json.loads((case/'events.json').read_text())
    mode=arm[0];frames=events['frames']
    rates,lags=design['sensor_profiles'][arm.split('-')[1] if mode!='A' else 'fast']
    with np.load(case/'wall-clock.npz') as z:
        native=z['time_s'].copy();epoch=float(z['epoch']);bound=z['host_s']-epoch
    with np.load(case/'actors.npz') as z:
        target=z['joint_target'];body=z['body_request']
    control_time=native[4*np.arange(len(body))]
    issued=np.maximum(control_time,[r['issued_host']-epoch for r in events['acts']])
    streams=dict(target=(control_time,issued,target),body=(control_time,issued,body))
    with np.load(case/'physics/trajectory.npz') as z:
        if mode!='A':
            for key,field,rate,lag in zip(('imu','enc','contact'),('imu','joints','contacts_n'),rates,lags):
                period=200//rate;ix=np.arange((period//2)*route['phase'],len(native),period)
                # The native recorder calls telemetry before the camera step. Its host timestamp
                # for the same physics tick is a conservative upper bound on telemetry receipt.
                t=native[ix]
                h=np.maximum(t,bound[ix])+lag*.001
                seen={round(ts,9):host for f in frames for w in ('pre_packets','post_packets') if key in f[w]
                      for ts,host in [f[w][key]]}
                for i,ts in enumerate(t):
                    if round(ts,9) in seen:
                        stamp=seen[round(ts,9)]
                        assert stamp<=h[i]+1e-8
                        h[i]=stamp
                streams[key]=(t,h,z[field][0,ix])
    return streams,epoch,frames


def run_case(src,design,route,arm):
    streams,epoch,frames=load_streams(src,design,route,arm)
    name=route['clip_id'];mode=arm[0];case=src/'cases'/f'{name}-{arm}'
    with np.load(case/'vision/frames.npz') as z:raw=z['raw'];enh=z['enhanced']
    lens=(design['wide_fx_px'],design['wide_fx_px'],design['cx_px'],design['cy_px'])
    records=[]
    for i in design['primary_frame_ids']:
        f=frames[i];c=f['center_s'];rc=f['raw_host']-epoch
        latest=f['post_packets']
        full={};prefix={};timestamps=[]
        ready_to_seal=True
        for k,(t,h,v) in streams.items():
            stop=np.searchsorted(t,latest[k][0]+1e-11,side='right')
            right=np.searchsorted(t,c,side='left')+1
            assert stop>0 and abs(t[stop-1]-latest[k][0])<1e-8
            full[k]=(t[:stop],t[:stop],v[:stop])
            if stop<right or h[right-1]>rc+1e-11:
                ready_to_seal=False
            end=min(right,stop)
            prefix[k]=(t[:end],t[:end],v[:end])
            timestamps.append(h[end-1])
        baseline=predict_received(mode,10.,c,full)
        np.testing.assert_allclose(baseline,f['post_twist'],atol=1e-9,rtol=1e-10)
        computed=predict_received(mode,10.,c,prefix) if ready_to_seal else baseline
        np.testing.assert_array_equal(computed,baseline)
        _,colored=restore(raw[i],computed,lens,f['exposure_ms'],f['white'],design['readout_ms']/1000.)
        np.testing.assert_array_equal(colored,enh[i])
        records.append(dict(source=src.name,route=name,arm=arm,id=i,stable_before_raw=int(ready_to_seal),
                       lead_ms=max(0.,1000*(rc-max(timestamps))) if ready_to_seal else 0.,
                       archived_twist_abs_error=float(np.max(np.abs(computed-f['post_twist']))),rgb_equal=1))
    return records


def main():
    cv2.setNumThreads(1)
    records=[]
    for folder in ('four-stage-rates-live-50hz-v1','four-stage-rates-live-slowall-v1'):
        src=RUNS/folder
        design=json.loads((src/'design.json').read_text())
        routes={r['clip_id']:r for r in design['clips']}
        for name,arm in design['assignments']:
            records.extend(run_case(src,design,routes[name],arm))
    with (HERE/'frames.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    result={}
    for s,a in sorted({(r['source'],r['arm']) for r in records}):
        group=[r for r in records if r['source']==s and r['arm']==a]
        leads=np.array([r['lead_ms'] for r in group])
        result[s+'/'+a]=dict(n=len(group),early=sum(r['stable_before_raw'] for r in group),
                rgb_equal=sum(r['rgb_equal'] for r in group),
                max_twist_abs_error=max(r['archived_twist_abs_error'] for r in group),
                lead_median=float(np.median(leads)),lead_p95=float(np.quantile(leads,.95,method='inverted_cdf')),
                ahead_by_5ms=int((leads>=5).sum()))
    (HERE/'results.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':main()
