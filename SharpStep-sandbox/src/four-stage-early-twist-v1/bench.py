"""Measure the remaining restoration on a single core. Each timed output includes byte materialization."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter_ns
import cv2
import numpy as np
from audit import HERE,RUNS,restore,load_streams
from live_camera import Camera,coefficients
from prepared import make_maps,apply_maps


def target(src,design,clip,mode,headroom,rows,worker):
    p=src/'cases'/f'{clip}-{mode}'
    fr=json.loads((p/'events.json').read_text())['frames']
    with np.load(p/'vision/frames.npz') as images:raw=images['raw'];sharp=images['enhanced']
    lens=(design['wide_fx_px'],design['wide_fx_px'],design['cx_px'],design['cy_px'])
    scan=design['readout_ms']/1000
    order=np.random.default_rng(77311+sum(map(ord,clip+mode)))
    route=next(r for r in design['clips'] if r['clip_id']==clip)
    streams,epoch,_=load_streams(src,design,route,mode)
    camera=object.__new__(Camera);camera.guard=Lock();camera.mode=mode[0]
    camera.epoch=0.;camera.w=coefficients();camera.delays=(0,0,0)
    for i in [6]+design['primary_frame_ids']:
        rec=fr[i];t=np.asarray(rec['post_twist']);ms=rec['exposure_ms'];white=rec['white'];im=raw[i]
        free=headroom[(clip,mode,i)]
        ready=rec['raw_host']-epoch-free/1000.
        camera.buffers={}
        for k,(ts,hs,values) in streams.items():
            # Native callbacks maintain these buffers continuously; replay reconstructs
            # the already-published prefix outside the timed invocation.
            if free>0:end=np.searchsorted(ts,rec['center_s'])+1
            else:end=np.searchsorted(ts,rec['post_packets'][k][0]+1e-11,side='right')
            start_index=max(0,end-130)
            camera.buffers[k]=list(zip(ts[start_index:end],hs[start_index:end],values[start_index:end]))
        def prepare():
            calculated,_=camera.snapshot(ready+1e-9,rec['center_s'])
            return calculated,make_maps(calculated,lens,ms,scan)
        scratch={}
        for a in order.permutation(('cold','early')):
            if a=='early':
                start=perf_counter_ns();calculated,maps=worker.submit(prepare).result();prep=(perf_counter_ns()-start)/1e6
                if free>0:np.testing.assert_allclose(calculated,t,atol=1e-9,rtol=1e-10)
                else:maps=make_maps(t,lens,ms,scan)
                start=perf_counter_ns();out=apply_maps(im,maps,ms,white)
            else:
                start=perf_counter_ns();_,out=restore(im,t,lens,ms,white,scan)
            out.tobytes()
            scratch[a]=(perf_counter_ns()-start)/1e6
            np.testing.assert_array_equal(out,sharp[i])
        if i==6 and len(rows) and rows[-1]['id']==6 and rows[-1]['route']==clip and rows[-1]['mode']==mode:
            rows.pop()
        use=free>=prep
        # Arithmetic overlay on this same acquisition, preserving the original RAW and packet clock.
        # Keep the original predictor+queue and downstream work. Credit only the measured map split.
        ready=1000*(rec['ready_host']-rec['raw_host'])
        rows.append(dict(route=clip,mode=mode,id=i,lead_ms=free,prepare_ms=prep,cold_ms=scratch['cold'],
                         early_ms=scratch['early'],fit_before_raw=int(use),post_delta_ms=(scratch['cold']-scratch['early']) if use else 0.,
                         observed_raw_to_ready_ms=ready))


def main():
    cv2.setNumThreads(1);rows=[]
    worker=ThreadPoolExecutor(max_workers=1)
    for folder in ('four-stage-rates-live-50hz-v1','four-stage-rates-live-slowall-v1'):
        src=RUNS/folder;design=json.loads((src/'design.json').read_text())
        with (HERE/'frames.csv').open() as f:
            headroom={(r['route'],r['arm'],int(r['id'])):float(r['lead_ms']) for r in csv.DictReader(f) if r['source']==folder}
        for clip,mode in design['assignments']:
            if mode.startswith('V'):continue
            target(src,design,clip,mode,headroom,rows,worker)
    worker.shutdown()
    assert len(rows)==1920
    with (HERE/'compute.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    def summarize(group):
        hit=[r for r in group if r['fit_before_raw']]
        d=[r['post_delta_ms'] for r in group]
        return dict(frames=len(group),fit=len(hit),avg_saved_ms=float(np.mean(d)),median_saved_when_fit_ms=(
                    float(np.median([r['post_delta_ms'] for r in hit])) if hit else None),
                    median_dispatched_predict_and_map_ms=float(np.median([r['prepare_ms'] for r in group])))
    res={}
    for group in ['mid','slowall']:
        for mode in ('A','B'):
            res[group+'/'+mode]=summarize([r for r in rows if r['route'].startswith(group) and r['mode'][0]==mode])
    (HERE/'compute.json').write_text(json.dumps(res,indent=1)+'\n')


if __name__=='__main__':main()
