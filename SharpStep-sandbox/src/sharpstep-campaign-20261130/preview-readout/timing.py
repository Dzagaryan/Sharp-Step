"""Two live host processes, charged byte packet per delivered regular observation, cached causal past for each consumer."""
import multiprocessing as mp
import os
import struct
import sys
import time
import cv2
import numpy as np
from sample import H,read,save,phase
from predict import inputs,clocks,calc
from roi import follow
from matcher import rect,addresses,grab,fit_match,full_lk
from sparse import sparse_match
METHODS=('strip','static_strip','box','three','sparse','full_ncc','digital_box','full_lk')
def now():return time.perf_counter_ns()
def receive(reader,writer,context):
    os.sched_setaffinity(0,{4});cv2.setNumThreads(1)
    while True:
        msg=reader.recv_bytes()
        if msg==b'done':break
        recv=now();case,method=struct.unpack_from('<HH',msg);name=METHODS[method];past,point,late= context[case]
        n=struct.unpack_from('<H',msg,4)[0];offset=6
        boxes=[]
        for j in range(n):
            boxes.append(struct.unpack_from('<HHHH',msg,offset));offset+=8
        image_bytes=len(msg)-offset
        if name in ('full_ncc','digital_box','full_lk'):
            full=np.frombuffer(msg,np.uint8,offset=offset).reshape(216,384)
            if name=='full_lk':v=full_lk(past,full,point,late)
            else:v=fit_match(past,point,grab(full,boxes),boxes,late)
        elif name=='sparse':
            v=sparse_match(past,point,np.frombuffer(msg,np.uint8,offset=offset).reshape(54,64),late)
        else:
            tiles=[]
            for x,y,w,h in boxes:
                u=np.frombuffer(msg,np.uint8,count=w*h,offset=offset).reshape(h,w);offset+=w*h
                tiles.append((x,y,u))
            v=fit_match(past,point,tiles,boxes,late)
        fin=now();uv=v['uv'] if v['uv'] is not None else [float('nan')]*2
        writer.send_bytes(struct.pack('<QQIdd',recv,fin,image_bytes,*uv))
    reader.close();writer.close()
def run(which):
    os.sched_setaffinity(0,{2});des,_=phase(which);rr=read(H/which/'traces.json');weights=read(H/'dev/fitted.json');sp=read(H/which/'sparse.json')
    # Decisions in this engineering replay must match the exact cross-fit predictors used to make saved dev addresses.
    cases=[];context=[];selected=set(des['families'][::3])
    for r in rr:
        if r['family'] not in selected:continue
        with np.load(H/which/'frames'/(r['key']+'.npz')) as z:raw={k:z[k] for k in z.files}
        pred=r['support']['prev_close']['predicted'];past,cur=raw['frames'][-2:];pt=raw['track'][-1]
        context.append((past,pt,np.array(r['late'])))
        cases.append((r,raw,cur,np.array(pred['plan']),np.array(pred['prior_multi'])))
    ctx=mp.get_context('spawn');child_reader,a=ctx.Pipe(duplex=False);back,child_writer=ctx.Pipe(duplex=False);proc=ctx.Process(target=receive,args=(child_reader,child_writer,context));proc.start();child_reader.close();child_writer.close()
    result={m:[] for m in METHODS};predcost=[]
    for rep in range(5):
        order=list(range(len(cases)));order=order if rep%2==0 else order[::-1]
        for ix in order:
            r,raw,image,xy,hyp=cases[ix]
            start=now();p=inputs(raw,r['support']['prev_close']['cut']);_=calc(p,weights['prev_close'])+p['blind']+p['inc'];end=now()
            j=p['last']-int(raw['first']);tv=now();follow(raw['frames'][j-1],raw['frames'][j],raw['track'][j-1:j]);td=now()
            if rep:predcost.append([(end-start)/1e6,(td-tv)/1e6])
            methods=list(enumerate(METHODS));methods=methods if (rep+ix)%2==0 else methods[::-1]
            for mid,m in methods:
                start=now()
                if m=='sparse':box=[];data=np.ascontiguousarray(image[::4,::6]).tobytes()
                else:
                    kind='full' if m in ('full_lk','full_ncc') else ('box' if m=='digital_box' else m);box=addresses(kind,xy,hyp)
                    data=image.tobytes() if m in ('full_lk','full_ncc','digital_box') else b''.join(x.tobytes() for _,_,x in grab(image,box))
                packed=struct.pack('<HHH',ix,mid,len(box))+b''.join(struct.pack('<HHHH',*q) for q in box)+data
                a.send_bytes(packed);rd,done,bytes_count,u,v=struct.unpack('<QQIdd',back.recv_bytes());ack=now()
                assert bytes_count==len(data)
                name='plan_'+m if m in ('box','strip','static_strip') else {'three':'three_prior','full_lk':'full_lk','full_ncc':'full','digital_box':'plan_box','sparse':'sparse'}[m]
                ref=sp[r['key']]['uv'] if m=='sparse' else r['hits']['prev_close'][name]['uv']
                if ref is None:assert np.isnan([u,v]).all()
                else:np.testing.assert_allclose([u,v],ref,atol=1e-6)
                if rep:result[m].append([bytes_count,(rd-start)/1e6,(done-rd)/1e6,(ack-start)/1e6])
    a.send_bytes(b'done');a.close();back.close();proc.join();assert proc.exitcode==0
    out=dict(affinity=[2,4],loops=4,cases=len(cases),notes='one warmup, four reversed-order passes, full sensor image prepared before stopwatch, two local OS pipes for payload and acknowledgement; source-side prepare+receive, masked matching and complete round trip in ms; excludes sensor transfer/trigger/GPIO.',methods={})
    for m,rr in result.items():a=np.array(rr);out['methods'][m]=dict(n=len(a),bytes_per_frame=int(a[0,0]),p50_p95_ms=np.percentile(a[:,1:],[50,95],axis=0).tolist())
    out['predict_and_previous_LK_ms_50_95']=np.percentile(predcost,[50,95],axis=0).tolist()
    save(H/which/os.environ.get('SHARPSTEP_TIMING_FILE','host-time.json'),out)
if __name__=='__main__':run(sys.argv[1])
