"""Select physically rendered frames, run serial postprocessors, and score fixed XYZ."""
from pathlib import Path
from time import perf_counter_ns
import os,sys,argparse
import numpy as np,cv2
D=Path(__file__).resolve().parent;R=D.parent;B=R/'north-star-common-landmark-optics-dev-v1';P=R/'north-star-fast-turn-preview-physics-dev-v1';CAP=R/'north-star-shutter-schedule-capacity-dev-v1'
sys.path[:0]=[str(R/'north-star-sequence-post-transfer-dev-v1'),str(R/'north-star-common-landmark-command-only-dev-v1'),str(R/'north-star-common-landmark-preview-map-dev-v1'),str(R/'north-star-fast-turn-preview-map-transfer-dev-v1')]
from recursive import RecursivePhoton
from assess import establish
from measure import read,write,filter_rgb_exact,sha
from score import score
MODES=('F8_raw','F8_photon','F8_rec','S_photon','S_rec','T68_photon','T68_rec','T94_photon','T94_rec')
def work(spec,prefix,bank,out,clock):
    name=spec['clip_id'];index=read(B/'results.json')['families'][spec['family']];old=index['routes'][spec['branch']]
    prev=read(prefix/(name+'.json'))
    with np.load(prefix/(name+'.npz')) as z:wraw=z['raw8'];wpost=z['photon8']
    assert all(sha(x)==v['raw_sha'] and sha(y)==v['photon_sha'] for x,y,v in zip(wraw,wpost,prev[:6]))
    readarr=lambda k:np.load(bank/name/(k+'.npy'),mmap_mode='r');sharp,depth,ids=map(readarr,('sharp','depth','id'));rr={m:readarr('raw'+str(m)) for m in (2,8,10,20)};phot={m:readarr('photon'+str(m)) for m in rr}
    csource=read(P/'physical'/name/'frames.json')['frames']
    with np.load(P/'physical'/name/'shutter-poses.npz') as z:tr,use,tags=establish(sharp,depth,ids,z['center_position'][48:60],z['center_orientation'][48:60],index['points'])
    sel={'F8':[8]*12,'S':[v['ms_S'] for v in csource[48:60]],'T68':[2]*9+[10,20,20],'T94':[10,10]+[2]*7+[20]*3}
    assert sel['S']==old['exposure_S']
    sched=read(CAP/'schedules.json');assert sched.index(sel['T68'])==2013 and sched.index(sel['T94'])==732
    for k in ('T68','T94'):
        rem=96
        for j,ms in enumerate(sel[k]):assert rem>=ms+2*(11-j);rem-=ms
    results={};times={};hist={};bank_rows=np.load(CAP/'scores'/(name+'.npy'))
    for n in MODES:
        policy,op=n.split('_');rec=RecursivePhoton() if op=='rec' else None;last_host=None;last_sim=None;stack=[];trows=[];warm=[];frame_proof=[]
        for f in range(42,60):
            c=(f+.5)/30;ms=8 if f<48 else sel[policy][f-48];assert c+ms/2000<=c+.010+1e-10
            im=wraw[f-42] if f<48 else rr[ms][f-48];reference=wpost[f-42] if f<48 else phot[ms][f-48]
            release=c+.010;start=release if last_sim is None else max(release,last_sim)
            b=perf_counter_ns();donor=last_host is not None and last_host<=b
            if op=='raw':after=im
            else:
                filtered=filter_rgb_exact(im,1000,ms)
                after=rec.restore(filtered,donor) if rec is not None else filtered
            e=perf_counter_ns();cost=(e-b)*1e-6;ack=start+cost/1000
            if op!='raw':np.testing.assert_array_equal(filtered,reference)
            if rec is not None:assert donor==(f>42)
            record=dict(frame=f,ms=ms,raw_sha=sha(im),post_sha=sha(after),previous=(f-1 if rec is not None and donor else None))
            frame_proof.append(record)
            trows.append(dict(frame=f,release=release,hypothetical_start=start,hypothetical_ack=ack,queue_ms=(start-release)*1000,processing_ms=cost,actual_enter_ns=b,actual_completed_ns=e))
            last_host=e;last_sim=ack
            if f<48:warm.append(record['post_sha'])
            else:stack.append(after)
        if op=='rec':
            if hist:assert next(iter(hist.values()))==warm
            hist[n]=warm
        arr=np.stack(stack);m=score(arr,sharp,tr,use,tags,12);panel=[];frame_db=[]
        for j,img in enumerate(arr):
            diff=(img.astype('f4')-sharp[j])**2;panel.append(float(10*np.log10(255**2/diff[ids[j]==7].mean(dtype='f8'))));frame_db.append([float(10*np.log10(255**2/x.mean(dtype='f8'))) for x in (diff,diff[8:-8,8:-8])])
        m['panel_psnr']=float(np.mean(panel));m['frames_db']=frame_db
        if op=='photon':
            if policy.startswith('T'):
                ent=bank_rows[sched.index(sel[policy])];np.testing.assert_allclose([m['all']['epe'],m['all']['retention'],m['full'],m['crop8']],ent[:4],atol=1e-10,rtol=0)
            else:
                key='S' if policy=='S' else 'photon8';assert abs(m['full']-old['photo'][key]['full'])<1e-10
                assert abs(m['all']['epe']-old['groups']['common'][key]['epe'])<1e-10
        if op=='raw':
            assert abs(m['full']-old['photo']['raw8']['full'])<1e-10 and abs(m['all']['epe']-old['groups']['common']['raw8']['epe'])<1e-10
        results[n]=dict(metrics=m,frames=frame_proof);times[n]=trows
    write(out/(name+'.json'),dict(clip=name,family=spec['family'],schedule=sel,methods=results));write(clock/(name+'.json'),times)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('prefix','bank','output','clock'):p.add_argument(k,type=Path)
    p.add_argument('--cpu',type=int,default=23);a=p.parse_args();os.sched_setaffinity(0,{a.cpu});cv2.setNumThreads(1);a.output.mkdir(exist_ok=True);a.clock.mkdir(exist_ok=True)
    for s in read(P/'design.json')['clips']:work(s,a.prefix,a.bank,a.output,a.clock);print(s['clip_id'],flush=True)
