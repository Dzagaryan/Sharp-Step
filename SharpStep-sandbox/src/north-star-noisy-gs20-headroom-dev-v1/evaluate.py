from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import os,sys,argparse,hashlib,json
import numpy as np,cv2
from register import D,R,rd,dump,spec,orig
P=R/'go2-gs-corpus-v1'
sys.path[:0]=[str(R/'north-star-fast-turn-preview-optics-dev-v1'),str(R.parent/'restoration'),str(R.parent)]
from imaging import kernel,reference,render,TileNoise,filter_rgb_exact
from stream_restore_gs import FastGSDecoder
from evaluate_feature_tracks import reference_tracks,follow_tracks
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def digest(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def metrics(rgb,sharp):
    diff=(rgb.astype('f4')-sharp)**2;return [float(10*np.log10(255**2/v.mean(dtype='f8'))) for v in (diff,diff[8:-8,8:-8])]
def follow(seq,gt,mask):
    if not mask.any():return dict(n=0,retained=0,epe=None,retention=None)
    held,err=follow_tracks(seq,gt,2.);endpoint=np.clip(np.nan_to_num(err[-1,mask]/2,nan=2),0.,2.)
    return dict(n=int(mask.sum()),retained=int(held[-1,mask].sum()),epe=float(endpoint.mean(dtype='f8')),retention=float(held[-1,mask].mean()))
def render_one(k,out):
    i=int(k);meta=spec(i);des=rd(D/'design.json');plan=des['jobs'][k];choices=rd(D/'choices.json')[k];old=orig(i)
    assert meta['split'] in ('train','validation') and 1<=i<=50
    assert digest(P/meta['frames'])==meta['artifact_sha256'][meta['frames']]
    assert digest(P/meta['motion'])==meta['inputs_sha256'][Path(meta['motion']).name]
    start=perf_counter_ns();view=render.Renderer(P/meta['motion'],meta['scene_seed'],True);fast=FastGSDecoder()
    fp=R/'north-star-motion-dev-v1'/'gs-predictions'/(k+'.npz')
    with np.load(fp) as v:
        pose=v['S_joint'];ready=v['ready_s'];valid=v['history_valid'];np.testing.assert_allclose(ready,view.centers+.010,rtol=0,atol=1e-12);assert not pose[~valid].any()
    with np.load(P/meta['frames']) as arch:
        clean20=arch['blur_20ms'];target=arch['target'];depth=arch['depth_z_m'];ref=arch['reference_s'];t20=arch['exposure_20ms_subframe_s']
    np.testing.assert_array_equal(view.centers,ref);pp,rr=view.poses(ref);noise={l:TileNoise(meta['scene_seed'],l,'serial',pin=False) for l in des['lights']};windows=[];time=[]
    for wi,j in enumerate(plan['selected']):
        sl=slice(j,j+12);truthgray=[cv2.cvtColor(z,cv2.COLOR_RGB2GRAY) for z in target[sl]]
        gt,n,_=reference_tracks(truthgray[0],depth[sl],pp[sl],rr[sl],max_depth=1.)
        mask=follow_tracks(truthgray,gt,2.)[0][-1] if gt.shape[1] else np.array([],dtype=bool);o=old['windows'][j//12]
        assert o['support']==mask.sum() and o['detected']==n and o['geometric']==gt.shape[1] and o['ray']>=des['train_q75']
        clean=follow(truthgray,gt,mask)
        if mask.any():np.testing.assert_allclose([clean['epe'],clean['retention']],[o['scores']['sharp']['epe'],o['scores']['sharp']['retention']],rtol=0,atol=1e-10)
        wsp=dict(first=j,ray=o['ray'],detected=n,visible=gt.shape[1],qualified=int(mask.sum()),sharp=clean,chosen_ms=choices['ms'][sl],frames=[],lights={})
        method={l:{} for l in des['lights']}
        for f in range(j,j+12):
            view.paint(pp[f],rr[f]);central=view.linear.astype('f8');np.testing.assert_array_equal(render.to_uint8(central),target[f]);np.testing.assert_array_equal(view.depth,depth[f]);lin={}
            for ms in (8,20):
                ts,w=render.quadrature(ref[f:f+1],ms,48);p,r=view.poses(ts[0]);lin[ms]=kernel(view,p,r)
                if ms==20:
                    np.testing.assert_array_equal(ts[0],t20[f]);np.testing.assert_array_equal(render.to_uint8(lin[ms]),clean20[f])
                if f==j and wi==0:np.testing.assert_array_equal(lin[ms],reference(view,p,r))
            frame=dict(frame=f,s_common=float(ref[f]),ms_S=choices['ms'][f],linear8=sha(lin[8]),linear20=sha(lin[20]),linear_center=sha(central),clean20=sha(clean20[f]),sharp=sha(target[f]),light={})
            for l,cam in noise.items():
                ims={};cost={}
                for ms,mean,rawtag,ptag in ((8,lin[8],'RAW8','F8'),(20,lin[20],'RAW20','F20'),(20,central,'stabilized_raw','stabilized20')):
                    cam.prepare(f,ms);noisy=cam.acquire(mean,f,ms);t=perf_counter_ns();ims[ptag]=filter_rgb_exact(noisy,l,ms);cost[ptag]=(perf_counter_ns()-t)*1e-6;ims[rawtag]=noisy
                t=perf_counter_ns();ims['FastS20']=fast.restore(ims['F20'],pose[f]);cost['fast_extra']=(perf_counter_ns()-t)*1e-6
                ims['S']=ims['F8' if choices['ms'][f]==8 else 'F20'];fr={}
                for name,img in ims.items():
                    meth=method[l].setdefault(name,dict(gray=[],photo=[]));meth['gray'].append(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY));fo=metrics(img,target[f]);meth['photo'].append(fo);fr[name]=dict(sha=sha(img),full=fo[0],crop8=fo[1])
                frame['light'][l]=fr;time.append(dict(frame=f,light=l,**cost))
            wsp['frames'].append(frame)
        for l,arms in method.items():
            row={}
            for name,item in arms.items():
                score=follow(item['gray'],gt,mask);pph=np.mean(item['photo'],axis=0);row[name]=dict(**score,full=pph[0],crop8=pph[1])
            wsp['lights'][l]=row
        windows.append(wsp)
    for cam in noise.values():cam.close()
    (out/'scores').mkdir(exist_ok=True,parents=True);(out/'timing').mkdir(exist_ok=True,parents=True)
    dump(out/'scores'/(k+'.json'),dict(clip=k,split=plan['split'],windows=windows,prediction_sha=digest(fp),original_frames_sha=digest(P/meta['frames'])))
    dump(out/'timing'/(k+'.json'),dict(wall_s=(perf_counter_ns()-start)/1e9,CPU=list(os.sched_getaffinity(0)),times=time))
    print(k,len(windows),flush=True)
def lane(args):
    keys,out,cpu=args;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    for k in keys:render_one(k,out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dest',type=Path);ap.add_argument('--cpus',default='23,25,27,29');a=ap.parse_args();cs=list(map(int,a.cpus.split(',')));plan=rd(D/'design.json')['jobs']
    keys=sorted(plan,key=lambda key:(-len(plan[key]['selected']),key))
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(lane,[(keys[i::len(cs)],a.dest.resolve(),cpu) for i,cpu in enumerate(cs)]))
