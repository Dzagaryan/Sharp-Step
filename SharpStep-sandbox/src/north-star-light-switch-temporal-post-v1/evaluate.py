"""Elementwise RGB provenance, 3-D endpoint, full PSNR and closed-loop event-detector replay."""
import argparse,ctypes,sys,time,random
from pathlib import Path
import cv2,numpy as np
from operators import HERE,RUNS,PROJECT,load,current,Fast,Delivered,legacy,filter_rgb
IMPORT=RUNS/'north-star-variable-light-command-optics-v1'
sys.path.insert(0,str(IMPORT))
from common import LIVE,read,write,digest
prior=load('acquisition_counterfactual',IMPORT/'score.py')
sys.path.insert(0,str(RUNS/'north-star-visual-stop-mixture-v1'));from mixture import MixtureDetector
cv2.setNumThreads(1)
MODES=['Photon','FAST','legacy1000','RGB','S','F','oracle']
def generate(row,output,repeat=False):
    case=LIVE/'cases'/'-'.join(row)
    previous=read(IMPORT/'scores'/('-'.join(row)+'.json'));spec=next(v for v in read(LIVE/'design.json')['clips'] if v['clip_id']==row[0])
    c=np.asarray(previous['centers']);pose,*_=prior.motion(case,c);x,r=pose(c)
    world=prior.LampWorld(spec['scene_seed'],row[-1],spec['signal_s'])
    with np.load(case/'vision/camera.npz') as z:raw=z['raw_rgb']
    # For event preservation compare against the authentic fixed8 stream and the common-reference adaptive POST.
    geom=[];sharp=[];panel=[]
    for i,ct in enumerate(c):
        world.view.atlas=world.atlas['stop' if row[-1]=='stop' and ct>=spec['signal_s'] else 'go'];world.view.paint(x[i],r[i])
        geom.append(world.view.depth.copy());sharp.append(prior.to_uint8(world.view.linear));panel.append(world.view.ids==3)
    geom=np.stack(geom);sharp=np.stack(sharp);panel=np.stack(panel)
    fy=[cv2.cvtColor(z,cv2.COLOR_RGB2GRAY) for z in sharp]
    genuine_red=next((i for i,ct in enumerate(c) if row[-1]=='stop' and ct+prior.FRACTIONS[-1]*.008>=spec['signal_s'] and panel[i].any()),None)
    truth={'depth_z_m':geom,'origin':x,'rotation':r}
    modes=['Photon','FAST'] if repeat else MODES[:]
    random.Random(901+int(row[0][-2:])+(17 if row[-1]=='go' else 0)).shuffle(modes)
    if modes.index('Photon')>modes.index('FAST'):
        a=modes.index('Photon');b=modes.index('FAST');modes[a],modes[b]=modes[b],modes[a]
    photos={};grays={};events={};times={};shas={};base=[];event_check={}
    for name in modes:
        det=MixtureDetector();gray=[];records=[];photos[name]=[];hashes=[];cost=[]
        if name in ['S','F']:initial=Delivered(case,'S' if name=='S' else 'C',c)
        else:initial=None
        if name=='FAST':op=Fast()
        elif name not in ['Photon']:op=legacy.Fusion({'legacy1000':'rgb_flow','RGB':'rgb_flow','S':'S','F':'C','oracle':'oracle2'}[name],8,truth if name=='oracle' else None,initial)
        old=legacy.filter_rgb
        if name in ['RGB','S','F','oracle']:legacy.filter_rgb=lambda im,_l,_ms:current(im)[0]
        try:
            for i,im in enumerate(raw):
                begin=time.perf_counter_ns()
                if initial is not None:initial.push_at(i)
                if name=='Photon':answer=current(im)[0]
                elif name=='FAST':answer=op(im)
                else:answer=op(im,i)
                cost.append((time.perf_counter_ns()-begin)/1e6);hashes.append(digest(answer))
                gray.append(cv2.cvtColor(answer,cv2.COLOR_RGB2GRAY));photos[name].append(prior.db(answer,sharp[i]))
                records.append(det(answer))
                if name=='Photon':
                    assert hashes[-1]==previous['exposure_hashes'][i][0][2]
                    base.append(answer)
                if name=='FAST':
                    delta=answer.astype('i2')-base[i].astype('i2')
                    assert np.array_equal(delta[:,:,0],delta[:,:,1]) and np.array_equal(delta[:,:,0],delta[:,:,2])
                    if i==genuine_red:
                        mask=panel[i];n=int(mask.sum())
                        event_check=dict(first_visible_physical_red=i,panel_pixels=n,pixels_with_any_rgb_difference_vs_same_frame_Photon=int(np.count_nonzero(delta[:,:,0][mask])),max_abs_luma_change=int(np.abs(delta[:,:,0][mask]).max()),max_chromatic_change=0)
        finally:legacy.filter_rgb=old
        grays[name]=gray;events[name]=records;times[name]=cost;shas[name]=hashes
    if repeat:
        write(output/('repeat-'+row[-1]+'.json'),dict(row=row,hashes=shas,timing=times,events=events));return
    rawdet=MixtureDetector();events['raw']=[rawdet(im) for im in raw]
    camera=read(case/'vision/camera.json')['frames'];assert all(d['decision']==v['decision'] for d,v in zip(events['raw'],camera,strict=True))
    kernel=ctypes.CDLL(str(LIVE/'weighted.so')).add_group;kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;kernel.restype=None
    adaptive=['L+Photon','S+Photon','F+Photon'];detectors={name:MixtureDetector() for name in adaptive}
    for name in adaptive:events[name]=[]
    for i,ct in enumerate(c):
        choices={n:previous['schedules'][n[0]][i] for n in adaptive}
        p=base[i]
        if 20 in choices.values():
            t=ct+prior.FRACTIONS*.020;linear,levels=prior.integrated(world,kernel,spec,t,*pose(t));alt=prior.sensor(linear,spec['scene_seed'],i,20,levels)
            log=prior.light.observe(alt,20)[0];long=filter_rgb(alt,np.exp(log),20)
            assert digest(long)==previous['exposure_hashes'][i][1][2]
        for n in adaptive:events[n].append(detectors[n](p if choices[n]==8 else long))
    wins=[]
    for start,w in enumerate(previous['windows']):
        sl=slice(start,start+12);tr,_,_=prior.reference_tracks(fy[start],geom[sl],x[sl],r[sl],max_depth=1.)
        keep=prior.follow_tracks(fy[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        assert keep.sum()==w['support'];vals={}
        for name in modes:
            v=None
            if keep.any():
                h,e=prior.follow_tracks(grays[name][sl],tr,2.)
                d=np.clip(np.nan_to_num(e[-1,keep]/2,nan=2.),0.,2.)
                v=[float(d.mean(dtype='f8')),float(h[-1,keep].mean())]
            vals[name]=v
        assert vals['Photon']==w['scores']['fixed8']['Photon']
        for alias,pre,post in [('RAW','fixed8','raw'),('C0','fixed8','C'),('L+Photon','L','Photon'),('S+Photon','S','Photon'),('F+Photon','F','Photon')]:vals[alias]=w['scores'][pre][post]
        wins.append(dict(first=start,support=w['support'],scores=vals))
    for alias,pre,post in [('RAW','fixed8','raw'),('C0','fixed8','C'),('L+Photon','L','Photon'),('S+Photon','S','Photon'),('F+Photon','F','Photon')]:photos[alias]=previous['photos'][pre][post]
    np.testing.assert_array_equal(photos['Photon'],previous['photos']['fixed8']['Photon'])
    write(output/('-'.join(row)+'.json'),dict(row=row,windows=wins,photos=photos,events=events,timing=times,sha=shas,first_physical_red=genuine_red,check=event_check,centers=c.tolist(),light_after=spec['light_after'],mixed=spec['light_switch_frame']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',nargs=4);p.add_argument('--out',type=Path,default=HERE/'scores');p.add_argument('--repeat',action='store_true');v=p.parse_args();generate(v.row,v.out,v.repeat)
