import argparse,ctypes,sys
from pathlib import Path
import cv2,numpy as np
from gain import Controller,sensor_counts,convert
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;PRE=RUNS/'north-star-variable-light-command-optics-v1'
sys.path.insert(0,str(PRE));from common import LIVE,read,write,load,digest
old=load('frozen_optics',PRE/'score.py')
sys.path.insert(0,str(RUNS/'north-star-visual-stop-mixture-v1'));from mixture import MixtureDetector
cv2.setNumThreads(1)
def dbp(a,b):
    e=(a.astype('f4')-b.astype('f4'))**2
    v=[float(x.mean(dtype='f8')) for x in (e,e[8:-8,8:-8])]
    return [float(10*np.log10(255**2/x)) if x else None for x in v]
def evaluate(row,folder):
    path='-'.join(row);case=LIVE/'cases'/path;old_scores=read(PRE/'scores'/(path+'.json'))
    spec=next(s for s in read(LIVE/'design.json')['clips'] if s['clip_id']==row[0]);center=np.array(old_scores['centers']);pose,*_=old.motion(case,center);pos,rot=pose(center)
    world=old.LampWorld(spec['scene_seed'],row[-1],spec['signal_s'])
    target=read(HERE/'calibration.json')['q90_green']
    kernel=ctypes.CDLL(str(LIVE/'weighted.so')).add_group;kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;kernel.restype=None
    devices=['ideal','fixed','auto'];rules=['F8','L'];post=['raw','Photon','known'];controls={f'{d}-{s}':Controller(d,s,target,old.light,old.MODEL) for d in devices for s in rules}
    methods=[f'{k}/{m}' for k in controls for m in post if m!='known' or not k.startswith('ideal')]
    detectors={k:MixtureDetector() for k in methods};grays={k:[] for k in methods};frames={k:[] for k in controls};measures={k:[] for k in methods};events={k:[] for k in methods}
    sharpgray=[];depth=[];ev=read(case/'acquisition-evidence.json');camera=read(case/'vision/camera.json')['frames']
    for i,c in enumerate(center):
        choices={k:v.prepare(i,c) for k,v in controls.items()}
        world.view.atlas=world.atlas['stop' if row[-1]=='stop' and c>=spec['signal_s'] else 'go'];world.view.paint(pos[i],rot[i]);clean_center=world.view.linear.copy();sharp=old.to_uint8(clean_center)
        sharpgray.append(cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY));depth.append(world.view.depth.copy())
        true_level=spec['light_before'] if c<spec['light_switch_s'] else spec['light_after'];cache={}
        # Both exposure integrals exist only in the simulated instrument and verifier, not in the policy.
        for ms in (8,20):
            times=c+old.FRACTIONS*(ms/1000);linear,levels=old.integrated(world,kernel,spec,times,*pose(times))
            assert digest(linear)==old_scores['exposure_hashes'][i][int(ms==20)][0]
            shot,noise,dose=sensor_counts(linear,spec['scene_seed'],i,ms,levels);cache[ms]=(shot,noise,dose,int(np.count_nonzero(shot>=16383)))
            assert digest(convert(shot,noise,dose,None))==old_scores['exposure_hashes'][i][int(ms==20)][1]
        generated={}
        for k,ctrl in controls.items():
            ms,white,trace=choices[k];shot,noise,dose,capacity=cache[ms];display_white=dose if white is None else white
            assert trace['lock']<c-ms/2000
            if (ms,white) not in generated:
                raw=convert(shot,noise,dose,white);log,green=old.light.observe(raw,ms)
                out={'raw':raw,'Photon':old.filter_rgb(raw,np.exp(log),ms)}
                if white is not None:out['known']=old.filter_rgb(raw,white*8/ms,ms)
                if abs(display_white-true_level*ms/8)<1e-10:sharp_command=sharp
                else:sharp_command=np.rint(np.clip(np.minimum(clean_center.astype('f8')*(true_level*ms/8),16383)/display_white,0.,1.)*255).astype('u1')
                generated[(ms,white)]=(out,log,sharp_command)
            out,log,ref=generated[(ms,white)];raw=out['raw']
            if ctrl.device=='ideal':
                assert ms==(old_scores['schedules']['fixed8' if ctrl.shutter=='F8' else 'L'][i])
                assert digest(raw)==old_scores['exposure_hashes'][i][int(ms==20)][1] and digest(out['Photon'])==old_scores['exposure_hashes'][i][int(ms==20)][2]
            used=ctrl.accept(i,c,ms,white,log,raw)
            hist=np.bincount(raw.ravel(),minlength=256)/raw.size
            frames[k].append(dict(**used,trace=trace,physical_fullwell_channels=capacity,output_zero=float(hist[0]),output_255=float(hist[-1]),low=float(hist[:5].sum()),high=float(hist[251:].sum()),eval_true_white=dose))
            for m,rgb in out.items():
                key=k+'/'+m;grays[key].append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY));measures[key].append([*dbp(rgb,sharp),*dbp(rgb,ref)]);events[key].append(detectors[key](rgb))
        if i in (1,45,100):
            # Each truncated reconstruction only receives the branch's own statistics; perturb all later and simulator fields by omission.
            for k,ctrl in controls.items():
                cp=Controller(ctrl.device,ctrl.shutter,target,old.light,old.MODEL)
                cp.history=[dict(r) for r in ctrl.history[:-1]];cp.head.history=list(ctrl.head.history[:-1]);assert cp.prepare(i,c)==choices[k]
    windows=[]
    for first,w in enumerate(old_scores['windows']):
        sl=slice(first,first+12);tr,_,_=old.reference_tracks(sharpgray[first],np.asarray(depth[sl]),pos[sl],rot[sl],max_depth=1.);keep=old.follow_tracks(sharpgray[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        assert keep.sum()==w['support'];values={}
        for k in methods:
            v=None
            if keep.any():
                h,e=old.follow_tracks(grays[k][sl],tr,2.)
                v=[float(np.clip(np.nan_to_num(e[-1,keep]/2,nan=2),0.,2.).mean(dtype='f8')),float(h[-1,keep].mean())]
            values[k]=v
        for dev,oldkey in [('ideal-F8','fixed8'),('ideal-L','L')]:
            for m in ['raw','Photon']:assert values[dev+'/'+m]==w['scores'][oldkey][m]
        windows.append(dict(first=first,support=w['support'],scores=values))
    for dev,oldkey in [('ideal-F8','fixed8'),('ideal-L','L')]:
        for m in ['raw','Photon']:np.testing.assert_array_equal(np.array(measures[dev+'/'+m])[:,:2],old_scores['photos'][oldkey][m])
    write(folder/(path+'.json'),dict(row=row,target_q90=target,centers=center.tolist(),switch=spec['light_switch_s'],mixed=spec['light_switch_frame'],before=spec['light_before'],after=spec['light_after'],frames=frames,photo=measures,events=events,windows=windows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',nargs=4);p.add_argument('--out',type=Path,required=True);a=p.parse_args();evaluate(a.row,a.out)
