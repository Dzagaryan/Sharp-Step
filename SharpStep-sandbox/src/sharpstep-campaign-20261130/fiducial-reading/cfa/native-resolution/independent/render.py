"""Render held-out ordinary RGGB; independently declared print IDs and hard negative twins."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,cv2,sys,os,time,importlib.util
HERE=Path(__file__).resolve().parent
FID=HERE.parents[2]
sys.path.insert(0,str(FID))
from paths import read,write
import render_tags as rt
f=importlib.util.spec_from_file_location('rggb_adc',HERE.parents[1]/'capture.py')
adc=importlib.util.module_from_spec(f);f.loader.exec_module(adc)

def render(job):
    spec,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=spec['clip_id'];dest=HERE/'images'/key;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    file=HERE/'outcomes'/(key+'.json')
    while not file.exists():time.sleep(.8)
    outcome=read(file);ids=sorted(set(range(38,46))&set(outcome['eligible_frames']))
    if not ids:write(dest/'complete.json',dict(available=False,slots=[],status=outcome['status']));return
    rt.source=lambda _:HERE;cam=rt.scene(spec,'independent');pa,art,items=rt.boards(cam,spec,'independent',38)
    rng=np.random.default_rng(spec['scene_seed']+393801);n=0
    for j,it in enumerate(items):
        if it['absent']:continue
        if it['id']>=0:
            it['id']=int(spec['ids'][j]);art[n]=rt.pattern(rng,it['id'],False)
        elif spec['negative_twin']:
            nearest=int(rng.integers(len(rt.MEM)));code=rt.MEM[nearest].copy().ravel()
            cells=rng.choice(36,2,replace=False);code[cells]=~code[cells]
            pattern=code.reshape(6,6);assert (rt.BOOK!=pattern).sum((1,2)).min()==2
            art[n,2:8,2:8]=pattern
            it['foil_nearest']=nearest
        n+=1
    assert n==len(art)
    bank={};gt=[];times=cam.centers[ids];checks=[]
    for frame,t in zip(ids,times):
        gt.append(rt.truth(cam,t,items))
        for l,ms in [(200,12),(1000,8)]:
            rad=rt.rad(cam,t,ms,pa,art);signal=adc.sites(rad)
            raw=adc.digitize(signal,l*ms/8,[spec['seed'],frame,l,ms,938150]);bank.setdefault('raw'+str(l),[]).append(raw)
            if frame==ids[0]:
                yi,xi=np.indices(signal.shape);colors=np.array([[0,1],[1,2]])[yi%2,xi%2]
                check=np.take_along_axis(rad,colors[...,None],axis=2)[...,0]
                np.testing.assert_array_equal(adc.digitize(check,l*ms/8,[spec['seed'],frame,l,ms,938150]),raw)
                checks.append(l)
    tmp=dest/'obs.tmp.npz';np.savez(tmp,centers=times,frame_ids=ids,**bank);tmp.replace(dest/'obs.npz')
    write(dest/'truth.json',gt);write(dest/'complete.json',dict(available=True,status=outcome['status'],slots=ids,adc_checks=checks))
    print('rendered',key,len(ids),flush=True)
if __name__=='__main__':
    specs=read(HERE/'design.json')['clips']
    with ProcessPoolExecutor(2) as ex:list(ex.map(render,[(s,(26,27)[i%2]) for i,s in enumerate(specs)]))
