"""Generate paired physical RAWs. All new images use a single camera and actual recorded poses."""
from pathlib import Path
import importlib.util
import numpy as np,cv2,ctypes,os,sys,json,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;B=D.parents[1]
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
sen=load(B/'cfa-independent/capture.py','real_sensor_values_sampling')
mov=load(B/'moving-scene/capture.py','paired_scene_sampling')
ref,opt=sen.ref,sen.opt
def save(p,**values):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**values);tmp.replace(p)
def render(c,mode):
    key=c['clip_id'];outcome=D/'outcomes'/(key+'.json')
    while not outcome.is_file():time.sleep(1)
    available=set(json.loads(outcome.read_text())['eligible_frames']);starts=[s for s in (38,98) if set(range(s,s+12))<=available]
    dst=D/('images' if mode=='static' else 'panels')/key;dst.mkdir(parents=True,exist_ok=True)
    if (dst/'complete.json').exists():return
    if starts:
        cam=ref.Renderer(D/'motion'/(key+'.npz'),c['scene_seed'],True);ref.area.HERE=D;ref.area.correct(cam,key);cam.call=opt.fast_sharp()
        original=cam.boxes.copy();lib=ctypes.CDLL(str(B/'moving-scene/moving.so')).add_group;lib.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;lib.restype=None
    for s in starts:
        dst_f=dst/f'{s}.npz'
        if dst_f.is_file():continue
        ts=cam.centers[np.arange(s,s+12)];pos,r=cam.poses(ts);sharp=[];depth=[];codes=[]
        if mode=='static':
            for j,t in enumerate(ts):
                sharp.append(ref.to_uint8(opt.integrated(cam,cam.poses,t,0)))
                cam.paint(pos[j],r[j]);depth.append(cam.depth.copy())
                photons=opt.integrated(cam,cam.poses,t,20)
                assert np.isfinite(photons).all() and 0<=photons.min() and photons.max()<=1.00001
                mosaic=np.empty((216,384),'f8')
                for y,x,ch in sen.SITES:mosaic[y::2,x::2]=photons[y::2,x::2,ch]
                rng=np.random.default_rng(np.random.SeedSequence([c['seed'],s+j,50,20,35321]));codes.append(sen.charge_adc(mosaic,125,rng))
            depth=np.stack(depth);truth,n=ref.anchors(sharp[0],depth,pos,r)
            save(D/'labels'/key/f'{s}.npz',sharp=sharp,depth=depth,truth=truth,n_all=n)
            save(dst_f,raw_50=codes,centers=ts)
        else:
            box=mov.initial_box(cam,pos[0],r[0]);rates=(0.,1.2*(1 if (int(key)+(s==98))%2 else -1));bank={}
            for j,t in enumerate(ts):
                for i,speed in enumerate(rates):
                    val=mov.integrated(lib,cam,original,box,t,ts[0],speed,0);bank.setdefault(f'sharp_{i}',[]).append(ref.to_uint8(val))
                    cam.boxes[:]=mov.box_at(original,box,t,ts[0],speed);cam.paint(pos[j],r[j])
                    bank.setdefault(f'depth_{i}',[]).append(cam.depth.copy());bank.setdefault(f'ids_{i}',[]).append(cam.ids.copy());cam.boxes[:]=original
                if not j:np.testing.assert_array_equal(bank['sharp_0'][0],bank['sharp_1'][0])
                a,b=[mov.integrated(lib,cam,original,box,t,ts[0],speed,20) for speed in rates]
                one,two=mov.paired(a,b,50,20,np.random.default_rng(np.random.SeedSequence([c['seed'],s,j,50,11795])))
                for i,v in enumerate((one,two)):bank.setdefault(f'raw_{i}',[]).append(v)
            save(dst_f,**bank,centers=ts,pos=pos,rot=r,world_displacement_direction=cam.basis[:,1],rates=rates)
    ref.write_json(dst/'complete.json',dict(clip=key,windows=starts,mode=mode))
def main():
    import multiprocessing as mp
    cpus=tuple(map(int,sys.argv[2:]));mode=sys.argv[1]
    cases=json.loads((D/'design.json').read_text())['clips'];cases=cases if mode=='static' else cases[:15]
    q=mp.Queue()
    for c in cpus:q.put(c)
    global init_worker,run_task
    def init_worker():os.sched_setaffinity(0,{q.get()});cv2.setNumThreads(1)
    # A top-level callable via starmap avoids serialization of a nested wrapper.
    with ProcessPoolExecutor(len(cpus),initializer=init_worker) as p:list(p.map(render,cases,[mode]*len(cases)))
if __name__=='__main__':main()
