from pathlib import Path
import sys,os,time,json,argparse
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from operating import *
from work import met
D=Path(__file__).resolve().parent
import importlib.util
sp=importlib.util.spec_from_file_location('external_moving_image_labels',B/'moving-scene/evaluate.py')
moving=importlib.util.module_from_spec(sp);sp.loader.exec_module(moving)
def evaluate(c,mode):
    global net,post
    cv2.setNumThreads(1);raw.torch.set_num_threads(1)
    if 'net' not in globals():net=fx.iv.load_small()['cfa'];post=raw.post_weights()
    k=c['clip_id'];src=D/('images' if mode=='static' else 'panels')/k
    while not (src/'complete.json').is_file():time.sleep(1)
    with np.load(D/'motion'/(k+'.npz')) as z:sens=sensor_history(z)
    starts=raw.rd(src/'complete.json')['windows']
    for start in starts:
        out=D/('scores' if mode=='static' else 'panel-scores')/k/f'{start}.json'
        if out.is_file():continue
        with np.load(src/f'{start}.npz') as ar:
            ts=ar['centers']
            if mode=='static':
                outputs,cost,ages=predict(sens,ar['raw_50'],ts,net,post)
                with np.load(D/'labels'/k/f'{start}.npz') as lab:
                    values={m:met(v,lab) for m,v in outputs.items()}
                    record=dict(result=values,anchors=int(lab['n_all']),timing=cost,age_ms=(1000*np.asarray(ages)).tolist())
            else:
                record={}
                for i in (0,1):
                    outputs,cost,ages=predict(sens,ar[f'raw_{i}'],ts,net,post,['base','post-visual','rgb-past','raw-past','dis','half-direct','fixed4','sweep'])
                    sharp,dep,ids=ar[f'sharp_{i}'],ar[f'depth_{i}'],ar[f'ids_{i}'];pos,rot=ar['pos'],ar['rot']
                    fg=ids==5;new=moving.disoccluded(pos,rot,dep,ids)
                    regions=dict(full=np.ones_like(fg),panel=fg,background=~fg,newly_visible=new)
                    tr={label:moving.field_tracks(sharp,dep,ids,pos,rot,ts,ar['world_displacement_direction'],ar['rates'][i],flag) for label,flag in [('panel',True),('background',False)]}
                    values={}
                    for m,frames in outputs.items():
                        tracks={}
                        for label,(truth,initial,n) in tr.items():
                            metric=fx.iv.ev.previous.measure_trajectories([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in frames],truth,n)['standard']['all'] if n else {}
                            tracks[label]=dict(initial=initial,n=n)|metric
                        values[m]=dict(regions=moving.score_image(frames,sharp,regions),tracks=tracks)
                    record[str(i)]=dict(result=values,rate=float(ar['rates'][i]),n_pixels=fg.size,panel_pixels=int(fg.sum()),new_pixels=int(new.sum()))
        raw.wr(out,record)
if __name__=='__main__':
    import multiprocessing as mp
    a=argparse.ArgumentParser();a.add_argument('stage');a.add_argument('cores',type=int,nargs='+');arg=a.parse_args();q=mp.Queue()
    for c in arg.cores:q.put(c)
    def pin():os.sched_setaffinity(0,{q.get()})
    cases=raw.rd(D/'design.json')['clips'];cases=cases if arg.stage=='static' else cases[:15]
    with ProcessPoolExecutor(len(arg.cores),initializer=pin) as pool:list(pool.map(evaluate,cases,[arg.stage]*len(cases)))
