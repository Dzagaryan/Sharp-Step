"""Numerical fidelity and per-window functional equivalence to independently generated references."""
from develop import *
from oldval import windows,get_input,encode
from concurrent.futures import ProcessPoolExecutor
import zlib
sys.path.insert(0,str(LEARN))
import evaluate_bank as ev

def lane(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1)
    cfg=json.loads((HERE/'settings.json').read_text())
    engines={m:Engine(m,cfg[m]['threads'],cfg[m]['workers']) for m in ['base_refit','rgb','detail_planes']}
    for ix,(key,st) in enumerate(list(windows())[i::4]):
        with np.load(SRC/'images'/key/f'{st}.npz') as ar:
            truth=ar['truth'];n=int(ar['n_all'])
        for l,ms in LEVELS.items():
            dest=HERE/'verify'/key/f'{st}-{l}.json';dest.parent.mkdir(exist_ok=True,parents=True)
            rp=HERE/'references'/key/f'{st}-{l}.npz'
            if dest.exists():continue
            while not rp.exists():time.sleep(.4)
            with np.load(rp) as ref:
                raw,ts,gt,_=get_input(key,st,l,ms);out={};vals={}
                for arm,engine in engines.items():
                    torch.set_num_threads(cfg[arm]['threads']);cv2.setNumThreads(1)
                    engine.reset();images=[];base=[]
                    for j,v in enumerate(raw):
                        def sink(f,s,rgb):
                            if arm=='rgb' and s=='base':base.append(rgb.copy())
                            else:images.append(rgb.copy())
                        engine.process(encode(v,'u16le'),j,l,ms,sink)
                    for tag,imgs in ([(arm,images),('base',base)] if arm=='rgb' else [(arm,images)]):
                        a=np.stack(imgs);vals[tag]=a;b=ref[tag];d=abs(a.astype('i2')-b.astype('i2'))
                        q=ev.photo_metrics(a,gt);q['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in a],truth,n)
                        r=ev.photo_metrics(b,gt);r['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in b],truth,n)
                        out[tag]=dict(n=int(d.size),n_diff=int((d>0).sum()),n_over_one=int((d>1).sum()),max=int(d.max()),fast=q,reference=r,crc=[zlib.crc32(x) for x in a])
                dest.write_text(json.dumps(out))
                op=HERE/'outputs'/key/f'{st}-{l}.npz';op.parent.mkdir(exist_ok=True,parents=True)
                # Predictions for deadline-based mixture come from a separate uncapped equivalence run.
                # Preserve actual optimized image bytes and CRC, including the first response.
                np.savez(op,**vals)
            print(key,st,l,flush=True)
    for e in engines.values():e.close()
if __name__=='__main__':
    import zlib
    with ProcessPoolExecutor(4) as p:list(p.map(lane,range(4)))
