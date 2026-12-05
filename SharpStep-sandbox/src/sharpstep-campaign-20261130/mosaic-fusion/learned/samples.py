from scorer import *
import json,os,hashlib,time
from concurrent.futures import ProcessPoolExecutor
from cfa import LEVELS,mosaic
SRC=BASE/'causal-frame-fusion/independent'
def read(p):return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda u:u.item())+'\n');t.replace(p)
def lane(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i]});cv2.setNumThreads(1);torch.set_num_threads(1);model=frozen_base()
    for spec in read(SRC/'design.json')['clips'][:30][i::4]:
        key=spec['clip_id'];dest=HERE/'patches'/key;dest.mkdir(exist_ok=True,parents=True)
        if (dest/'complete.json').exists():continue
        output={k:[] for k in ['common','raw','rgb','target','meta']}
        for start in read(SRC/'images'/key/'complete.json')['windows']:
            with np.load(SRC/'images'/key/(str(start)+'.npz')) as file:
                target=file['sharp'][-12:]
                for l,ms in LEVELS:
                    rnd=np.random.default_rng([475361,int(key),int(start),l]);maker=Inputs(model)
                    for j,im in enumerate(file[f'raw_{l}_{ms}'][-12:]):
                        comm,s,v=maker.update(mosaic(im),l,ms)
                        for _ in range(12):
                            x=int(rnd.integers(87))*4;y=int(rnd.integers(45))*4
                            sl=np.s_[y:y+40,x:x+40]
                            for tag,a in [('common',comm),('raw',s),('rgb',v),('target',target[j])]:output[tag].append(a[sl].copy())
                            output['meta'].append([l,ms])
        for k,arr in output.items():np.save(dest/(k+'.npy'),np.array(arr))
        write(dest/'complete.json',dict(route=key,n=len(output['meta'])));print(key,len(output['meta']),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane,range(4)))
