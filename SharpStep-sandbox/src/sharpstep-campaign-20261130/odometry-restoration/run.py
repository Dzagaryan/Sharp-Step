from concurrent.futures import ProcessPoolExecutor
import argparse
from restore import *
def mainlane(arg):
    i,phase=arg;bind(i)
    kin=read(HERE/'fk.json')
    par=np.array(kin['params']);th=kin['threshold_n']
    train=phase=='calibrate'
    fixed=2. if train else read(HERE/'selected.json')['depth_m']
    rows=specs()[:5] if train else specs()[30:45]
    for spec in rows[i::4]:
        key=spec['clip_id']
        for start in (38,98):
            src=HERE/'data'/key/f'{start}.npz'
            while not src.exists():time.sleep(.4)
            for l,ms in (LIGHTS[:1] if train else LIGHTS):
                out=HERE/phase/key/f'{start}-{l}.json'
                if not out.exists():write(out,process(spec,start,l,ms,train,par,th,fixed))
        print(phase,key,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    with ProcessPoolExecutor(4) as pool:list(pool.map(mainlane,[(i,phase) for i in range(4)]))
    if phase=='calibrate':
        rows=[read(p) for p in (HERE/phase).glob('*/*.json')]
        assert len(rows)==10
        scores={d:float(np.mean([r['methods'][f'fixed{d}']['four'][0] for r in rows])) for d in (1,2,4,8)}
        write(HERE/'selected.json',dict(depth_m=max(scores,key=scores.get),train_psnr=scores))
