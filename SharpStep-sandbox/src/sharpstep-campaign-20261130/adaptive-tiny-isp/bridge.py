"""Generate the second validation corpus with true, already archived ordinary RAW12."""
import inspect,sys,os
from concurrent.futures import ProcessPoolExecutor
import generate
from shared import *
source=inspect.getsource(generate.prepare)
needle="    if stage=='test':\n        spec=read(D/'test/design.json')"
source=source.replace(needle,"    if stage=='bridge':\n        corpus=BASE/'mosaic-fusion/confirm';spec=read(corpus/'design.json')['clips'][i-1];seed=spec['scene_seed'];src=corpus/'motion'/(key+'.npz');starts=SAREAS\n    elif stage=='test':\n        spec=read(D/'test/design.json')")
source=source.replace("        if stage!='test':\n            with np.load(SRC", "        if stage=='bridge':\n            with np.load(corpus/'images'/key/f'{start}.npz') as ar, np.load(corpus/'labels'/key/f'{start}.npz') as lab:\n                idx=[0,5,11];std_gt=lab['sharp'][idx];std_raw=ar['raw_50'][idx];ct=ar['centers'][idx]\n        elif stage!='test':\n            with np.load(SRC")
source=source.replace("            if stage!='test':\n                norm=", "            if stage=='bridge':raw,sharp=std_raw[j],std_gt[j]\n            elif stage!='test':\n                norm=")
assert source.count("stage=='bridge'")==3
env=dict(vars(generate));exec(compile(source,'<bridge-true-raw>','exec'),env)
def worker(arg):env['prepare'](arg)
if __name__=='__main__':
    cs=[int(x) for x in sys.argv[1:]]
    with ProcessPoolExecutor(len(cs)) as pool:list(pool.map(worker,[('bridge',i,cs[(i-1)%len(cs)]) for i in range(1,16)]))
