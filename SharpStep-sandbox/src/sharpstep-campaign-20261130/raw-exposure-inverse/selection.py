"""Full-PSNR selection only on the assigned twenty worlds; independent identical menu for each path."""
from pathlib import Path
import json, hashlib
import numpy as np
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def main():
    windows=[read(D/'dev'/f'{i:04d}'/f'{j}.json') for i in range(1,21) for j in (38,98)]
    names=list(windows[0]['curves']);scores={k:np.mean([w['curves'][k] for w in windows],axis=0) for k in names}
    idx={k:int(np.argmax(v)) for k,v in scores.items()}
    avg={k:float(scores[k][i]) for k,i in idx.items()};avg.update({k:float(np.mean([w['result'][k]['db'] for w in windows])) for k in windows[0]['result']})
    baselist=list(windows[0]['result'])
    best=lambda options:max(options,key=avg.get)
    families={}
    for stream in ('one','four'):
        paths=lambda nam:[stream+'/'+s for s in nam.split()]
        families[stream]=dict(inertial=best(paths('gyro command legs')),visual=best(paths('instant visual')),
            strong=best(baselist+paths('instant visual')),oracle=stream+'/oracle',prior_best=best(baselist))
    cfg=dict(worlds=list(range(1,21)),windows=[38,98],index=idx,points=[None]+[[l,n,s] for l in (.75,3.) for n in (1,3) for s in (.25,.60,1.)],rgb_db=avg,comparisons=families)
    (D/'selection.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':main()
