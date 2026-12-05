"""Score the separately fitted RGB-only network trained with the hard-motion schedule."""
import json
import numpy as np
import torch
from experiment import HERE, CORPUS, RUNS, Restorer, restore, metrics, save

def main():
    net=Restorer().eval()
    net.load_state_dict(torch.load(HERE/'rapid_blind.pt',weights_only=True))
    for name in ['test','noisy']:
        rows=json.loads((HERE/f'{name}-frames.json').read_text())
        for group in sorted({r.get('clip',r['route']) for r in rows}):
            selected=[r for r in rows if r.get('clip',r['route'])==group]
            loc=CORPUS/'frames' if name=='test' else RUNS/'north-star-preview-shape-confirm-v1/images'
            with np.load(loc/f'{group}.npz') as z:
                if name=='test': raw,sharp=z['blur_20ms'],z['target']
                for r in selected:
                    f=r['frame']
                    img,ref=(raw[f],sharp[f]) if name=='test' else (z[f'raw_{f}_20'],z[f'sharp_{f}'])
                    out=restore(net,img,np.zeros((5,6)),0. if name=='test' else .02)
                    r['metrics']['rapid_blind']=metrics(out,ref)
        save(f'{name}-matched.json',rows)

if __name__=='__main__': main()
