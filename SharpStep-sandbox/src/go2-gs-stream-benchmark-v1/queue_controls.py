"""Measure the raw, zero-guidance and gyro-guidance comparators on the same 30Hz queue."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from queue_benchmark import CORPUS,OUT,FastGSDecoder,Replay,run


class Baseline:
    def __init__(self,decoder):
        self.decoder=decoder
        self.replays={k:Replay(k) for k in ('01','09')}
        self.zero=np.zeros((5,6),np.float32)

    def input(self,key,index,name):
        return self.replays[key].predict(index,'gyro') if name=='fast_gyro' else self.zero

    def apply(self,name,raw,motion):
        if name=='raw_copy':return raw.copy()
        return self.decoder.restore(raw,motion)


if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    # Isolate benchmark consumers from one another; unrelated ongoing simulator/training jobs are recorded by host load.
    for sec in range(180):
        file=OUT/'timing-counterbalanced.json'
        if file.exists() and len(json.loads(file.read_text())['arms'])==16:break
        time.sleep(1)
    f=FastGSDecoder()
    with np.load(CORPUS/'frames/09.npz') as a:raw=a['blur_20ms']
    with np.load(CORPUS/'frames/01.npz') as a:warm=a['blur_20ms']
    result={'scope':'Two order-reversed 150-frame streams identical to main benchmark. Raw pass-through includes an explicit copy of RGB8 output (single buffer); image-only is the identical FastGS weights with zero pose; gyro from same 10Hz+20ms adapter. Real observed host load in arm rows.',
            'arms':[]}
    order=['raw_copy','fast_zero','fast_gyro']
    for rep,methods in enumerate((order,order[::-1]),1):
        for kind in methods:
            row=run(kind,'gyro' if kind=='fast_gyro' else 'image',raw,warm,None,f,None,None,Baseline(f));row['repeat']=rep
            result['arms'].append(row)
            file=OUT/'timing-control-arms.json';tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(file)
            print(rep,kind,row['dropped'],round(row['center_to_output_ms']['p95'],2),flush=True)
