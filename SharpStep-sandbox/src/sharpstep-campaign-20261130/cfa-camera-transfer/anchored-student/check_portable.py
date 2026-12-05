"""Run extracted code outside the project against actual input bytes and frozen frame outputs."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import numpy as np
from assess import model
from core import HERE,Stream
from confirmation import DESIGN,LEVELS,save_json
from build_portable import ARCHIVE


def main():
    maximum=0;optimized_maximum=0;optimized_changed=0;count=0;stream_count=0;bad=0;gap=0
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(ARCHIVE) as ar:
            ar.extractall(td,filter='data')
        sys.path.insert(0,td)
        api=importlib.import_module('camera_residual');api.configure_cpu(1)
        for fold,other in [('train','holdout'),('holdout','train')]:
            m=sorted(DESIGN['folds'][other])[0]
            net=model(fold,3200,'history')
            for start in [135,600]:
                with np.load(HERE/'fresh/raw'/m/f'{start}.npz') as ar:
                    ts=ar['centers']
                    for l,ms in LEVELS:
                        buyer=api.CameraResidual(fold);fast=api.CameraResidual(fold,'optimized');ref=Stream(fold,net);raw=ar[f'raw_{l}']
                        for code,t in zip(raw,ts):
                            a=buyer.process(code,t,l,ms);b=ref.process(code,t,l,ms)
                            diff=np.abs(a.astype('i2')-b);fast_diff=np.abs(fast.process(code,t,l,ms).astype('i2')-b)
                            optimized_maximum=max(optimized_maximum,int(fast_diff.max()));optimized_changed+=int((fast_diff!=0).sum())
                            maximum=max(maximum,int(diff.max()));count+=a.size
                        try:buyer.process(raw[-1],ts[-1],l,ms)
                        except ValueError:bad+=1
                        else:raise ValueError('a duplicate exposure center entered twice')
                        buyer.reset();first=buyer.process(raw[0],0.,l,ms)
                        later=buyer.process(raw[1],.5,l,ms)
                        buyer.reset();assert np.array_equal(first,buyer.process(raw[0],0.,l,ms))
                        assert np.array_equal(later,buyer.process(raw[1],.1,l,ms))
                        gap+=1;stream_count+=1
                print(fold,start,flush=True)
        for sample in [raw[0][:-1],raw[0].astype('u1'),np.full((216,384),4100,'u2')]:
            try:buyer.process(sample,2.,l,ms)
            except ValueError:bad+=1
            else:raise ValueError('invalid RAW accepted')
    assert maximum==0 and optimized_maximum<=1 and count==144*216*384*3 and gap==12 and bad==15
    save_json(HERE/'portable-check.json',dict(archive=ARCHIVE.name,sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
      streams=stream_count,frames=144,channels=count,max_lsb=maximum,optimized_max_lsb=optimized_maximum,optimized_changed=optimized_changed,rejected_inputs=bad,gap_checks=gap))

if __name__=='__main__':main()
