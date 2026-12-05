from pathlib import Path
import cv2
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
import torch
from evaluate_bank import FastRestore,output
from cfa import HERE,LEVELS,stream,to8

DRIVER=r"""
import json
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from raw_camera import RawCamera
root=Path(__file__).resolve().parent
os.sched_setaffinity(0,{0,2});torch.set_num_threads(2);cv2.setNumThreads(1)
camera=RawCamera();timing=[];bad=0;worst=0;values=0;identical8=True;checks=0
for path in sorted(root.glob('input-*.npz')):
    with np.load(path) as a:
        raw=a['raw'];expect=a['expected'];times=a['centers'];l,ms=a['settings'].tolist();camera.reset()
        images=[]
        for i,(r,t) in enumerate(zip(raw,times)):
            tic=time.perf_counter_ns();rgb=camera.process(r,float(t),l,ms);elapsed=(time.perf_counter_ns()-tic)/1.e6
            timing.append([l,i,elapsed]);images.append(rgb)
            if i==4:
                try:
                    camera.process(r,float(t),l,ms)
                except ValueError:
                    checks+=1
                else:
                    raise RuntimeError('Duplicate time accepted')
        arr=np.stack(images)
        d=abs(arr.astype('i2')-expect);worst=max(worst,int(d.max()));bad+=int(np.sum(d!=0));values+=d.size
        camera.reset()
        for i,(r,t) in enumerate(zip(raw,times)):
            rr=np.rint((r.astype('f4')-128)*(255./3840)).clip(0,255).astype('u1')
            identical8=identical8 and np.array_equal(camera.process(rr,float(t),l,ms),arr[i])
camera.reset()
for field,args in [('late',(np.zeros((216,383),'u2'),0,50,20)),('range',(np.full((216,384),4100,'u2'),0,50,20)),('zero',(np.zeros((216,384),'u2'),0,0,20))]:
    try:camera.process(*args)
    except ValueError:checks+=1
    else:raise RuntimeError('Invalid argument accepted '+field)
result=dict(values=values,changed=bad,max_lsb=worst,raw8_identical=bool(identical8),negative_checks=checks,frame_times=timing)
(root/'verification.json').write_text(json.dumps(result,allow_nan=False))
"""
def main():
    np.random.seed(123);cv2.setNumThreads(1);torch.set_num_threads(2)
    root=HERE.parent/'cfa-independent';model=FastRestore().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(HERE/'weights/cfa/step-4000.pt',map_location='cpu',weights_only=True))
    cases=json.loads((root/'design.json').read_text())['clips'][::5]
    archive=HERE/'sharpstep-rggb-cpu.tar.gz'
    with tempfile.TemporaryDirectory() as t:
        temp=Path(t)
        with tarfile.open(archive) as ar:
            for info in ar:
                q=Path(info.name)
                if q.is_absolute() or '..' in q.parts or not info.isfile() or q.parts[0]!='raw_camera':
                    raise RuntimeError(q)
                dest=temp/q;dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(ar.extractfile(info).read())
        for i,case in enumerate(cases):
            key=case['clip_id'];start=(38,98)[i%2]
            with np.load(root/'images'/key/f'{start}.npz') as ar:
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}'];r8=to8((raw.astype('f4')-128)*(255./3840));_,aware=stream(r8,l,ms)
                    v=output(model,aware,l,ms,'video')
                    np.savez(temp/f'input-{key}-{l}.npz',raw=raw,centers=ar['centers'],settings=[l,ms],expected=v)
        (temp/'driver.py').write_text(DRIVER)
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
        subprocess.run([sys.executable,'-I',str(temp/'driver.py')],cwd=temp,env=env,check=True)
        report=json.loads((temp/'verification.json').read_text());times=np.asarray(report.pop('frame_times'))
    assert report['max_lsb']<=1 and report['raw8_identical'] and report['changed']/report['values']<1e-4 and report['negative_checks']==21
    report.update(frames=len(times),windows=len(cases),doses=len(LEVELS),worlds=[q['clip_id'] for q in cases],cpu=[0,2],warm_frames=int((times[:,1]>0).sum()),
        warm_p50_p95_p99_ms=np.percentile(times[times[:,1]>0,2],[50,95,99]).tolist(),cold_p50_p95_ms=np.percentile(times[times[:,1]==0,2],[50,95]).tolist(),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (HERE/'portable-results.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':
    main()
