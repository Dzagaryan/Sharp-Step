"""Counterbalanced real host endpoint on four predeclared compute allocations."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import cv2
import numpy as np
import torch
from core import Features,Stream,parent
from assess import model
from confirmation import DESIGN,LEVELS
from delivery import ipc
from optimized import Optimized

def connect(kind,other=()):
    r0,w1=os.pipe();r1,w0=os.pipe();local=ipc.Pipe(r0,w0)
    child=subprocess.Popen([sys.executable,str(HERE/'pipe_worker.py'),kind,str(r1),str(w1),*map(str,other)],
        pass_fds=(r1,w1),stdin=subprocess.DEVNULL,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    os.close(r1);os.close(w1);assert ipc.take(local,1)==b'R'
    return local,child

class MeteredParent:
    def __init__(self,src):
        self.src=src;self.last=0;self.calls=[]
    def process(self,*args):
        t=time.perf_counter_ns();im=self.src.process(*args);self.last=time.perf_counter_ns()-t
        self.calls.append([self.last,0,0,0]);return im

class MeteredResidual:
    def __init__(self,fold,net):
        self.front=Features(fold,True);self.meter=MeteredParent(self.front.op)
        self.front.op=self.meter;self.model=net;self.calls=[]
    @torch.inference_mode()
    def process(self,code,stamp,l,ms):
        t0=time.perf_counter_ns();base,x=self.front.frame(code,stamp,l,ms)
        data=torch.from_numpy(x).permute(2,0,1)[None].contiguous(memory_format=torch.channels_last)
        cal=data.new_tensor([[l,ms]]);t1=time.perf_counter_ns()
        out=self.model(data,cal,False)[0];t2=time.perf_counter_ns()
        rgb=out.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
        self.calls.append([self.meter.last,t1-t0-self.meter.last,t2-t1,time.perf_counter_ns()-t2]);return rgb

class Clocks:
    def __init__(self,src):
        self.src=src;self.times=[]
    def process(self,*args):
        t=time.perf_counter_ns();wall_cpu=time.process_time_ns();thread_cpu=time.thread_time_ns()
        out=self.src.process(*args)
        self.times.append([(time.perf_counter_ns()-t)/1e6,(time.process_time_ns()-wall_cpu)/1e6,(time.thread_time_ns()-thread_cpu)/1e6])
        return out

def paths():
    folds=DESIGN['folds']
    first=sorted(folds['holdout'])[0];second=sorted(folds['train'])[0]
    for group,fold,m,s in [('dev','train',first,123),('fresh','holdout',second,600),('fresh','train',first,135),
                            ('dev','train',first,636),('fresh','holdout',second,135),('fresh','train',first,600)]:
        base=HERE.parent.parent/'data/test' if group=='dev' else HERE.parent/'fresh/raw'
        yield group,fold,m,s,base/m/f'{s}.npz'

def clock(data):
    require=[e['raw_ready_to_rgb_rx_ms'] for e in data]
    return np.quantile(require,[.5,.95,.99]).tolist()

def pin(cpus):
    group=set(cpus)
    os.sched_setaffinity(0,group)
    for entry in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(entry.name),group)
        except ProcessLookupError:pass

def thread_state():
    out={}
    for entry in Path('/proc/self/task').iterdir():
        try:
            row=(entry/'stat').read_text().rsplit(')',1)[1].split()
            out[entry.name]=[int(row[11])+int(row[12]),sorted(os.sched_getaffinity(int(entry.name)))]
        except (FileNotFoundError,ProcessLookupError):pass
    return out

def host_cpu(cpus):
    observed=set(cpus)|{18,23}
    for c in cpus:
        op=Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')
        if op.is_file():
            for item in op.read_text().strip().split(','):
                begin,*end=map(int,item.split('-'))
                observed.update(range(begin,(end[0] if end else begin)+1))
    snaps={}
    for line in Path('/proc/stat').read_text().splitlines():
        name,*values=line.split()
        if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in observed:
            cp=int(name[3:]);freq=Path(f'/sys/devices/system/cpu/cpu{cp}/cpufreq/scaling_cur_freq')
            snaps[name]=dict(jiffies=list(map(int,values[:8])),khz=int(freq.read_text()) if freq.is_file() else None)
    return snaps

def main():
    ipc.connect=connect;cv2.setNumThreads(1);torch.set_num_interop_threads(1)
    quotas=[('1E',[22]),('1P',[10]),('2E',[20,22]),('2P',[8,10])]
    modes=['parent','original','optimized'];out=HERE/'records';out.mkdir(exist_ok=True)
    jobs=list((group,fold,m,s,path,l,ms) for group,fold,m,s,path in paths() for l,ms in LEVELS)
    for j,(group,fold,m,s,path,l,ms) in enumerate(jobs):
        name=f'{group}-{m}-{s}-{l}';outputs=out/name;outputs.mkdir(exist_ok=True)
        if all((outputs/f'{q}-{k}.json').is_file() for q,_ in quotas for k in modes):continue
        pin([10]);torch.set_num_threads(1);pin([10]);net=model(fold,3200,'history')
        with np.load(path) as a:
            refs={}
            for tag in ['parent','original']:
                op=Stream(fold,None if tag=='parent' else net)
                refs[tag]=np.stack([op.process(raw,t,l,ms) for raw,t in zip(a[f'raw_{l}'],a['centers'])])
        for h in range(4):
            q,cpus=quotas[(j+h)%4];pin(cpus);torch.set_num_threads(len(cpus));pin(cpus)
            for z in range(3):
                tag=modes[(j+h+z)%3];p=outputs/f'{q}-{tag}.json'
                if p.is_file():continue
                if tag=='parent':operator=MeteredParent(parent(fold))
                elif tag=='original':operator=MeteredResidual(fold,net)
                else:operator=Optimized(fold,net)
                before=Path('/proc/loadavg').read_text().strip();workers=thread_state();host=host_cpu(cpus);stage=time.monotonic_ns()
                clocks=Clocks(operator)
                rows=ipc.cycle(path,l,ms,clocks,refs['parent' if tag=='parent' else 'original'])
                after=Path('/proc/loadavg').read_text().strip();end_workers=thread_state()
                assert all(set(w[1])<=set(cpus) for w in end_workers.values())
                for r,t,active in zip(rows,operator.calls,clocks.times,strict=True):
                    r['stages_ms']=(np.array(t)/1e6).tolist()
                    r['operator_wall_ms'],r['process_active_ms'],r['main_thread_active_ms']=active
                rec=dict(group=group,fold=fold,mission=m,start=s,light=l,exposure_ms=ms,cpus=cpus,source_cpu=18,receiver_cpu=23,quota=q,order=z,
                    implementation=tag,host_load=[before,after],cpu_workers=[workers,end_workers],host_cpu=[host,host_cpu(cpus)],start_monotonic_ns=stage,rows=rows)
                tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=1)+'\n');tmp.replace(p)
                if max(r['max_lsb'] for r in rows)>1:raise RuntimeError('Inference exceeded one-LSB tolerance: '+str(p))
        print(j+1,'/',len(jobs),name,flush=True)

if __name__=='__main__':main()
