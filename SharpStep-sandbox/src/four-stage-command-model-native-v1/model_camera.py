"""Only the estimator is exchanged; capture, spatial POST and actuator remain common."""
import importlib.util
from pathlib import Path
import time
import numpy as np
from partial_camera import Camera as Rows,source
from streams import DIMS,predict_received
from gyro import predict_physical_gyro_received
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('command_model_frozen',H.parent/'four-stage-command-model-v2/models.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
NAMES=('body','target')

class Camera(Rows):
    def __init__(self,d,route,arm,out):
        self.estimator_label=arm
        self.command_head=module.CommandModel('mlp30' if arm=='A-MLP' else 'old') if arm.startswith('A-') else None
        self.estimator_log=[];self.packets={k:[] for k in DIMS}
        super().__init__(d,route,'B-rows',out)
        self.mode=arm[0]
        if self.mode=='A':del self.telemetry

    def issued(self,t,cmd,target):
        super().issued(t,cmd,target)
        for k in NAMES:self.packets[k].append(self.buffers[k][-1])

    def receive(self,t,gyro,acc,q,dq,contacts):
        super().receive(t,gyro,acc,q,dq,contacts)
        for k in ('imu','enc','contact'):
            row=self.buffers[k][-1] if self.buffers[k] else None
            if row and row[0]==t:self.packets[k].append(row)

    def snapshot(self,ready,epoch):
        start=time.monotonic_ns();c0=time.thread_time_ns()
        needed=NAMES if self.mode=='A' else DIMS.keys()
        with self.guard:rows={k:list(self.buffers[k])[-95:] for k in needed}
        src={};latest={}
        for key,records in rows.items():
            if records:
                tm,host,values=zip(*records)
                tm=np.asarray(tm);h=np.maximum(np.asarray(host)-self.epoch,tm)
                n=np.searchsorted(h,ready,side='right')
                if n:
                    src[key]=(tm[:n],h[:n],np.asarray(values[:n]));latest[key]=[float(tm[n-1]),float(h[n-1])]
                    continue
            src[key]=(np.empty(0),np.empty(0),np.empty((0,DIMS[key])))
        begin=time.monotonic_ns();icpu=time.thread_time_ns()
        if self.mode=='A':twist=self.command_head.batch(src,np.array([ready]),np.array([epoch]))[0]
        elif self.estimator_label=='B-stock':twist=predict_received('B',ready,epoch,src,self.w)
        else:twist=predict_physical_gyro_received('B',ready,epoch,src)
        infcpu=time.thread_time_ns()-icpu;end=time.monotonic_ns()
        self.estimator_log.append(dict(cut=ready,center=epoch,begin=start,end=end,predict_ns=end-begin,
                                  infer_cpu_ns=infcpu,total_cpu_ns=time.thread_time_ns()-c0,twist=twist.tolist()))
        return twist,latest

    def finish(self):
        super().finish();source.write(self.out/'estimator.json',self.estimator_log)
        out={}
        for k,rows in self.packets.items():
            if rows:
                ts,hh,v=zip(*rows);out[k+'_t']=ts;out[k+'_h']=np.maximum(ts,np.asarray(hh)-self.epoch);out[k+'_v']=v
        np.savez(self.out/'received.npz',**out)
