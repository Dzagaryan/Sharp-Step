"""Фактические приёмники датчиков/выданных команд и расчёт до настоящего 12D."""
from collections import deque
import importlib.util,json,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
from control_prediction import command_only,measured
H=Path(__file__).resolve().parent
P=H.parent/'north-star-ready-point-prospective-v1';sp=importlib.util.spec_from_file_location('previous_real_instrument',P/'native.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
now=m.m.now
class Camera(m.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'ready-affine',out);self.mode=arm.split('-')[1]
        self.sensor_fifo=deque(maxlen=32);self.command_fifo=deque(maxlen=12)
        self.sensor_log=[];self.command_log=[];self.previous_xy=None;self.previous_id=-1
        self.baseline_receive=self.telemetry;self.telemetry=self.receive
    def receive(self,t,gyro,*rest):
        self.baseline_receive(t,gyro,*rest)
        g=gyro.copy();stamp=now();packet=(t,stamp,g);self.sensor_fifo.append(packet);self.sensor_log.append(packet)
    def applied(self,t,yaw,raw):
        super().applied(t,yaw,raw)
        v=self.cmd[-1].copy();stamp=now();packet=(t,stamp,v);self.command_fifo.append(packet);self.command_log.append(packet)
    def steer(self,t,default):
        super().steer(t,default);k=round(t*50);a,rgb=self.pending[k]
        i=a['selected'];measure=a['point'];xy=None if measure is None else measure['xy'];wanted=xy
        start=now();poll=a['poll_host'];last_s=None;last_c=None
        if i is not None:
            if xy is not None:
                prev=self.previous_xy if self.previous_id+1==i else None;c=(i+.5)/30
                if self.mode in ('GI','GCI'):
                    # Only observed queues. No world, hidden frame poses, future gyro or true depth.
                    cmds=self.command_fifo if self.mode=='GCI' else ()
                    wanted=measured(self.mode,xy,prev,c,t,self.sensor_fifo,cmds,poll)
                    last_s=next((z[0] for z in reversed(self.sensor_fifo) if z[0]<=t+1e-12 and z[1]<=poll),None)
                elif self.mode=='C':wanted=command_only(xy,c,t,self.command_fifo,poll)
                if self.mode in ('GCI','C'):
                    last_c=next((z[0] for z in reversed(self.command_fifo) if z[0]<=t+1e-12 and z[1]<poll),None)
                self.yaw=float(np.clip(-2.4*((wanted[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
            else:self.yaw=0.
            self.previous_xy=xy;self.previous_id=i
        end=now();a.update(predict_start=start,predict_end=end,control_end=end,control_xy=wanted,last_sensor_native=last_s,last_command_native=last_c,ordinary=self.yaw,yaw=self.yaw)
        return self.yaw
    def finish(self):
        super().finish()
        pack={}
        for name,rows in [('gyro',self.sensor_log),('command',self.command_log)]:
            pack[name+'_native']=np.array([r[0] for r in rows]);pack[name+'_host']=np.array([r[1] for r in rows]);pack[name+'_value']=np.array([r[2] for r in rows])
        np.savez(self.out/'delivery.npz',**pack)
if __name__=='__main__':
    try:
        rid,arm,co=sys.argv[1:]
        with patch.object(m.m.base.ex,'ROOT',H),patch.object(m.m.base.ex,'Camera',Camera):m.m.base.ex.main(rid,arm,co)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
