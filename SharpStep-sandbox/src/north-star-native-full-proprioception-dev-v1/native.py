import sys,json,os,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'north-star-wide-adc-servo-integration-dev-v1'
sys.path.insert(0,str(BASE))
import camera as source
import importlib.util
s=importlib.util.spec_from_file_location('source_native',BASE/'native.py');native=importlib.util.module_from_spec(s);s.loader.exec_module(native)
from ingress import Ingress
class Camera(source.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'base8',out);self.arm=arm;self.hist=Ingress(arm)
        del self.telemetry
        if self.hist.sensors is not None:self.telemetry=self.hist.sensors.push
        model=json.loads((H.parent/'north-star-full-proprioception-forecast-dev-v1/models.json').read_text())[arm]
        self.model={k:np.array(v) for k,v in model.items()}
    def steer(self,t,default):
        start=source.now();value=super().steer(t,default);end=source.now();k=round(t*50)
        self.pending[k][0].update(control_start=start,control_end=end)
        return value
    def applied(self,t,yaw,raw):
        stamp=source.now();k=round(t*50);entry,rgb=self.pending[k];issued,body,joint=self.current
        assert abs(yaw-entry['yaw'])<1e-7
        if self.hist.commands is not None:self.hist.commands.push(t,issued,body,joint)
        self.motor.append(dict(entry,issued_host=issued,applied_host=stamp))
        self.act.append(raw.copy());self.cmd.append(body);self.joint.append(joint)
        if rgb is not None:
            i=entry['selected'];p=self.jobs[i].result();self.rgb.append((i,rgb));self.observed[i]=dict(source=i,ack_native_s=t,ack_host_s=stamp,available_host=source.now(),log_estimate=p['log_estimate'],ms=p['exposure_ms'])
    def finish(self):
        super().finish();source.write(self.out/'ingress.json',dict(arm=self.arm,has_sensor_callback=hasattr(self,'telemetry'),
            telemetry_invocations=self.hist.sensors.count if self.hist.sensors is not None else 0,command_copies=self.hist.commands.count if self.hist.commands is not None else 0,
            lookups=self.hist.log))
if __name__=='__main__':
    try:
        with patch.object(native,'ROOT',H),patch.object(native,'Camera',Camera):native.main(*sys.argv[1:])
    except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
