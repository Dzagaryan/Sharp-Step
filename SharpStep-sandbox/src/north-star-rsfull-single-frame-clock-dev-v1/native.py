"""Нативный RSfull; вмешательство ограничено допуском одного реального RGB."""
import importlib.util
import os
import sys
import traceback
from unittest.mock import patch
import numpy as np
from common_clock import ROOT,FULL,schedule

sys.path.insert(0,str(FULL))
spec=importlib.util.spec_from_file_location("frozen_full_native",FULL/"native.py")
strong=importlib.util.module_from_spec(spec);spec.loader.exec_module(strong)
engine=strong.source


class ForkCamera(strong.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,"RSfull",out)
        self.branch=arm;self.latest_fork=-1
        if arm!="anchor":
            self.arrivals,self.probe,self.kprobe=schedule(route["clip_id"],arm,d)

    def steer(self,t,default):
        if self.branch=="anchor":
            return super().steer(t,default)
        start=engine.now();k=round(50*t)
        # Isaac calls the command manager once after its final applied action.
        ready=self.arrivals.get(k,[])
        # Физическая часть затвора уже закрыта: ждём только реальный вычисляемый
        # пакет. Дальнейшие такты мира для выпуска этого изображения не нужны.
        for i in ready:
            assert i in self.jobs and self.P[i]["c"]+self.P[i]["ms"]/2000<=t+1e-9
            self.jobs[i].result()
        arrived=engine.now()
        i=max((f for f in ready if f>self.latest_fork),default=None)
        target=None;feat=None;risk=None;trigger=False;copied=None
        if i is not None:
            self.latest_fork=i
            copied=np.frombuffer(self.jobs[i].result()["packet"],"u1").reshape(216,384,3).copy()
            target=engine.marker(copied)
            if target is not None:
                self.yaw=float(np.clip(-2.4*((target[0]-self.d["cx_px"])/self.d["wide_fx_px"]-self.d["angular_reference_tangent"]),-.7,.7))
            fv=self.hist.features(t,target)
            if fv is not None:
                feat=fv[0];risk=engine.probability(self.model,feat)
                if risk>=.5 and k>=self.last_start+30:self.last_start=k;trigger=True
        active=k<self.last_start+15
        suppressed=self.branch=="pc" and self.kprobe<=k<self.kprobe+15
        yaw=.25*self.yaw-.525 if active and not suppressed else self.yaw
        self.pending[k]=(dict(tick=k,sim=t,poll_host=start,control_start=start,control_end=engine.now(),
            ready_after=arrived,selected=i,released=list(ready),retired=[f for f in ready if f!=i],
            marker=target,ordinary=self.yaw,yaw=yaw,risk=risk,trigger=trigger,active=active,
            suppressed=suppressed,features=None if feat is None else feat.tolist()),copied)
        return yaw


if __name__=="__main__":
    try:
        with patch.object(strong.native,"ROOT",ROOT),patch.object(strong.native,"Camera",ForkCamera):
            strong.native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
