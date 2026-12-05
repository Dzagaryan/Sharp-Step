"""Two successive observations of the same visible image component at the actor clock."""
import math

class CentroidVelocity:
    def __init__(self):
        self.last = None

    def step(self, frame, measurement, center_host, actor_host):
        result = dict(source=frame, previous=None, center_host=center_host, actor_host=actor_host,
                      horizon_ms=None, dt_ms=None, raw=None, predicted=None, correction=[0.,0.], state='missing')
        if measurement is None or center_host is None or not math.isfinite(center_host) or not math.isfinite(actor_host):
            self.last=None
            if measurement is not None:
                result.update(raw=list(measurement[:2]),predicted=list(measurement[:2]),state='clock')
            return result
        u,v,area=measurement
        result.update(raw=[u,v],predicted=[u,v],state='cold')
        horizon=actor_host-center_host
        result['horizon_ms']=1000*horizon
        previous=self.last
        self.last=(frame,u,v,area,center_host)
        if not (0<=horizon<=.050):
            self.last=None
            result['state']='clock'
            return result
        if previous is None:return result
        prev,x,y,oldarea,oldcenter=previous
        duration=center_host-oldcenter
        result.update(previous=prev,dt_ms=1000*duration)
        if frame!=prev+1 or not (0<duration<=.070):
            result['state']='gap'
            return result
        if not (.5<=area/oldarea<=2.) or math.hypot(u-x,v-y)>48:
            result['state']='association'
            return result
        dx=max(-16.,min(16.,(u-x)*horizon/duration))
        dy=max(-16.,min(16.,(v-y)*horizon/duration))
        if not (0<=u+dx<=383 and 0<=v+dy<=215):
            result['state']='outside'
            return result
        result.update(predicted=[u+dx,v+dy],correction=[dx,dy],state='used')
        return result
