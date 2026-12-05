import json
import os
from pathlib import Path
import sys
import traceback
from native import base,H,ROOT
def run(dst,design,key,mode):
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    import isaaclab.envs as envs
    import motions_isaac
    from unittest.mock import patch
    from types import SimpleNamespace
    import numpy as np
    from runtime import OpticalInput,ORDER
    torch.set_num_threads(1)
    s=next(v for v in json.loads(design.read_text())['clips'] if v['clip_id']==key);payload=s['packet'];b=payload['apply_sim_s']
    old=float(np.interp(b-.02,np.array(s['command_waypoints'])[:,0],np.array(s['command_waypoints'])[:,3]))
    u=payload['yaw_rad_s'];bad=0. if np.isclose(u,old,atol=.01) else (-old if abs(u)<.01 else old)
    class Native(base.Recorder):
        def __init__(self):
            super().__init__(payload);self.opt=OpticalInput(s);self.tele=[];self.source=[];self.derived=None
            self.late=base.Wire(payload);self.wrong=base.Wire(dict(payload,yaw_rad_s=bad))
        def telemetry(self,t,*args):
            self.tele.append((t,*args));super().telemetry(t,*args)
        def sample(self,t,pos,quat,gyro):
            self.source.append((t,pos,quat));super().sample(t,pos,quat,gyro)
            if abs(t-(b-.065))<1.e-8:
                assert not self.bus.events
                self.opt.commit(t,self.source)
            for w,lower in [(self.late,b),(self.wrong,payload['issued_sim_s']+.005)]:
                w.publish(t)
                if t+1e-8>=lower:w.receive('observer',t)
        def steer(self,t,request):
            actual=super().steer(t,request)
            if abs(t-(b-.020))>1e-8:return actual
            assert self.derived is None
            votes,meta=self.opt.act(t,actual,self.source,self.tele,self.bus.history['observer'][0],self.wrong.history['observer'][0],None if not self.late.history['observer'] else self.late.history['observer'][0])
            if mode in ('zero','minus','plus'):
                commanded={'zero':0.,'minus':-.30,'plus':.30}[mode]
                v=next((a for a in ORDER if votes[a]==commanded),'unselected_authority')
                trim=votes[v] if v!='unselected_authority' else commanded
            else:v=mode;trim=votes[v]
            self.derived=dict(t=t,base=actual,delta=trim,driver=v,lane=mode,votes=votes,**meta)
            return actual+trim
    rec=Native();original=envs.ManagerBasedRLEnv
    def factory(cfg):rec.env=original(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',factory):
        motions_isaac.collect(SimpleNamespace(clip=key,output=dst/'physics',design=design,assets=ROOT/'assets/go2-rough'),rec)
    rec.finish(dst);assert rec.derived and len(rec.late.history['observer'])==len(rec.wrong.history['observer'])==1
    for other in (rec.late,rec.wrong):
        for pair in other.fds.values():
            for fd in pair:os.close(fd)
    (dst/'fault-wire.json').write_text(json.dumps(dict(wrong=rec.wrong.events,late=rec.late.events),indent=1)+'\n')
    np.savez_compressed(dst/'optical-prefix.npz',**{'frame'+str(k):v for k,v in rec.opt.frames.items()})
    (dst/'decision.json').write_text(json.dumps(rec.derived,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    try:run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
