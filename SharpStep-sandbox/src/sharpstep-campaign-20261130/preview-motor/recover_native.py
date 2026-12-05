"""Keep true native samples before a terminal step instead of discarding its entire trajectory."""
import inspect
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
from native_roi import base,run,H
import motions_isaac
original=inspect.getsource(motions_isaac.collect)
src=original.replace('    actor.eval()', '    failed_at=None\n    actor.eval()').replace('raise RuntimeError(f"Unexpected reset at simulator step {step}")',
     'failed_at=int(step)\n                break')
seed='    ticks = np.arange(warm, steps * decimation + 1)'
patch='''    if failed_at is not None:
        last_complete = (failed_at * decimation - warm) * physics_dt
        assert abs(last_complete-(tick-decimation-warm)*physics_dt)<1.e-9
        samples=samples[:-decimation]
        body_cmds=body_cmds[:-1]
        joint_cmds=joint_cmds[:-1]
        issued=issued[:-1]
        applied=applied[:-1]
        vision.censored=dict(simulator_step=failed_at,begin_sim_s=last_complete,terminated=bool(term.any()),truncated=bool(trunc.any()))
        ticks=np.arange(warm,tick-decimation+1)
    else:
        ticks=np.arange(warm,steps*decimation+1)'''
assert seed in src and src!=original
src=src.replace(seed,patch).replace('"reset_environments": [],','"reset_environments": [] if failed_at is None else [vision.censored],')
exec(compile(src,str(Path(__file__)), 'exec'),motions_isaac.__dict__)
previous_finish=base.Recorder.finish
def finish(self,out):
    if not hasattr(self,'censored'):return previous_finish(self,out)
    until=self.censored['begin_sim_s']
    samples=[z for z in self.clocks if z[0]<=until+1.e-9];commands=[z for z in self.acts if z[0]<until-1.e-9]
    assert len(samples)==1+round(until*200) and len(commands)==round(until*50)
    t,steps,ts,ls,host=map(np.asarray,zip(*samples,strict=True));t2,cmd,js,raw,issued,applied=map(np.asarray,zip(*commands,strict=True))
    np.savez(out/'native-events.npz',sim_s=t,step_index=steps,imu_clock_s=ts,imu_last_updated_s=ls,observed_host_s=host,
          motor_s=t2,body_request=cmd,raw_actor=raw,joint_applied=js,motor_issued_host_s=issued,motor_applied_host_s=applied)
    assert len(self.bus.events)==3
    base.save(out/'wire.json',dict(events=self.bus.events));base.save(out/'frames.json',dict(frames=[y for y in self.frames if y['evaluated_s']<=until+1e-8]))
    base.save(out/'termination.json',self.censored)
    for pair in self.bus.fds.values():
        for fd in pair:os.close(fd)
base.Recorder.finish=finish
if __name__=='__main__':
    try:run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
    except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
