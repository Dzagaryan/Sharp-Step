"""Apply the immutable CYN angular weights at other physical sites upon receipt of their actuator archive."""
from pathlib import Path
import inspect,json,shutil
import data as dat
import experiment as exp
import summary as sm
def contextual(fn,**static):
    ns={**fn.__globals__,**static}
    exec(compile(inspect.getsource(fn),inspect.getsourcefile(fn),'exec'),ns)
    return ns[fn.__name__]
def main():
    H=dat.H;inventory=dat.read(H/'inventory.json');phy=dat.read(H/'FROZEN.json');manifest={}
    for tag,rec in inventory['missions'].items():
        if not rec['planned_holdout']:continue
        dest=H/'prospective'/tag;archive=dat.C/tag/'anymal_state_actuator.tar'
        entry=dict(site=rec['site'],archive=str(archive),used_to_calibrate_common_visual_weight=tag in dat.SPEC['train'],available=archive.exists())
        manifest[tag]=entry
        if not archive.exists():continue
        dest.mkdir(exist_ok=True,parents=True)
        for nm in ['FROZEN.json','parameters.pkl']:shutil.copyfile(H/nm,dest/nm)
        if not (dest/'signals.npz').exists():contextual(dat.prep,H=dest,MISSION=tag)()
        contextual(exp.out,H=dest,MISSION=tag)()
        import numpy as np
        z=dict(np.load(dest/'point-forecasts.npz'));mask=z['verified']&z['central'];n=mask.sum(1);m=n>0;block=np.arange(len(n))//50
        err={}
        for arm in ('ordinary','routed','current','stale','old_gyro_flow','old_gyro','visual_cv'):
            v=np.linalg.norm(z['pred_'+arm]-z['measured'],axis=2)*.4
            err[arm]=(v*mask).sum(1)/n.clip(1);err[arm][~m]=np.nan
        entry.update(n_windows=int(m.sum()),n_points=int(mask.sum()),active=int(z['active'].sum()),means={k:float(np.nanmean(v)) for k,v in err.items()},gain=sm.interval(err['ordinary']-err['routed'],block))
    dat.write(H/'prospective-status.json',dict(frozen_model_checksum=phy['sha256'],missions=manifest))
if __name__=='__main__':main()
