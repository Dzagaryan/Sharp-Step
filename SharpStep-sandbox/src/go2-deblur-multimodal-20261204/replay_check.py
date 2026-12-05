"""Audit agreement with the saved forecasts and invariance to inaccessible inputs."""
from pathlib import Path
import numpy as np
import torch
from data import HERE,STORE,read,dump
from pipeline import Recording
from trajectory import predict
def check(split):
    ev=[]
    method=read(HERE/"predictors/selection.json")["method"]
    for row in read(HERE/"routes.json"):
        if row["split"]!=split:continue
        motion=Path(row["motion"]);wire=motion.parents[1]/"wire.json"
        rec=Recording(motion,wire,True);s_only=Recording(motion,None,False)
        directory=STORE/row["key"]
        with np.load(directory/"features.npz") as f, np.load(directory/"predictions.npz") as paths:
            max_error=0.;peak=0.
            for j,i in enumerate(row["ids"]):
                center=(i+.5)/30
                obs=rec.frame(center,True,True,True); control=s_only.frame(center,False,True,False)
                for k,v in obs.items():np.testing.assert_allclose(v[0],f[k][j],rtol=0,atol=2e-7)
                for k in ("s","gyro"):np.testing.assert_array_equal(control[k],obs[k])
                for a in ("S","C"):
                    pred=predict(obs if a=="C" else control,a,method)[0]
                    e=np.max(abs(pred-paths[a][j]));max_error=max(max_error,e);peak=max(peak,float(abs(pred).max()))
                    np.testing.assert_allclose(pred,paths[a][j],atol=2e-6,rtol=1.e-4)
            # Replace future values with NaN, including samples already measured but not yet delivered.
            j=len(row["ids"])//2;center=(row["ids"][j]+.5)/30
            before=rec.frame(center,True,True,True)
            for key,group in (("imu","imu"),("joints","proprioception"),("contacts_n","proprioception"),
                    ("foot_position_b_m","proprioception"),("joint_target_issued_rad","joint_target"),
                    ("body_command_m_s_rad_s","body_command")):
                later=rec.z[group+"_available_s"]>center+.010+1e-12
                rec.z[key]=rec.z[key].astype(float);rec.z[key][later]=np.nan
            after=rec.frame(center,True,True,True)
            for k,v in before.items():np.testing.assert_array_equal(v,after[k])
        ev.append(dict(key=row["key"],max_saved_delta=float(max_error),peak_motion=float(peak),frames=len(row["ids"])))
    dump(HERE/f"replay-{split}.json",ev)
    print(split,len(ev),max(r["max_saved_delta"] for r in ev))
if __name__=="__main__":
    import sys
    torch.set_num_threads(2);check(sys.argv[1])
