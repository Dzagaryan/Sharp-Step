"""Command-only versus sensor-guided forecasts at the preregistered common shutter."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
CONFIRM=ROOT.parent
RUNS=CONFIRM.parent
sys.path.insert(0,str(CONFIRM))
import score_mechanism as m
sys.path.insert(0,str(RUNS/"north-star-command-live-dev-v1"))
from heads import IssuedHead
import numpy as np

class CommandForecast:
    def __init__(self,arm,weights):
        self.decoder=IssuedHead(arm,weights)
    def body(self,time,command):
        self.decoder.channels["cmd"].add(time,command)
    def motors(self,time,command):
        self.decoder.channels["target"].add(time,command)
    def estimate(self):
        prediction=self.decoder.predict(m.C[36],m.LOCK[36])
        assert self.decoder.last_valid
        return prediction


def forecasts(arm,weights,commands,targets,times,packet,correction_weights):
    camera=CommandForecast(arm,weights)
    assert len(commands)==len(times) and len(times)>12 and np.all(times<m.LOCK[36]-1e-10)
    assert np.all(commands[:,2]==0)
    for i,t in enumerate(times):
        camera.body(t,commands[i])
        if arm=="A": camera.motors(t,targets[i])
    base=camera.estimate()
    return {key:base+m.correction(m.C[36],m.LOCK[36],times,commands[:,2],correction_weights,message)
            for key,message in (("with_plan",packet),("dropped",None))}


def main():
    published=m.read(CONFIRM/"mechanism-result.json")
    assert len(published["rows"])==12 and not published["unverified"]
    loaded={}
    for arm in ("B","A"):
        with np.load(RUNS/"north-star-sustained-command-only-v1"/f"forty-{arm}.npz") as z:
            loaded[arm]=tuple(z[k] for k in ("mean","scale","weights","intercept"))
    with np.load(m.FROZEN/"head-preview60.npz") as z: corr={k:z[k] for k in z}
    out=[]
    for row in published["rows"]:
        route=row["clip_id"]; errors={}; prefix={}
        for branch in m.BRANCHES:
            case=CONFIRM/"cases"/f"{route}-{branch}"
            d=m.take(case)
            assert m.read(case/"vision/photon-stages.json")["plans"]["36"]["exposure_ms"]==8
            with np.load(case/"physics/trajectory.npz") as z:
                clocks=z["body_command_available_s"]
                np.testing.assert_allclose(clocks,z["joint_target_available_s"],atol=1e-10,rtol=0)
                np.testing.assert_allclose(clocks,z["body_command_issued_s"],atol=1e-10,rtol=0)
                valid=(clocks>=-1e-9)&(clocks<m.LOCK[36]-1e-10)
                times=clocks[valid]
                command=z["body_command_m_s_rad_s"][0,valid]
                motors=z["joint_target_issued_rad"][0,valid]
            truth=m.projected(m.gold(d,8)[36])
            for arm in loaded:
                preds=forecasts(arm,loaded[arm],command,motors if arm=="A" else None,times,d["packet"],corr)
                for kind,pred in preds.items():
                    name=arm+"_"+kind
                    if kind=="dropped":
                        if arm in prefix:np.testing.assert_array_equal(pred,prefix[arm])
                        else:prefix[arm]=pred.copy()
                    path=np.stack([np.interp(np.linspace(-.004,.004,5),m.OFFSETS,col) for col in pred.T],axis=1)
                    errors.setdefault(name,[]).append(float(np.mean(np.sum((m.projected(path)-truth)**2,axis=-1))))
        final={key:float(np.sqrt(np.mean(values))) for key,values in errors.items()}
        final.update(S=row["rmse_px192"]["sensor"],S_with_plan=row["rmse_px192"]["preview"])
        out.append(dict(route=route,final=final))
    summary={k:float(np.mean([r["final"][k] for r in out])) for k in out[0]["final"]}
    (ROOT/"results.json").write_text(json.dumps(dict(route_rmse_mean=summary,rows=out),indent=2,allow_nan=False)+"\n")
    print(summary)

if __name__=="__main__":
    main()
