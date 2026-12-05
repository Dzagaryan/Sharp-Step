import importlib.util
import json
from pathlib import Path
import numpy as np
from ingress import Ingress
from native import Camera
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("frozen_vectors",H.parent/"north-star-full-proprioception-forecast-dev-v1/run.py")
exact=importlib.util.module_from_spec(sp);sp.loader.exec_module(exact)
out={}
for rid in ("anticipate-01","anticipate-04"):
    records=exact.route_data("DEV",exact.feat.A,rid,True);p=exact.feat.A/"cases"/(rid+"-base");acts=exact.feat.read(p/"branch.json")["applied"]
    with np.load(p/"actors.npz") as a,np.load(p/"images.npz") as image,np.load(p/"physics/trajectory.npz") as z:
        cmd=a["body_request"];goals=a["joint_target"];rgb=image["enhanced"]
        times=z["time_s"];imu=z["imu"][0];enc=z["joints"][0];feet=z["contacts_n"][0]
    for arm in ("RQ","RSfull","RSfullQ","RS"):
        guard=Ingress(arm);n=0
        for j,t in enumerate(times):
            if guard.sensors is not None:guard.sensors.push(t,imu[j,:3],imu[j,3:],enc[j,:12],enc[j,12:],feet[j])
            if j%4 or j//4>=len(acts):continue
            k=j//4;i=acts[k]["selected"]
            if i is not None and i<=50:
                y=guard.features(k/50,exact.feat.marker(rgb[i]));expected=records[i]["x"].get(arm)
                assert (y is None)==(expected is None)
                if expected is not None:np.testing.assert_allclose(y[0],expected,rtol=0,atol=1e-10);n+=1
            if guard.commands is not None:guard.commands.push(k/50,0.,np.full(3,np.nan),goals[k])
        out[rid+arm]=n
(H/"preflight.json").write_text(json.dumps(out,indent=2)+"\n")
