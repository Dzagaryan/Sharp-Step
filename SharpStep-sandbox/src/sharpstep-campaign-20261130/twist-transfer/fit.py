from pathlib import Path
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/"twist-forecast"
sys.path.insert(0,str(ORIG))
from evaluate import fit,state_descriptor
if __name__=="__main__":
    parts=[]
    for stage in ("dev","test"):
        with np.load(ORIG/(stage+"-predictions.npz")) as z:
            parts.append([z[k].copy() for k in ("sensor_history","truth","state","delta")])
    x,y,p,d=map(np.concatenate,zip(*parts));z=state_descriptor(x)
    model=fit(z,y,p[:,0],d)
    np.savez(HERE/"response.npz",**model)
    (HERE/"fit.json").write_text(json.dumps(dict(families=len(x),branches_used=6,sensor_weights=str(ORIG/"sensor.pt"),
        policy="strong frozen sensor output plus signed slope, no common offset",primary="conditioned"))+"\n")
