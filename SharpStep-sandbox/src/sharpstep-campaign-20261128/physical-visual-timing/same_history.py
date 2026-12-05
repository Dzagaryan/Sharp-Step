"""Score observability using identical, genuinely 30 Hz center-sampled historical inputs for every head."""
import csv
import json
import pickle
import sys
from policy import HERE,MODES,N,segments,digest,Camera,vector

def run(ride):
    manifest=json.loads((HERE/"frozen.json").read_text())
    assert all(digest(HERE/p)==h for p,h in manifest["sha256"].items())
    modes=MODES if ride=="calibration" else MODES[:-1]
    models={}
    for mode in modes:
        with (HERE/f"frozen-{mode}.pkl").open("rb") as f:models[mode]=pickle.load(f)
    rows=[]
    for seg in segments(ride,[4,5] if ride=="calibration" else range(6)):
        camera=Camera(seg,.010)
        for i in range(N):
            prior=camera.inbox(i)
            for mode,model in models.items():
                prediction=model.predict(vector(seg,i,prior,mode))
                d=prediction[1:]-prediction[1:].mean()
                y=seg.quality[i]
                rows.append(dict(ride=ride,block=seg.b,slot=i,method=mode,pred_scene=prediction[0],
                                 p0=d[0],p1=d[1],p2=d[2],y0=y[0],y1=y[1],y2=y[2],
                                 latest_quality=prior[-1].quality if prior else None))
            camera.issue(i,1)
    with (HERE/f"{ride}-same-history.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=="__main__":run(sys.argv[1])
