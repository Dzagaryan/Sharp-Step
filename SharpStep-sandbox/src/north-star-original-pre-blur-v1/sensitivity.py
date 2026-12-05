"""Post-hoc sensitivity of scalar MAE to clipping at the largest TRAIN target."""
import json
from pathlib import Path
import numpy as np
from study import HERE,RUNS,interval,read

def calculate():
    dossiers=read(HERE/"predictions.json")
    truth={}
    sets={}
    for p in sorted((RUNS/"north-star-original-motion-range-v1"/"scores").glob("corpus-*.json")):
        row=read(p);z=row["data"]["20"];i=row["clip"]
        truth[i]={"frame":np.array(z["ray"]),"window":np.array([w["ray"] for w in z["windows"]])}
        sets[i]=row["split"]
    limits={k:max(float(z[k].max()) for i,z in truth.items() if sets[i]=="train") for k in ("frame","window")}
    result={}
    for tag,states in dossiers.items():
        kind=tag.split("-")[0];cap=limits[kind]
        assert cap>1.9910740651307515
        result[tag]={}
        for split in ("validation","test"):
            rows=[i for i in truth if sets[i]==split];out={}
            for m in ("mean","B","J","S","F"):
                errors=[];n=0
                for i in rows:
                    pp=np.array(states[i]["predictions"][m]);bounded=np.clip(pp,0.,cap)
                    np.testing.assert_array_equal(pp>=1.9910740651307515,bounded>=1.9910740651307515)
                    errors.append(float(abs(truth[i][kind]-bounded).mean()))
                    n+=int((bounded!=pp).sum())
                out[m]=dict(clipped=n,mae=interval(errors))
            result[tag][split]=out
    return dict(train_only_upper=limits,groups=result)
if __name__=="__main__":
    (HERE/"sensitivity.json").write_text(json.dumps(calculate(),indent=1,allow_nan=False)+"\n")
