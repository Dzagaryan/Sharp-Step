from pathlib import Path
import json
import numpy as np
from noise import features,predict
HERE=Path(__file__).resolve().parent

def main():
    params=json.loads((HERE/"calibration.json").read_text())
    src=HERE.parent/"natural-motion"
    rows=json.loads((src/"design.json").read_text())["assignments"]
    output=[]
    for row in rows:
        with np.load(src/"images"/(row["key"]+".npz")) as z:
            flat=z["sharp"][5].astype("f4")/255.
        for light in (75,120,350,625,1600):
            for read in (3,6):
                rng=np.random.default_rng([row["seed"],light,read])
                noise=rng.poisson(flat*light)+rng.normal(0,read,flat.shape)
                image=np.rint(np.clip(noise/light,0,1)*255).astype("u1")
                pred=predict(features(image),params)
                output.append(dict(source=row["source"],id=row["key"],light=light,read_e=read,pred=float(pred)))
    (HERE/"continuous.json").write_text(json.dumps(output,indent=1)+"\n")

if __name__=="__main__":
    main()
