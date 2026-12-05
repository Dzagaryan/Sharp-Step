from collections import Counter
import json
import time
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from banks import HERE,assignments
from gate import features,objective

def main():
    rows=assignments("dev");counts=Counter((r["domain"],r["source"]) for r in rows)
    fields={l:[] for l in (50,200,1000)}
    for row in rows:
        path=HERE/"parents"/row["domain"]/(row["key"]+".npz")
        while not path.exists():
            time.sleep(1)
        with np.load(path) as bank,np.load(row["path"]) as z:
            target=z["sharp"][-12:]
            for l,ms in ((50,20),(200,12),(1000,8)):
                a,b=bank[f"classic_{l}"],bank[f"mixed_{l}"]
                raw=z[f"raw_{l}_{ms}"][-12:]
                x=[];y=[];w=[]
                for frame in range(12):
                    x.append(features(raw[frame],a[frame],b[frame]))
                    num,den=objective(a[frame],b[frame],target[frame])
                    y.append(num/(den+1e-7));w.append(den/counts[row["domain"],row["source"]])
                fields[l].append((np.vstack(x),np.concatenate(y),np.concatenate(w)))
        print(row["domain"],row["key"],flush=True)
    summary={}
    for l,data in fields.items():
        x=np.vstack([v[0] for v in data]);y=np.concatenate([v[1] for v in data]);w=np.concatenate([v[2] for v in data])
        const=float(np.clip(np.average(y,weights=w),0,1))
        m=HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,min_samples_leaf=240,
            max_bins=127,learning_rate=.07,l2_regularization=1.,early_stopping=False,random_state=2216)
        m.fit(x,np.clip(y,-4,5),sample_weight=w/w.mean())
        joblib.dump(dict(model=m,constant=const),HERE/f"gate-{l}.pkl")
        summary[l]=dict(rows=len(x),dimensions=x.shape[1],constant=const,sources=len(counts))
    (HERE/"fit.json").write_text(json.dumps(summary,indent=1)+"\n")

if __name__=="__main__":
    main()
