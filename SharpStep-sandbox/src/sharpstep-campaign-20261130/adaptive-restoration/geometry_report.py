from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    rows=[json.loads(p.read_text()) for p in (HERE/"geometry").glob("*.json")]
    assert len(rows)==32
    tags=sorted(set(r["tag"] for r in rows));result={}
    for l in ("50","200","1000"):
        out={}
        for init in ("own","common"):
            bank={}
            for m in rows[0]["rows"][l]:
                bank[m]=np.stack([np.mean([[v["zero_error"],v["gyro_error"],v["ok"],v["tracks"]] for r in rows
                    if r["tag"]==tag for v in [r["rows"][l][m][init]]],axis=0) for tag in tags])
            n=len(tags);idx=np.random.default_rng(6923011).integers(n,size=(18000,n))
            def gain(names):
                d=np.stack([(bank[m]-bank["adaptive"])*[1,1,-1,-1] for m in names],axis=1)
                boot=np.vstack([d[i].mean(1).min(1) for i in np.array_split(idx,50)])
                return dict(estimate=d.mean(0).min(0).tolist(),ci=np.quantile(boot,[.025,.975],axis=0).T.tolist())
            out[init]=dict(means={m:a.mean(0).tolist() for m,a in bank.items()},
                vs_raw=gain(["raw"]),vs_all=gain(["raw","classic","mixed","old","bm","bm4","constant"]))
        result[l]=out
    (HERE/"geometry-results.json").write_text(json.dumps(result,indent=1)+"\n")
if __name__=="__main__":
    main()
