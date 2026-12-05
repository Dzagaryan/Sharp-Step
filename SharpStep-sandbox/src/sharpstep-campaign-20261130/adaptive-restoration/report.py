from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def comparison(field,candidate,refs,sign):
    v=field[candidate]
    deltas=np.stack([(v-field[k])*sign for k in refs],axis=1)
    idx=np.random.default_rng(528511).integers(len(v),size=(16000,len(v)))
    boots=np.concatenate([deltas[sub].mean(1).min(1) for sub in np.array_split(idx,48)])
    return dict(mean=deltas.mean(0).min(0).tolist(),ci=np.quantile(boots,[.025,.975],axis=0).T.tolist())

def main():
    result={}
    for domain,expected in (("objects",34),("robot",32)):
        rows=[json.loads(p.read_text()) for p in sorted((HERE/"scores"/domain).glob("*.json"))]
        assert len(rows)==expected
        src=sorted(set(r["source"] for r in rows))
        section=dict(windows=len(rows),sources=src,anchors=sum(r["n"] for r in rows),levels={})
        for l in ("50","200","1000"):
            field={};geo={}
            for m in rows[0]["levels"][l]["methods"]:
                arr=[];loc=[]
                for source in src:
                    same=[r for r in rows if r["source"]==source]
                    obs=[r["levels"][l]["methods"][m] for r in same]
                    arr.append(np.mean([z["rgb"]["db"]+z["rgb"]["mse"] for z in obs],axis=0))
                    tr=[z["track"]["standard"]["all"] for z in obs if z["track"]]
                    if tr:
                        loc.append(np.mean([[q["epe"],q["ret"]] for q in tr],axis=0))
                field[m]=np.stack(arr)
                if loc:
                    geo[m]=np.stack(loc)
            controls=("classic","mixed","old","bm","bm4","half","constant","image_mean")
            metrics={}
            for name,table,sign in (("rgb",{k:v[:,:2] for k,v in field.items()},[1,1]),("track",geo,[-1,1])):
                if not table:
                    continue
                tests={}
                for tag,chosen,refs in (("vs_all","adaptive",controls),("vs_fixed","adaptive",("constant",)),
                    ("vs_half","adaptive",("half",)),("vs_parents","adaptive",("classic","mixed")),
                    ("vs_singles","adaptive",("classic","mixed","old","bm","bm4")),
                    ("simple_vs_singles","constant",("classic","mixed","old","bm","bm4")),
                    ("oracle_vs_fixed","oracle",("constant",)),("local_vs_global","adaptive",("image_mean",))):
                    tests[tag]=comparison(table,chosen,refs,sign)
                metrics[name]=dict(n=len(next(iter(table.values()))),
                    means={k:v.mean(0).tolist() for k,v in table.items()},comparisons=tests)
            metrics["pooled_db"]={k:(10*np.log10(255**2/v[:,2:].mean(0))).tolist() for k,v in field.items()}
            section["levels"][l]=metrics
        result[domain]=section
    (HERE/"results.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
