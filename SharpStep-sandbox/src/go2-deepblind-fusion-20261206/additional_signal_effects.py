"""Paired effects for all five arms of the validation-winning RGB architecture and budget controls."""
import csv
import numpy as np
from study_data import HERE,write_rows
from screen import SEEDS

PAIRS=(("rgb","path"),("path","path_commands"),("path_commands","full"),("path_sensors","full"),("rgb","full"))
def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def calculate(root,names):
    by={};pop={r["group"]:r for r in read(root/"groups.csv")}
    for r in read(root/"families.csv"):
        if r["condition"]!="native" or r["arch"] not in names:continue
        mapping=by.setdefault((r["arch"],r["group"],r["arm"]),{})
        if r["family"] in mapping:raise ValueError("Repeated test family")
        mapping[r["family"]]=float(r["mse"])
    result=[]
    for group,q in pop.items():
        n=int(q["families"])
        if not n:continue
        draws=np.random.default_rng(126206).integers(n,size=(20000,n))
        for name in sorted(set(names)):
            for a,b in PAIRS:
                old=by[name,group,a];new=by[name,group,b]
                families=sorted(old)
                if old.keys()!=new.keys() or len(families)!=n:raise ValueError((name,group,a,b))
                x=np.array([old[f] for f in families]);y=np.array([new[f] for f in families])
                point=100*(1-y.mean()/x.mean())
                low,high=np.quantile(100*(1-y[draws].mean(1)/x[draws].mean(1)),(.025,.975)) if n>=2 else ("","")
                result.append(dict(group=group,arch=name,base=a,arm=b,frames=q["frames"],routes=q["routes"],families=n,
                                   seeds=len(SEEDS),mse_ref=x.mean(),mse_new=y.mean(),gain=point,low=low,high=high))
    return result

def run(root,lock):
    if not lock["additional_all_arms"]:return
    rows=calculate(root,lock["additional_all_arms"])
    write_rows(root/"additional-signal-gains.csv",rows)
def audit():
    import json
    root=HERE/"confirmation"
    winner=json.loads((HERE/"freeze.json").read_text())["selected"]["full"]
    actual=calculate(root,[winner])
    published={(r["group"],r["reference_arm"],r["arm"]):r for r in read(root/"gains.csv") if r["arch"]==winner and r["reference_arch"]==winner and r["comparison"] in ("trajectory","commands_after_trajectory","sensors_after_commands","commands_after_sensors","all_matched")}
    for result in actual:
        r=published[result["group"],result["base"],result["arm"]]
        for k in ("gain","low","high"):
            if r[k]=="":assert result[k]==""
            else:np.testing.assert_allclose(float(r[k]),result[k],atol=1e-10,rtol=0)
    print("Independently reproduced",len(actual),"published effects across groups and inputs")
if __name__=="__main__":audit()
