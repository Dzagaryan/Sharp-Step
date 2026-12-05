"""Compute uncertainty by independent branching family and keep all per-family contrasts."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
ARMS=("sensor","gyro","original","original_yaw","original_rotation","original_translation",
      "sensor_fopdt","sensor_fir_yaw","sensor_fir_rotation","sensor_fir_pose","gyro_fopdt","gyro_fir_pose")

def pack(values):
    n=len(values);mean=float(np.mean(values));h=float(t.ppf(.975,n-1)*np.std(values,ddof=1)/np.sqrt(n))
    return dict(mean=mean,ci95=[mean-h,mean+h],positive=int(np.sum(values>1e-12)),negative=int(np.sum(values < -1e-12)),
                family_differences=[float(v) for v in values])


def main():
    files=sorted((HERE/"families").glob("*.csv"))
    assert len(files)==18
    rows=[]
    for p in files:
        with p.open() as f:
            group=list(csv.DictReader(f))
        assert len({(r["clip"],r["frame"]) for r in group})==6
        rows.extend(group)
    report={}
    all_s=[]
    for phase in ("pre","close"):
        report[phase]={}
        for pos in ("all",1,2):
            chosen=[r for r in rows if r["phase"]==phase and (pos=="all" or int(r["position"])==pos)]
            families=sorted({r["family"] for r in chosen})
            methods=sorted({r["method"] for r in chosen})
            by={(f,m):[] for f in families for m in methods}
            for r in chosen:by[r["family"],r["method"]].append(r)
            assert all(len(v)==(6 if pos=="all" else 3) for v in by.values())
            branch={}
            for field in ("w2_mse","centered_mse","x","y","z","roll","pitch","yaw"):
                v={m:np.array([np.sqrt(np.mean([float(r[field]) for r in by[f,m]])) for f in families]) for m in methods}
                means={m:float(v[m].mean()) for m in ARMS}
                contrast={}
                for candidate,control in [(m,"sensor") for m in ARMS if m!= "sensor"]+[(m,"original") for m in ARMS if m!="original"]+[
                    ("gyro_fopdt","gyro"),("gyro_fir_pose","gyro"),("sensor_fir_rotation","sensor_fir_yaw"),
                    ("sensor_fir_pose","sensor_fir_rotation"),("original_rotation","original_yaw"),
                    ("original","original_rotation"),("sensor_fopdt","sensor_fir_yaw")]:
                    contrast[candidate+"-vs-"+control]=pack(v[control]-v[candidate])
                for candidate in ARMS:
                    if candidate+"_wrong1" in v:
                        wrong=np.sqrt(.5*(v[candidate+"_wrong1"]**2+v[candidate+"_wrong2"]**2))
                        contrast[candidate+"-vs-wrong"]=pack(wrong-v[candidate])
                branch[field]=dict(means=means,contrasts=contrast)
                if field in ("w2_mse","centered_mse") and pos=="all":
                    for i,f in enumerate(families):
                        all_s.append(dict(family=f,phase=phase,metric=field,**{m:float(v[m][i]) for m in ARMS}))
            report[phase][str(pos)]=branch
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (HERE/"family-results.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=all_s[0]);w.writeheader();w.writerows(all_s)

if __name__=="__main__":main()
