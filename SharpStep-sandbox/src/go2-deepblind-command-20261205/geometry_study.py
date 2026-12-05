"""Diagnostic projected pose errors on separately labelled frames."""
import csv
import sys
import numpy as np
from envrun import ROOT,OLD
from bank import Bank,predictor,FLAGS
from data import baseline
from interventions import attach
from fit_study import config

def main(split):
    config()
    bank=Bank(split)
    attach(bank,split)
    folder=ROOT/"geometry-results"
    folder.mkdir(exist_ok=True)
    with (folder/(split+".csv")).open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["family","route","frame","strong","strength","change","method","condition","ray_mse_px384"])
        for r in bank.routes:
            uv=2*baseline.projected_pixels(r.truth,1.)
            for m in ("feature","nominal"):
                for cond,flags,obs in (("sensors","off",None),("commands","on",None),("late","on","late"),("donor","on","donor"),("stress","on","stress")):
                    s,c,g=r.observations(obs)
                    pose=predictor(m,-1)(s,c,g,FLAGS[flags])
                    mse=np.square(2*baseline.projected_pixels(pose,1.)-uv).sum(axis=-1).mean(axis=(1,2))
                    for j,v in enumerate(mse):
                        writer.writerow([r.r["family"],r.r["key"],r.r["ids"][j],int(r.strength[j]>=4.37),r.strength[j],int(r.change[j]) if r.change is not None else "",m,cond,v])
    print(split,len(bank.keys),len(bank.hard),flush=True)
if __name__=="__main__":
    if sys.argv[1]!="validation":assert (ROOT/"freeze.json").exists()
    main(sys.argv[1])
