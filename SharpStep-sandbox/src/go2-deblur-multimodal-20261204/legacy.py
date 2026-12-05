"""Reproduce the existing SharpStep operator on the archived 54 raw images."""
import sys
import numpy as np
from data import HERE,RUNS,read,dump
sys.path.insert(0,str(RUNS/"trajectory-wiener-cnn-v1"))
from experiment import models,metrics
from calibrated import apply
from transfer import records
import pickle
def main():
    network=models()["rapid"]
    with (RUNS/"trajectory-wiener-cnn-v1/strength.pkl").open("rb") as f: reg=pickle.load(f)["rapid"]
    original={(r["clip"],r["frame"]):r["metrics"] for r in read(RUNS/"trajectory-wiener-cnn-v1/noisy-calibrated.json")}
    out=[]
    for group,clip,i,changed,img,target,truth,s,c,*unused in records():
        row={"clip":clip,"i":i}
        for name,path in [("cal_command_sensor",c),("cal_sensor",s)]:
            v=metrics(apply(network,reg,img,path,True),target)
            np.testing.assert_allclose(v,original[clip,i][name],rtol=0,atol=1e-8)
            row[name]=v
        out.append(row)
    dump(HERE/"legacy-sharpstep-recheck.json",out)
    print(len(out),np.mean([r["cal_command_sensor"][0] for r in out]))
if __name__=="__main__":main()
