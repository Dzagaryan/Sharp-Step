"""Recompute the archived RGB and sensor-trajectory rows from saved weights."""
import json
from envrun import ROOT, OLD
from score_pipeline import evaluate, torch
import score_pipeline
from data import read,dump

if __name__=="__main__":
    target=ROOT/"historical"
    target.mkdir(exist_ok=True)
    score_pipeline.SCORES=target
    rows=[r for r in read(OLD/"routes.json") if r["split"]=="test"]
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    report={}
    for key in ("blind-a1-w16","blind-a2-w16"):
        evaluate(key,key,None,True,None,rows)
        a=read(target/(key+".json"))["records"]
        b=read(OLD/"scores"/(key+".json"))["records"]
        assert [(r["key"],r["frame"]) for r in a]==[(r["key"],r["frame"]) for r in b]
        report[key]={k:max(abs(x[k]-y[k]) for x,y in zip(a,b)) for k in ("mse","psnr","ssim")}
        assert report[key]["mse"]<0.01,report
    dump(target/"replay-check.json",report)
