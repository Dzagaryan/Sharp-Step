from pathlib import Path
import cv2
import hashlib
import importlib.util
import json
import os
import sys
import tarfile
import tempfile
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('camera_training_measure',HERE/"evaluate.py")
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
from stream import PastFrames
from filters import GRID,byte,inside,normalized,warp
class Pair(PastFrames):
    def update_pair(self,current,dose):
        gray=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY)
        if self.gray is None:
            ordinary,detail=current,current
        else:
            back=self.flow.calc(gray,self.gray,None);coords=GRID+back
            forward=self.flow.calc(self.gray,gray,None)
            fb=np.linalg.norm(back+warp(forward,coords),axis=2)
            quality=np.exp(-.5*(fb/1.25)**2)*inside(coords)
            maps=[coords]+[coords+warp(m-GRID,coords) for m in self.maps[:2]]
            conf=[quality]+[quality*warp(c,coords) for c in self.conf[:2]]
            total=current.astype("f4");weight=np.ones(gray.shape,"f4")
            for old,m,c in zip(self.photos,maps,conf):
                aligned,w=normalized(current,old,m,c,dose)
                total+=w[...,None]*aligned;weight+=w
            avg=total/weight[...,None]
            hi=current.astype("f4")-cv2.GaussianBlur(current.astype("f4"),(0,0),.85)
            ordinary=byte(avg);detail=byte(avg+.3*(1-1/weight[...,None])*hi)
            self.maps=maps;self.conf=conf
        self.gray=gray;self.photos.appendleft(current)
        return ordinary,ev.parents.previous.restore_color(detail)
def main():
    os.sched_setaffinity(0,{0,2});cv2.setNumThreads(1);torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    folds=json.loads((HERE/"folds.json").read_text());tags=sorted(folds["holdout"])
    net=ev.nets_for("train")["trained"]
    ev.parents.ev.HERE=HERE.parent/"appearance-transfer";mix=ev.parents.ev.weights(841135,("video",))["video"]
    gate=ev.joblib.load(HERE.parent/"adaptive-restoration/gate-50.pkl")
    timings={k:[] for k in ("calibrated","adaptive")};errors=[];means=[];aerrors=[]
    with tempfile.TemporaryDirectory() as t:
        with tarfile.open(HERE/"sharpstep-camera-calibrated-video.tar.gz") as ar:
            ar.extractall(t,filter="data")
        pp=Path(t)/"portable"
        s=importlib.util.spec_from_file_location('calibrated_bundle',pp/"__init__.py",submodule_search_locations=[str(pp)])
        api=importlib.util.module_from_spec(s);sys.modules[s.name]=api;s.loader.exec_module(api)
        portable=api.Camera()
        for tag in tags:
            for start in (111,515):
                with np.load(HERE/"data/test"/tag/(str(start)+".npz")) as z:
                    ts=z['centers'];raw=z['raw_50_20'];sharp=z['sharp']
                portable.reset();hist=Pair();baseline=ev.compact(net,ev.data.bank(raw,50,20),50,20)
                out=[];comp=[];typ=50*20/8
                for i,(v,clock) in enumerate(zip(raw,ts)):
                    tick=time.perf_counter_ns();a=portable.process(v,clock,50,20);done=time.perf_counter_ns()
                    photo=ev.data.photon.filter_rgb_exact(v,50,20);four,detail=hist.update_pair(photo,typ)
                    gyro=np.full((*v.shape[:2],2),128,'u1')
                    data=np.concatenate((v,photo,four,gyro),axis=-1)[None]
                    predicted=ev.parents.ev.output({"video":mix},data,50,20)["video"][0]
                    w=gate["model"].predict(ev.features(v,detail,predicted)).clip(0,1)
                    b=ev.mix(detail,predicted,w);end=time.perf_counter_ns()
                    if i:
                        timings["calibrated"].append((done-tick)*1e-6);timings["adaptive"].append((end-done)*1e-6)
                    out.append(a);comp.append(b)
                diff=np.abs(np.stack(out).astype('i2')-baseline.astype('i2'))
                errors.append([int(diff.max()),int((diff!=0).sum()),int(diff.size)])
                assert diff.max()<=1
                archived=json.loads((HERE/"scores"/tag/(str(start)+".json")).read_text())["results"]["50"]
                quality=ev.parents.previous.metric(comp,sharp)["db"][0]
                aerrors.append(abs(quality-archived["adaptive"]["quality"]["rgb"]["db"][0]))
                means.append([ev.parents.previous.metric(out,sharp)["db"][0],quality])
    assert max(aerrors)<.002
    out=dict(heldout_sites=tags,windows=8,frames=96,warm_frames_per_method=len(timings["adaptive"]),
        cpus=[0,2],profiles={k:dict(p50_p95=np.percentile(v,[50,95]).tolist(),values_ms=v) for k,v in timings.items()},
        max_lsb=max(v[0] for v in errors),changed=sum(v[1] for v in errors),evaluated_values=sum(v[2] for v in errors),
        actual_mean_full_db=np.mean(means,0).tolist(),adaptive_stream_vs_archived_full_db_max_difference=max(aerrors),
        archive_sha256=hashlib.sha256((HERE/"sharpstep-camera-calibrated-video.tar.gz").read_bytes()).hexdigest())
    (HERE/"runtime-results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
