from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from features import HERE, BASE, load, parts, old
from fit_models import output
sys.path.insert(0,str(BASE/"go2-early-pixel-ipc/residual/portable"))
import predictor as cam


def slice_past(d,T):
    cut = T-.0025
    def span(clock):
        return max(0,np.searchsorted(clock,cut-.32,side="right")-2),np.searchsorted(clock,cut,side="right")
    pref = {}
    for c, fields in (("it",("iv",)),("ct",("cmd",)),("st",("legs",))):
        i,j = span(d[c])
        if c=="ct":
            e = d["change_ids"]
            event = np.searchsorted(e,j-1,side="right")-1
            i = min(i,max(0,int(e[max(0,event-5)])-1))
        for k in (c,*fields):
            pref[k] = d[k][i:j]
        if c=="ct":
            cmd_range = i,j
    for g in ("low_cmd","low_state","controller","sport"):
        a = d[g]
        i,j = cmd_range if g=="low_cmd" else span(a["t"])
        pref[g] = {k:v[i:j] for k,v in a.items()}
    e = d["change_ids"]
    i,j = cmd_range
    pref["change_ids"] = e[(e>=i)&(e<j)]-i
    return pref


def compute(models, selection, p, d, T, K):
    X, info = parts(d,np.array([T]))
    active = bool(info["age"][0]<=.02)
    cut = T-.0025
    c, q = d["ct"], d["cmd"]
    idx = np.searchsorted(c,cut,side="right")-1
    last_event = d["change_ids"][np.searchsorted(d["change_ids"],idx,side="right")-1]
    reference = q[np.searchsorted(c,cut-.100,side="right")-1]
    sample_idx = np.searchsorted(c,cut-old.LAGS,side="right")-1
    # The archived features subtract two native float32 motor words before the
    # design matrix is promoted. The intervention must use that exact arithmetic.
    one_sample = X["one_packet"].copy()
    one_sample[:,-60:] = (q[np.minimum(sample_idx,idx-1)]-reference).ravel()
    previous_history = (q[np.minimum(sample_idx,max(0,last_event-1))]-reference).ravel()
    if np.array_equal(q[idx],q[idx-1]):
        np.testing.assert_array_equal(one_sample, X["legs"])
    xy = {"active":np.asarray(active)}
    for h in (20,50):
        col = 0 if h==20 else 3
        held = info["gyro"][0]*.001*h
        def get(name, override=None):
            g, tag, share = selection[str(h)][name]
            if tag=="legacy":
                fields=old.feats(d,np.array([T]))
                a = old.predict(models["archived"][h,"current" if g=="legs" else "sensor"],
                                old.designmat(fields,"current" if g=="legs" else "sensor"))[0]
            elif tag=="hold":
                a = np.zeros(3)
            else:
                x = X[g] if override is None else override
                a = output(x,models[g],tag)[0,col:col+3]
            return cam.base(p,K,held+a,h,share)
        ordinary = get("previous")
        proper = get("legs")
        compare = {"previous":ordinary,"fresh":proper,"routed":proper if active else ordinary,
                   "wheels_only":get("wheel_packet_own"),"prior_copy_trained":get("one_packet")}
        previous_state = np.c_[X["previous"], np.zeros((1,12)),previous_history[None]]
        assert X["legs"].shape==X["one_packet"].shape==previous_state.shape
        compare["routed_no_last_pub"] = get("legs",one_sample) if active else ordinary
        compare["routed_no_last_value"] = get("legs",previous_state) if active else ordinary
        for key,v in compare.items():
            xy[f"{h}_{key}"]=v
    return xy


def worker(rx, tx, ready, K):
    os.sched_setaffinity(0,{9})
    cv2.setNumThreads(1)
    cfg = json.loads((HERE/"frozen.json").read_text())
    content = (HERE/"models.pkl").read_bytes()
    assert hashlib.sha256(content).hexdigest()==cfg["sha256"]
    models=pickle.loads(content)
    ready.send(True)
    while True:
        previous = rx.recv()
        if previous is None:
            break
        j,old_img,t0 = previous
        ids,uv = cam.assign_fast(old_img)
        jj,img,t,T,d,nom,sent = rx.recv()
        assert jj==j and all(d[g]["t"][-1]<=T-.0025 for g in ("low_state","low_cmd","controller","sport") if len(d[g]["t"]))
        arrived=time.monotonic_ns()
        points=cam.observed(old_img,img,uv,t0,t,T,d,K)
        e=time.monotonic_ns()
        coords=compute(models,cfg["selection"],points,d,T,K)
        tx.send((j,nom,sent,arrived,e,time.monotonic_ns(),ids,coords))
    tx.send(None)


def sink(rx,ready):
    os.sched_setaffinity(0,{11})
    path=HERE/"received"
    path.mkdir(exist_ok=True)
    ready.send(True)
    clock={}
    while True:
        msg=rx.recv()
        received=time.monotonic_ns()
        if msg is None:
            break
        j,nom,sent,arrived,lk,computed,ids,xy=msg
        if j<0:
            continue
        np.savez_compressed(path/f"{j}.npz",past_id=ids,**xy)
        clock[j]={"age_ms":(received-nom)*1e-6,"from_pub":(received-sent)*1e-6,"source":(sent-nom)*1e-6,
                  "input":(arrived-sent)*1e-6,"visual":(lk-arrived)*1e-6,"prediction":(computed-lk)*1e-6}
    (path/"clock.json").write_text(json.dumps(clock,indent=1)+"\n")


def wait_ns(stamp):
    while True:
        delay=stamp-time.monotonic_ns()
        if delay<=0:return
        time.sleep(max(.00003,(delay-70000)*1.e-9))


def main():
    os.sched_setaffinity(0,{19})
    d,K=load()
    windows=json.loads((BASE/"go2-motor-pixels/design.json").read_text())["windows"]
    test=[w for w in windows if w["split"]=="test"]
    warm=next(w for w in windows if w["split"]=="train")
    src=BASE/"go2-motor-pixels/frames"
    frames=np.load(src/"left.npy",mmap_mode="r");index=np.load(src/"left-ids.npy")
    ctx=mp.get_context("spawn")
    rx,src_pipe=ctx.Pipe(False);received,send=ctx.Pipe(False);ack,rdy=ctx.Pipe(False);ack2,rdy2=ctx.Pipe(False)
    a=ctx.Process(target=worker,args=(rx,send,rdy,K));b=ctx.Process(target=sink,args=(received,rdy2))
    a.start();b.start()
    for local in (rx,send,received,rdy,rdy2):
        local.close()
    assert ack.recv() and ack2.recv()
    epoch=time.monotonic_ns()+int(.23e9);first=test[0]["clock"]
    for i,w in enumerate([warm,*test]):
        j=w["j"] if i else -1
        T=w["clock"];t=w["t"][2];t0=w["t"][1]
        nominal=epoch+int((T-first)*1e9) if i else epoch-int(.13e9)
        ids=np.searchsorted(index,w["left"][1:3])
        np.testing.assert_array_equal(index[ids],w["left"][1:3])
        images=frames[ids]
        payload=slice_past(d,T)
        wait_ns(nominal-int((T-t0)*1e9))
        src_pipe.send((j,images[0],t0))
        wait_ns(nominal)
        src_pipe.send((j,images[1],t,T,payload,nominal,time.monotonic_ns()))
    src_pipe.send(None);a.join(60);b.join(60)
    if a.exitcode!=0 or b.exitcode!=0:
        raise RuntimeError(f"worker {a.exitcode}, receiver {b.exitcode}")


if __name__=="__main__":
    main()
