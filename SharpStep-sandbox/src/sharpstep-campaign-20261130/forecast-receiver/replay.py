from pathlib import Path
import hashlib
import hmac
import json
import multiprocessing as mp
import os
import struct
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
TRANSFER=BASE/"twist-transfer"
sys.path.insert(0,str(TRANSFER))
from go2_forecast import Predictor,sample_history
CLOCK=time.monotonic_ns
HEADER=struct.Struct("<Bd")
OUTPUT=struct.Struct("<Iqq24f")
NAMES=("imu","joints","feet","last_targets","current_twist")
KEY=b'sharpstep-local-replay-signature-v1'
def wait(t):
    while True:
        rem=(t-CLOCK())/1e9
        if rem<=0:
            return
        time.sleep(rem)
def wire_events(root,cut,mode):
    with np.load(root/"physics/trajectory.npz") as a:
        t=a["time_s"]
        streams=[(t,t,a["imu"][0]),(t[::4],t[::4]+.02,a["joints"][0,::4]),
            (t[::2],t[::2]+.005,a["contacts_n"][0,::2]),(t[::4],t[::4]+.02,a["joint_target_rad"][0,::4]),
            (a["body_command_policy_use_s"],a["body_command_available_s"],a["body_command_m_s_rad_s"][0])]
        rows=[]
        for typ,(measured,received,values) in enumerate(streams):
            take=np.flatnonzero((received>=cut-.235-1e-8)&(received<=cut+.009+1e-8))
            for j in np.r_[max(0,take[0]-1),take]:
                rel=float(received[j]-cut);data=HEADER.pack(typ,float(measured[j]-cut))+np.asarray(values[j],dtype="<f4").tobytes()
                rows.append((max(-.240,rel),data))
    z=json.loads((root/"wire.json").read_text())["events"]
    obs=next(v for v in z if v["kind"]=="observer")
    payload=bytes.fromhex(obs["hex"]);assert hashlib.sha256(payload).hexdigest()==obs["sha256"]
    t=obs["sim_s"]-cut if mode=="early" else .008
    msg=HEADER.pack(9,obs["packet"]["issued_sim_s"]-cut)+hmac.digest(KEY,payload,"sha256")+payload
    rows.append((t,msg));return sorted(rows,key=lambda a:a[0])
def publisher(ctrl,data):
    os.sched_setaffinity(0,{26})
    while True:
        req=ctrl.recv()
        if req is None:
            return
        root,cut,mode=req;events=wire_events(Path(root),cut,mode);ctrl.send("ready");epoch=ctrl.recv()
        for rel,payload in events:
            wait(epoch+round(rel*1e9));data.send_bytes(payload)
        data.send_bytes(b"");ctrl.send(len(events))
def consumer(ctrl,data,output):
    import torch
    os.sched_setaffinity(0,{6});torch.set_num_threads(1)
    model=Predictor();model.predict(np.zeros((21,49),dtype='f4'),0.)
    ctrl.send("ready")
    while True:
        q=ctrl.recv()
        if q is None:
            return
        key,cut,epoch=q;feed={name:dict(measured_s=[],received_s=[],values=[]) for name in NAMES}
        packet=None;packets=[];n=0;closed=False
        while CLOCK()<epoch:
            budget=(epoch-CLOCK())/1e9
            if budget<=0 or not data.poll(budget):
                break
            payload=data.recv_bytes();stamp=CLOCK();n+=1
            if not payload:
                closed=True;break
            typ,ts=HEADER.unpack_from(payload);rx=(stamp-epoch)/1e9
            if typ==9:
                mac=payload[HEADER.size:HEADER.size+32];raw=payload[HEADER.size+32:]
                assert hmac.compare_digest(mac,hmac.digest(KEY,raw,"sha256"))
                v=json.loads(raw);packets.append(rx)
                if stamp<=epoch:
                    packet=dict(issued_s=v["issued_sim_s"]-cut,received_s=rx,apply_s=v["apply_sim_s"]-cut,
                        end_s=v["end_sim_s"]-cut,twist=[v[k] for k in ("forward_m_s","left_m_s","yaw_rad_s")])
            else:
                dst=feed[NAMES[typ]]
                if stamp<=epoch:
                    dst["measured_s"].append(ts);dst["received_s"].append(rx);dst["values"].append(np.frombuffer(payload[HEADER.size:],dtype="<f4"))
        begun=CLOCK()
        hist,ages=sample_history(0.,feed)
        y=model.predict(hist,0.,packet)
        wrote=CLOCK();output.send_bytes(OUTPUT.pack(key,epoch,wrote,*y.astype("f4").ravel()))
        state=model.predict(hist,0.)
        while not closed:
            raw=data.recv_bytes();stamp=CLOCK()
            if not raw:
                break
            n+=1;typ,_=HEADER.unpack_from(raw)
            if typ==9:
                packets.append((stamp-epoch)/1e9)
        ctrl.send(dict(plan=packet is not None,plan_receipts=packets,hist_sha=hashlib.sha256(hist).hexdigest(),
            counts={k:len(v["values"]) for k,v in feed.items()},last_age_ms={k:float(v[-1]*1000) for k,v in ages.items()},
            max_age_ms={k:float(v.max()*1000) for k,v in ages.items()},state=state.tolist(),released=wrote,started=begun,consumed=n))
def receiver(ctrl,data):
    os.sched_setaffinity(0,{30})
    while True:
        job=ctrl.recv()
        if job is None:
            return
        payload=data.recv_bytes();arrived=CLOCK();key,epoch,wrote,*values=OUTPUT.unpack(payload)
        assert job==key and len(values)==24 and np.isfinite(values).all()
        ctrl.send(dict(arrived=arrived,epoch=epoch,wrote=wrote,y=np.array(values).reshape(4,6).tolist(),digest=hashlib.sha256(payload).hexdigest()))
def main():
    d=json.loads((TRANSFER/"design.json").read_text());rows=[s for s in d["clips"] if s["branch"] in ("base","cancel","mixed")]
    jobs=[(s,k) for s in rows for k in ("early","late")];np.random.default_rng(576283).shuffle(jobs)
    ctx=mp.get_context("spawn");p,pp=ctx.Pipe();c,cc=ctx.Pipe();a,aa=ctx.Pipe();data,source=ctx.Pipe(False);dest,predict=ctx.Pipe(False)
    procs=[ctx.Process(target=publisher,args=(pp,source)),ctx.Process(target=consumer,args=(cc,data,predict)),ctx.Process(target=receiver,args=(aa,dest))]
    for proc in procs:
        proc.start()
    try:
        assert c.recv()=="ready"
        for i,(s,mode) in enumerate(jobs):
            out=HERE/"runs"/s["clip_id"]/(mode+".json")
            if out.is_file():
                continue
            cut=s["apply"]-.02;p.send((str(TRANSFER/"physical"/s["clip_id"]),cut,mode));assert p.recv()=="ready"
            epoch=CLOCK()+270_000_000;a.send(i);c.send((i,cut,epoch));p.send(epoch)
            received=a.recv();used=c.recv();events=p.recv()
            assert received["epoch"]==epoch and received["wrote"]==used["released"]
            assert used["consumed"]==events and len(used["plan_receipts"])==1
            row=dict(key=s["clip_id"],scenario=mode,family=s["family"],branch=s["branch"],inputs=used,output=received,events=events)
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False)+"\n");tmp.replace(out)
            print(s["clip_id"],mode,flush=True)
    finally:
        for ch in (p,c,a):
            ch.send(None)
        for proc in procs:
            proc.join(2)
            if proc.is_alive():
                proc.terminate();proc.join()
if __name__=="__main__":
    main()
