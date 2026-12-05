"""Registered route scoring with frozen trajectory heads and two published IMU clocks."""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"image-noise-confirm"
sys.path.insert(0,str(HERE.parent/"fast-noisy-decoder"))
from issued import command_streams, motion, predict
sys.path.insert(0,str(HERE.parent/"photon-first"))
from experiment_noise import cal, ex, load_model, mix
sys.path.insert(0,str(HERE.parent/"published-optics"))
import compare


def record(path, ids, stride=1, lag=0.):
    with np.load(path) as z:
        times=z["time_s"][::stride]
        omega=z["imu"][::stride,:3][:,[1,2,0]]*np.array([-1.,-1.,1.])
        centers=z["reference_s"][ids]
    ready=centers+.010
    delivered=times+lag
    n=np.searchsorted(delivered,ready+1e-10,side="right")
    assert (n>=2).all() and (delivered[n-1]<=ready+1e-10).all()
    return dict(reference_s=centers,gs_ready=ready,live_measured=times,
                live_delivered=delivered,live_imu=omega),n


def field(record):
    return compare.gyro_maps(record,"live","gs",(.020,0),(216,384))


def wait_for(path):
    while not path.is_file():
        time.sleep(3)
    return path


@torch.inference_mode()
def deepgyro(net,rgb,guide):
    x=torch.cat((torch.from_numpy(rgb).permute(2,0,1),torch.from_numpy(guide)),dim=0).float()/255
    pred=net(x[None].contiguous(memory_format=torch.channels_last))[0].permute(1,2,0).numpy()
    assert np.isfinite(pred).all()
    return np.rint(255*np.clip(pred,0,1)).astype("u1")


def score_route(key, guided, blind, published, weights):
    src=SOURCE/"prefix" if key=="34" else SOURCE
    ids=motion.read(src/"design.json")["frame_ids"]
    # The upstream metric files are atomic and appear after the frame archive is closed.
    old=motion.read(wait_for(src/"scores"/(key+".json")))
    gyro10=motion.read(wait_for(src/"published"/(key+".json")))
    assert [r["frame"] for r in old]==[r["frame"] for r in gyro10]==ids
    motionfile=src/"motion"/(key+".npz")
    imu,counts=record(motionfile,ids)
    maps=field(imu)
    assert maps.dtype==np.uint8 and maps.shape==(len(ids),2,216,384)
    # Poison every later packet, independently at each of the actual shutter deadlines.
    for j in range(len(ids)):
        later=imu["live_imu"].copy()
        later[counts[j]:]=5e3
        independent=field(dict(imu,reference_s=imu["reference_s"][j:j+1],
                               gs_ready=imu["gs_ready"][j:j+1],live_imu=later))
        assert np.array_equal(independent[0],maps[j])
    state=motion.load_streams(motionfile)
    src_cmd=command_streams(motionfile)
    poses,ok=predict(state,src_cmd,imu["reference_s"],"close",weights)
    true=motion.truth(state,imu["reference_s"]).astype("f4");true[:,2]=0
    assert ok.sum()==len(ids)-1 and np.flatnonzero(~ok).tolist()==[0]
    out=[]
    with np.load(src/"frames"/(key+".npz")) as z:
        index={int(f):j for j,f in enumerate(z["frame_id"])}
        ii=[index[i] for i in ids]
        imgs,refs=z["noisy"][ii],z["sharp"][ii]
    for j,(frame,img,ref) in enumerate(zip(ids,imgs,refs)):
        photon=cal.base_rgb(img,True)
        preds=dict(photon=photon,first_blind=mix(photon,ex.restore(blind,photon,np.zeros((5,6),"f4"),.02),.5),
                   gyro200=deepgyro(published,img,maps[j]))
        for name,p in (("fast_C",poses["issued"][j]),("fast_S",poses["s"][j]),("truth",true[j])):
            preds[name]=mix(photon,ex.restore(guided,photon,p,.02),.5)
        metrics={k:compare.rgb_metrics(out,ref) for k,out in preds.items()}
        for k in ("first_blind","photon"):
            assert abs(old[j]["metrics"][k]["sse"]-metrics[k]["sse"])<1e-7
        assert float(old[j]["metrics"]["raw"]["sse"])==float(np.sum((img.astype("f8")-ref)**2))
        if j==0:
            assert np.array_equal(preds["fast_C"],preds["fast_S"])
        metrics["slow_C"]=old[j]["metrics"]["first_C"]
        metrics["gyro10"]={k:gyro10[j][k] for k in ("psnr","ssim","sse","crop8","n")}
        out.append(dict(frame=frame,metrics=metrics,full_history=bool(ok[j]),
                        gyro200_count=int(counts[j]),gyro10_count=gyro10[j]["samples"],
                        cutoff_s=float(imu["gs_ready"][j]),gyro200_last_s=float(imu["live_delivered"][counts[j]-1]),
                        future_check=True))
    return out


def main(lane,total,threads):
    torch.set_num_threads(threads)
    guided,blind=[load_model(HERE.parent/"photon-first"/(tag+".pt")) for tag in ("first_guided","first_blind")]
    deep=compare.models(["gyro"])["gyro"]
    weights=dict(np.load(HERE.parent/"fast-noisy-decoder/matched-weights.npz"))
    design=motion.read(SOURCE/"design.json")
    old_seeds=set().union(*motion.read(HERE.parent/"fast-noisy-decoder/fit.json")["split_seeds"].values())
    old_seeds.update(c["seed"] for c in motion.read(HERE.parent/"rgb-confirm/design.json")["clips"])
    assert not old_seeds & {s["seed"] for s in design["clips"]}
    for spec in design["clips"][lane::total]:
        key=spec["clip_id"]
        dest=HERE/"records"/(key+".json")
        if dest.is_file():
            continue
        rows=score_route(key,guided,blind,deep,weights)
        compare.save(dest,dict(clip=key,seed=spec["seed"],surface=spec["surface"],profile=spec["profile"],
                               complete=key!="34",affinity=sorted(os.sched_getaffinity(0)),frames=rows))
        print("scored",key,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("lane",type=int);p.add_argument("total",type=int)
    p.add_argument("threads",type=int)
    args=p.parse_args();main(args.lane,args.total,args.threads)
