"""One predetermined matched-budget decoder adaptation using only previously designated training trajectories."""
import copy
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research-command-only-dev-v1"))
from run_pilot import (A, B, BOTH, CHECKPOINT, CONDITIONS, EVAL, LIB, RUNS, SPAN, TRAIN,
                       MotionFields, body_pose, camera_track, command_stream, control_inputs,
                       fit, grayscale, load_models, load_rollouts, load_stance_clock, maneuver_windows,
                       predict_control, read, reference_tracks, restore, score_track_endpoints, sha,
                       with_stance_stream)
from hybrid_restoration import current_guidance
from train_hybrid import gradient_error, history_indices, to_images
from model import row_batch

SENSOR = "kinematic_sensor_residual"
CASE = "10Hz_20ms"
C = "C_full_immediate"
S = "sensor_guidance"
SPEC = read(HERE / "protocol.json")


def poses(rec, key, command_model):
    row = with_stance_stream(rec, load_stance_clock(LIB))
    scale = np.load(LIB / "imu_scale.npy")
    stream = CONDITIONS[CASE].stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    output = {}
    with np.load(LIB / f"{CASE}-wait0.npz") as weights:
        for arm,mode in ((C,BOTH),(S,SENSOR)):
            params = [weights[f"{mode}_{k}"] for k in ("mean","scale","intercept","weights")]
            x = control_inputs(row,stream,SPAN,0,only_mode=mode)
            output[arm] = predict_control(mode,x,params).astype(np.float32)
    output[B] = body_pose(command_stream(row), row["center"], row["ready"], row["lever"], command_model).astype(np.float32)
    output[A] = np.zeros_like(output[B])
    return output


@torch.no_grad()
def training_patches(train, records, command_model, physical):
    clips = train["clips"]
    rng = np.random.default_rng(SPEC["sampling_seed"])
    steps, batch, patch = SPEC["steps"], SPEC["batch"], SPEC["crop"]
    n = steps * batch
    assert n % len(clips) == 0
    clip_for_slot = rng.permutation(np.repeat(np.arange(len(clips)),n//len(clips)))
    slots = []
    for clip_index in clip_for_slot:
        clip = clips[clip_index]
        slots.append((int(rng.integers(2,clip["frames"])),int(rng.integers(0,216-patch+1)),int(rng.integers(0,384-patch+1))))
    arrays = {name:torch.empty(n, width, patch, patch) for name,width in
              (("video",9),("target",3),("sensor",7),("mixed",7),("row",1))}
    coord = row_batch([0],216,216,"cpu").expand(1,1,216,384)
    for clip_index, clip in enumerate(clips):
        with np.load(TRAIN/"dataset"/clip["clip"],allow_pickle=False) as z:
            raw = z["combined"]
            target = z["target"]
        key = (clip["seed"],clip["raw_index"])
        guidance = poses(records[key],key,command_model)
        for slot in np.flatnonzero(clip_for_slot==clip_index):
            i, y, x = slots[slot]
            crop = (slice(y,y+patch),slice(x,x+patch))
            batch_images = to_images(raw[history_indices(np.array([i]))],"cpu")
            images = batch_images.reshape(1,9,216,384)
            arrays["video"][slot] = images[0,:,crop[0],crop[1]]
            arrays["target"][slot] = torch.from_numpy(target[i,crop[0],crop[1]]).permute(2,0,1).float()/255
            arrays["row"][slot] = coord[0,:,crop[0],crop[1]]
            mixed_arm = (A,B,C)[(slot//batch)%3]
            for name,arm in (("sensor",S),("mixed",mixed_arm)):
                if arm == A:
                    arrays[name][slot].zero_()
                    continue
                _, fields = current_guidance(batch_images[:,0],torch.from_numpy(guidance[arm][i:i+1]),physical,CHECKPOINT)
                arrays[name][slot] = fields[0,:,crop[0],crop[1]]
    return arrays


def train_decoders(arrays, original):
    models = {"original":original}
    timing, losses = {}, {}
    total, batch = SPEC["steps"], SPEC["batch"]
    for arm, key in (("continued_sensor","sensor"),("mixed","mixed")):
        net = copy.deepcopy(original).train()
        optimizer = torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.01)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,total,eta_min=2e-5)
        history = []
        started=perf_counter()
        for step in range(total):
            ids=slice(step*batch,(step+1)*batch)
            video=arrays["video"][ids].contiguous(memory_format=torch.channels_last)
            truth=arrays["target"][ids]
            optimizer.zero_grad(set_to_none=True)
            output=net(video,arrays[key][ids],arrays["row"][ids])
            loss=((output-truth).square()+1e-6).sqrt().mean()+.15*gradient_error(output,truth).mean()
            loss.backward()
            optimizer.step()
            decay.step()
            history.append(float(loss.detach()))
        timing[arm] = perf_counter()-started
        losses[arm] = history
        models[arm]=net.eval()
        torch.save({"mode":CHECKPOINT,"state":net.state_dict(),"step":total,"arm":arm},HERE/f"{arm}.pt")
        print(arm,round(timing[arm],2),"s",flush=True)
    return models,timing,losses


def evaluate(records, test, command_model, physical, models):
    data = []
    for clip in test["clips"]:
        key=(clip["seed"],clip["raw_index"])
        record=records[key]
        estimates=poses(record,key,command_model)
        times=record["center"]
        windows=maneuver_windows(clip,RUNS,times)
        first=len(times)//2 if clip["profile"]=="steady" else min(int(w[1][0]) for w in windows)
        indices=np.arange(first,first+12)
        with np.load(EVAL / clip["clip"],allow_pickle=False) as z:
            raw,sharp,depth=z["combined"],z["target"][indices],z["depth"][indices]
        origins,rot=camera_track(clip,RUNS)(times[indices])
        target=grayscale(sharp)
        truth,_,_=reference_tracks(target[0],depth,origins,rot,max_depth=1)
        gray={"sharp":target}
        scores={}
        for decoder,net in models.items():
            for arm in (A,B,C):
                name=f"{decoder}/{arm}"
                mode = "guided_image" if arm==A else CHECKPOINT
                restored=np.concatenate([restore(raw,chunk,estimates[arm],physical,mode,net,"cpu") for chunk in np.array_split(indices,4)])
                gray[name]=grayscale(restored)
                delta=(restored[:,8:-8,8:-8].astype(np.float32)-sharp[:,8:-8,8:-8])/255
                scores[name]={"psnr_db":float(np.mean(-10*np.log10(np.mean(delta*delta,axis=(1,2,3)).clip(1e-12))))}
        alive,keep,errors=score_track_endpoints(gray,truth,2,2)
        for name,s in scores.items():
            s.update(endpoint_sum_px_192=float(sum(errors[name])),retained=int(alive[name][-1,keep].sum()))
        data.append({"seed":key[0],"clip":clip["clip"],"first_frame":int(first),"eligible":int(keep.sum()),"metrics":scores})
        print(clip["clip"],flush=True)
    return data


def summarize(data):
    seeds={}
    for seed in SPEC["development_evaluation_seeds"]:
        group=[r for r in data if r["seed"]==seed]
        n=sum(r["eligible"] for r in group)
        seeds[str(seed)]={}
        for name in group[0]["metrics"]:
            m=[r["metrics"][name] for r in group]
            seeds[str(seed)][name]={"psnr_db":float(np.mean([s["psnr_db"] for s in m])),
                                    "endpoint_px_192":sum(s["endpoint_sum_px_192"] for s in m)/n,
                                    "retention":sum(s["retained"] for s in m)/n}
    means={method:{m:float(np.mean([r[method][m] for r in seeds.values()])) for m in next(iter(seeds.values()))[method]}
           for method in next(iter(seeds.values()))}
    return means,seeds


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SPEC["sampling_seed"])
    cv2.setNumThreads(1)
    train=read(TRAIN/"dataset/manifest.json")
    train["clips"]=[c for c in train["clips"] if c["split"]=="train"]
    assert len(train["clips"])==24 and {c["seed"] for c in train["clips"]}==set(SPEC["train_seeds"])
    starts=perf_counter()
    physical=MotionFields(216,384,.020,.010)
    training=load_rollouts(TRAIN/"dataset",RUNS,train,SPAN)
    command_model=fit(training)
    original=load_models([CHECKPOINT],TRAIN/"models","cpu")[0][CHECKPOINT]
    arrays=training_patches(train,training,command_model,physical)
    prep_s=perf_counter()-starts
    print("patch preparation",round(prep_s,2),"s",flush=True)
    models,timing,losses=train_decoders(arrays,original)
    del arrays
    test=read(EVAL/"manifest.json")
    assert {c["seed"] for c in test["clips"]}==set(SPEC["development_evaluation_seeds"])
    assert not set(SPEC["train_seeds"]) & set(SPEC["development_evaluation_seeds"])
    outcomes=evaluate(load_rollouts(EVAL,RUNS,test,SPAN),test,command_model,physical,models)
    means,seeds=summarize(outcomes)
    previous=read(HERE.parent/"research-command-only-dev-v1/result.json")
    for old,new in ((A,A),(B,B),("C_full_10Hz_20ms_wait0",C)):
        np.testing.assert_allclose([previous["metrics"][old][m] for m in ("mean_frame_psnr_db","endpoint_px_192","retention")],
                                   [means[f"original/{new}"][m] for m in ("psnr_db","endpoint_px_192","retention")],atol=1e-6)
    hashes={n:sha(p) for n,p in (("original",TRAIN/"models"/f"{CHECKPOINT}.pt"),
                                  ("continued_sensor",HERE/"continued_sensor.pt"),("mixed",HERE/"mixed.pt"))}
    result={"protocol_sha256":sha(HERE/"protocol.json"),"checkpoints_sha256":hashes,"cpu_threads":torch.get_num_threads(),
            "prep_s":prep_s,"training_seconds":timing,"training_loss_per_step":losses,"windows":outcomes,"seed_means":seeds,"means":means}
    tmp=HERE/f".result.{os.getpid()}.json"
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    tmp.replace(HERE/"result.json")
    print(json.dumps(means,indent=2))


if __name__=="__main__":
    main()
