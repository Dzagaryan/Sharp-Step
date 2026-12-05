"""Score native GS restoration on the frozen development windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from restoration_gs import (ARCHIVE, CORPUS, HEIGHT, PUBLISHED, RUN, WIDTH, load_network,
                            load_poses, rays, restore_frame, trajectory)
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints


def window_starts(spec):
    center = next((p[0] for p in spec["command_waypoints"] if 0 < p[0] < 5), 1.5)
    return [0, round(30*center), 100]


def scores_rgb(rgb, sharp):
    a = sharp[:,8:-8,8:-8].astype(np.float32)/255
    b = rgb[:,8:-8,8:-8].astype(np.float32)/255
    psnr = -10*np.log10(((a-b)**2).mean((1,2,3)).clip(1e-12))
    ssim = []
    def blur(x):
        return cv2.GaussianBlur(x,(11,11),1.5)[5:-5,5:-5]
    for pred, ref in zip(b,a):
        mx,my = blur(pred),blur(ref)
        vx,vy = blur(pred*pred)-mx*mx,blur(ref*ref)-my*my
        cov = blur(pred*ref)-mx*my
        ssim.append(float((((2*mx*my+.0001)*(2*cov+.0009))/
                           ((mx*mx+my*my+.0001)*(vx+vy+.0009))).mean()))
    return {"psnr_db":float(psnr.mean()),"ssim":float(np.mean(ssim))}


def measure(rgb, sharp, truth):
    images = {"sharp":grayscale(sharp),"method":grayscale(rgb)}
    alive,keep,error = score_track_endpoints(images,truth,2,2)
    return scores_rgb(rgb,sharp) | {"near_sharp_eligible":int(keep.sum()),
            "near_tracked":int(alive["method"][-1,keep].sum()), "near_epe_sum":float(np.sum(error["method"]))}


def sharpstep_windows(raw, depth, poses, starts, networks):
    grid = rays()
    # Each arm sees the same noisy/degraded frames, independent of target and tracking.
    arms = {"archived_S":("archive","S_joint"),"rgb":("rgb",None),
            "shared_zero":("shared",None),"body":("shared","body"),"gyro":("shared","gyro"),
            "S":("shared","S_joint"),"C":("shared","C_joint"),
            "oracle_pose":("shared","oracle"),"oracle_depth":("shared","oracle")}
    for j,start in enumerate(starts):
        indices = np.arange(start,start+12)
        yield j,"raw",raw[indices]
        for name,(network,arm) in arms.items():
            images = []
            for k in indices:
                guidance = None if arm is None else poses[arm][k]
                images.append(restore_frame(raw,k,guidance,grid,networks[network],
                                             depth[k] if name=="oracle_depth" else 1.5))
            yield j,name,np.stack(images)


def published_windows(raw, motion, starts, networks):
    from published import gyro_maps
    times = motion["time_s"][::20]
    sensor = motion["imu"][::20][:,[1,2,0,4,5,3]] * [-1,-1,1,-1,-1,1]
    for j,start in enumerate(starts):
        picks = np.arange(start,start+12)
        time = motion["reference_s"][picks]
        central = torch.from_numpy(raw[picks]).permute(0,3,1,2).float().div_(255)
        yield j,"raw",raw[picks]
        for name,net in networks.items():
            inp = central
            if name == "deepgyro_adapted":
                if j != 1:
                    continue
                data = {"reference_s":time,"blur_only_ready":time+.010,"sparse_measured":times,
                        "sparse_delivered":times+.020,"sparse_imu":sensor}
                field = gyro_maps(data,"sparse","blur_only",(.020,0),(HEIGHT,WIDTH))
                inp = torch.cat((central,torch.from_numpy(field).float()/255),dim=1)
            outputs = []
            for frame in inp.split(1):
                output = net(frame.contiguous(memory_format=torch.channels_last))
                outputs.append(output.clamp_(0,1).mul_(255).round_().to(torch.uint8).permute(0,2,3,1).numpy())
            yield j,name,np.concatenate(outputs)


def loaded(group):
    if group == "internal":
        return {name:load_network(path) for name,path in (("archive",ARCHIVE),("rgb",RUN/"rgb.pt"),("shared",RUN/"shared.pt"))}
    sys.path.insert(0,str(PUBLISHED))
    from published import DeepGyro
    networks = {}
    for name,filename in (("deepblind","DeepBlind.hdf5"),("deepgyro_adapted","DeepGyro.hdf5")):
        net = DeepGyro(PUBLISHED/filename)
        if name == "deepgyro_adapted":
            checkpoint = torch.load(PUBLISHED/"DeepGyro-Go2.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(checkpoint["model"])
        networks[name] = net.to(memory_format=torch.channels_last).eval()
    return networks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("internal","published"))
    parser.add_argument("--split",choices=("validation","test"),default="validation")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--clips",nargs="+",help="Optional disjoint work shard within the chosen split")
    args = parser.parse_args()
    if args.split=="test" and not (RUN/"joint-test-freeze.json").exists():
        raise RuntimeError("The test split requires the jointly recorded method freeze")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    nets = loaded(args.group)
    clips = [s for s in json.loads((CORPUS/"design.json").read_text())["clips"] if s["split"]==args.split]
    output = RUN / f"{args.split}-{args.group}"
    output.mkdir(exist_ok=True)
    for spec in clips:
        name = spec["clip_id"]
        if args.clips and name not in args.clips:
            continue
        path = output/f"{name}.json"
        if path.is_file():
            continue
        started = perf_counter()
        starts = window_starts(spec)
        with np.load(CORPUS/"frames"/f"{name}.npz") as z:
            raw,sharp,depth = z["blur_20ms"],z["target"],z["depth_z_m"]
        with np.load(CORPUS/"motion"/f"{name}.npz") as motion:
            if args.group=="internal":
                poses,origins,rot = load_poses(name,True)
                outputs = sharpstep_windows(raw,depth,poses,starts,nets)
            else:
                origins,r = trajectory(motion)(motion["reference_s"])
                rot = r.as_matrix()
                outputs = published_windows(raw,motion,starts,nets)
            geometry,rows = [],[]
            for first in starts:
                stop = first+12
                g,cnt,_ = reference_tracks(grayscale(sharp[first:first+1])[0],depth[first:stop],
                                           origins[first:stop],rot[first:stop],max_depth=1.0)
                geometry.append(g)
                rows.append(dict(start_frame=first,near_detected=int(cnt),near_visible=int(g.shape[1]),scores={}))
            for window,arm,rgb in outputs:
                first = starts[window]
                rows[window]["scores"][arm] = measure(rgb,sharp[first:first+12],geometry[window])
        descriptor = json.loads((CORPUS/"clips"/f"{name}.json").read_text())
        report = dict(clip=name, seed=spec["seed"], surface=spec["surface"],profile=spec["profile"],windows=rows,
                      elapsed_s=perf_counter()-started,cpu_threads=args.threads,
                      frame_archive_sha256=descriptor["artifact_sha256"][f"frames/{name}.npz"])
        if args.group=="internal":
            report["weight_sha256"] = {key:hashlib.sha256(p.read_bytes()).hexdigest() for key,p in
                                      (("archive",ARCHIVE),("rgb",RUN/"rgb.pt"),("shared",RUN/"shared.pt"))}
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        tmp.replace(path)
        print(name,round(report["elapsed_s"],2),flush=True)


if __name__=="__main__":
    main()
