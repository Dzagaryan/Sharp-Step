"""Replay pre-open sensor and command inputs, then integrate GS10/20 on real poses."""
from pathlib import Path
import argparse
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "north-star-dense-commands-optics-v1"
PHYSICS = HERE.parent / "north-star-dense-commands-dev-v1"
sys.path.insert(0, str(PREVIOUS))
import optics

ARMS = ("S", "P", "F10", "F20", "H", "HP")
optics.ARMS = ARMS
THRESHOLD = 1.913800640424501
GY, GX = np.mgrid[0:5, 0:9]
XX, YY = 16 + (367-16)*GX/8, 8 + (207-8)*GY/4
RAYS = np.stack([np.ones(GX.size), (191.5-XX.ravel())/276, (107.5-YY.ravel())/276],axis=1)
SENSOR = {"S", "P"}
HEADS = ("S", "P", "H", "HP")


def projected_diameter(pre):
    local = (RAYS[None] - pre[:,None,:3]) @ Rotation.from_rotvec(pre[:,3:]).as_matrix()
    pixel = -276*local[:,:,1:]/local[:,:,:1]
    return float(np.median(np.linalg.norm(pixel[None]-pixel[:,None],axis=-1).max(axis=(0,1))))


def decide(ch, center, lock, received, mode):
    pre, ready = optics.predict(ch, "S", lock, True, False)
    if mode in SENSOR:
        score = optics.baseline.old.proxy(pre) if ready else 0.
    else:
        score = projected_diameter(pre) if ready else 0.
    receipt = None
    if mode in ("P", "HP"):
        receipt = next((m for m in reversed(received) if m["sim_s"] <= lock+1e-10
                        and m["packet"]["apply_sim_s"] <= center < m["packet"]["end_sim_s"]), None)
    active = bool(receipt and receipt["packet"]["yaw_rad_s"] != 0)
    short = bool(ready and score >= THRESHOLD)
    return (10 if short or active else 20), score, short, active, receipt


def solve(case, dest):
    recorded = optics.read(PHYSICS/"cases"/case/"choices.json")["frames"]
    received = [r for r in optics.read(PHYSICS/"cases"/case/"bus.json")["events"] if r["kind"]=="observer_received"]
    saved = optics.read(PREVIOUS/"scores"/(case+".json"))
    spec, = [s for s in optics.read(PHYSICS/"design.json")["clips"] if case.startswith(s["clip_id"]+"-")]
    cam = optics.Camera(spec["scene_seed"],"go",1e9,1)
    ch, pose = optics.load_motion(PHYSICS/"cases"/case)
    frames, windows, times = [], [], []
    try:
        for start in range(0,144,12):
            views = []
            for f in range(start,start+12):
                c = (f+.5)/30
                lock = np.floor((c-.020)*200+1e-8)/200
                r = recorded[f]
                sampled = r["sampled_s"]
                assert r["frame_id"]==f and abs(c-r["center_s"])<1e-10 and abs(lock-r["lock_s"])<1e-10
                assert sampled >= lock-1e-10 and sampled < c-.010
                known = [m for m in received if m["sim_s"] <= lock+1e-10]
                choices={"F10":10,"F20":20}
                scores,seen={},None
                duration={}
                # Alternate the order to balance any warmer cache for S or P.
                order = HEADS[f%4:]+HEADS[:f%4]
                for arm in order:
                    t0 = time.perf_counter_ns()
                    ms, score, short, active, receipt = decide(ch,c,lock,known,arm)
                    duration[arm]=(time.perf_counter_ns()-t0)/1e6
                    choices[arm]=ms; scores[arm]=score
                    if arm in SENSOR:
                        assert short==r["sensor_short"] and ms==(10 if r["ms_"+arm]==2 else 20)
                    if arm in ("P","HP"):
                        seen=receipt["packet"]["plan_id"] if receipt else None
                        assert seen==r["receipt_id"] and active==r["plan_active"]
                times.append(duration)
                assert scores["S"]==scores["P"] and scores["H"]==scores["HP"]
                post,_=optics.predict(ch,"S",lock,True,True)
                prev = saved["frames"][f]
                assert optics.fp(post)==prev["post_pose_sha"]
                pos,rot=pose(np.array([c]))
                cam.world.view.atlas=cam.world.atlas["go"]
                cam.world.view.paint(pos[0],rot[0])
                sharp=optics.to_uint8(cam.world.view.linear)
                depth=cam.world.view.depth.copy()
                sharp_hash,depth_hash=optics.fp(sharp),optics.fp(depth)
                assert (sharp_hash,depth_hash)==(prev["sharp_sha"],prev["depth_sha"])
                gray,photo,digests={},{},{}
                independent=f in (0,72,143)
                for ms in (10,20):
                    raw,clean=cam.image(pose,c,ms,f,independent=independent)
                    digests[f"clean{ms}"]=clean
                    photon=optics.filter_rgb(raw,1000,ms)
                    restored=optics.baseline.post_image(raw,ms,post)
                    for name,rgb in (("raw",raw),("wiener",photon),("sensor_post",restored)):
                        tag=f"{name}{ms}"
                        gray[tag]=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                        photo[tag]=optics.psnr(rgb,sharp)
                        digests[tag]=optics.fp(rgb)
                frames.append(dict(frame=f, center_s=c, nominal_lock_s=lock, actual_call_s=sampled,
                                   gs20_open_s=c-.010, gs20_end_s=c+.010,
                                   gs10_open_s=c-.005, gs10_end_s=c+.005,
                                   receipt_id=seen, ms=choices, score_reference8=scores["S"],
                                   score_full20=scores["H"], sharp_sha=sharp_hash,depth_sha=depth_hash,
                                   rgb_sha=digests,full_crop_db=photo,independent_render=independent))
                views.append(dict(gray=gray,sharp=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY),depth=depth,pos=pos[0],rot=rot[0]))
            w=optics.window(frames[-12:],views)
            old=saved["windows"][start//12]
            assert all(w[k]==old[k] for k in ("first","candidates","visible","eligible"))
            windows.append(w)
        dest.mkdir(parents=True,exist_ok=True)
        optics.save(dest/(case+".json"),dict(case=case,frames=frames,windows=windows))
        timing=dest.parent/"timing";timing.mkdir(parents=True,exist_ok=True)
        optics.save(timing/(case+".json"),dict(case=case,cpu=sorted(__import__("os").sched_getaffinity(0)),milliseconds=times))
        print(case,len(frames),flush=True)
    finally:
        cam.close()


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,default=HERE/"scores")
    args=a.parse_args()
    for route in ("dense-01","dense-02","dense-03"):
        for branch in ("A","B","Z"):
            solve(f"{route}-{branch}",args.out)
