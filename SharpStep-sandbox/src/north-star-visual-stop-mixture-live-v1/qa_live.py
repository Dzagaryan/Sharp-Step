"""Independent recheck of every input, decoded RGB, sensor-only restoration and event exposure."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;BASE=RUNS/"north-star-visual-stop-live-v1";DEV=RUNS/"north-star-visual-stop-dev-v1";MIX=RUNS/"north-star-visual-stop-mixture-v1"
sys.path[:0]=[str(MIX),str(DEV),str(BASE),str(RUNS/"north-star-command-live-dev-v1"),str(RUNS.parent/"control_gs")]
from mixture import MixtureDetector,detect
from lamp_audit import noise_independent
from heads import LiveHead
from optical import LampWorld,to_uint8
read=lambda p:json.loads(p.read_text());sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def case_check(case,spec):
    arm=case.name.split("-",2)[-1];mix=arm.startswith("mixture")
    cam=read(case/"vision/camera.json");ctrl=read(case/"controller.json");source=read(case/"vision/optical-ingress.json")
    assert cam["restoration"]=="live-frozen-sensor-only-S" and source["arm"]=="S" and set(source["signals"])=={"imu","joint","stance"}
    source_path=MIX/"mixture.py" if mix else DEV/"lamp_detector.py"
    assert cam["rgb_detector_sha256"]==hashlib.sha256(source_path.read_bytes()).hexdigest()
    with np.load(case/"vision/camera.npz") as z:raw=z["raw_rgb"];enh=z["enhanced_rgb"]
    with np.load(case/"physics/trajectory.npz") as z:
        t=z["time_s"];p=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0];imu=z["imu"][0];joints=z["joints"][0];force=z["contacts_n"][0]
    seed=spec["scene_seed"];switch=spec["signal_s"]
    j=spec["phase_frame"];times=(j+.5)/30+((np.arange(24)+.5)/24-.5)*.008
    x=np.stack([np.interp(times,t,v) for v in p.T],axis=1)
    r=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(times).as_matrix()
    world=LampWorld(seed,"go" if arm.endswith("go") else "stop",switch)
    radiance,red,area=world.acquire(times,x,r)
    assert sum(red)==(0 if arm.endswith("go") else spec["assigned_red_subframes"])
    assert sha(to_uint8(radiance))==cam["frames"][j]["clean_sha"] and np.array_equal(noise_independent(radiance,j,seed),raw[j])
    classifier=MixtureDetector() if mix else detect
    equal_rest=0;diff_max=0;rest_stats=[];go_errors=[];first=None
    with tempfile.TemporaryDirectory() as temp:
        head=LiveHead(temp,seed,"sensor",102,capture="motion_s",restoration="photon_s",light=1000,subframes=24,trace_only=True)
        head.choose=lambda cutoff:(8,"common-fixed-native-lamp")
        for ix,tm in enumerate(t):
            head.telemetry(tm,imu[ix,:3],imu[ix,3:],joints[ix,:12],joints[ix,12:],force[ix])
            prev=len(head.plan);head.prepare_exposures(tm)
            for i in range(prev,len(head.plan)):
                plan=head.plan[i];record=cam["frames"][i];c=(i+.5)/30
                assert plan["exposure_ms"]==8 and abs(plan["lock_s"]-cam["preparations"][str(i)]["native_lock_s"])<1e-9
                reproduced=head.restored_image(dict(index=i,center=c,raw=raw[i],cutoff=c+.004),None)
                same=np.array_equal(reproduced,enh[i]);equal_rest+=int(same)
                if not same:
                    diff_max=max(diff_max,int(np.max(abs(reproduced.astype("i2")-enh[i]))))
                    rest_stats.append(i)
                assert sha(raw[i])==record["raw_sha"] and sha(enh[i])==record["enhanced_sha"]
                doc=classifier(enh[i]);assert all(doc[k]==record[k] for k in doc)
                if doc["decision"]=="stop":
                    if first is None:first=i
                    subt=c+((np.arange(24)+.5)/24-.5)*.008
                    if arm.endswith("go") or not np.any(subt>=switch):go_errors.append(i)
    assert len(cam["frames"])==102 and (ctrl["actual_stop_write"]["frame_id"] if ctrl["actual_stop_write"] else None)==first and not go_errors
    return dict(case=case.name,arm=arm,phase_probe_id=j,first_rgb_stop=first,phase_red_subframes=sum(red),
        phase_min_visible_panel_pixels=min(area),phase_clean_and_noisy_reintegrated_bitwise=True,live_delivered_raw_and_enhanced_sha=102,
        registered_detector_per_frame_exact=102,sensor_restoration_replayed_exact=equal_rest,restoration_max_difference_levels=diff_max,
        differing_restoration_frames=rest_stats)
def main():
    cv2.setNumThreads(1);design=read(HERE/"design.json");rows=[]
    for s in design["clips"]:
        for arm in design["arms"]:
            p=HERE/"cases"/(s["clip_id"]+"-"+arm);assert (p/"finished.txt").is_file()
            rows.append(case_check(p,s))
    assert all(r["sensor_restoration_replayed_exact"]==102 for r in rows),[(r["case"],r["differing_restoration_frames"]) for r in rows]
    (HERE/"live-pixel-audit.json").write_text(json.dumps(dict(rows=rows,raw_image_pairs=sum(r["live_delivered_raw_and_enhanced_sha"] for r in rows),total_s_restoration_matches=sum(r["sensor_restoration_replayed_exact"] for r in rows)),indent=2)+"\n")
    print("20/20 material transitions and 2040/2040 restoration and detector replays exact")
if __name__=="__main__":main()
