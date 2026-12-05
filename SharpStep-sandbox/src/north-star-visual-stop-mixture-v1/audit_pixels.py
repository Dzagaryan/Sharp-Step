"""Verify closed physical inputs, clocks, stateful RGB results and pre-intervention equivalence."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from mixture import MixtureDetector,detect
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def run():
    design=read(ROOT/"design.json");out=[];prefix=[]
    for s in design["clips"]:
        plans=[];modes={}
        for arm in design["arms"]:
            p=ROOT/"cases"/(s["clip_id"]+"-"+arm)
            assert (p/"finished.txt").is_file()
            mode=arm.startswith("mixture");world=not arm.endswith("go")
            cam=read(p/"vision/camera.json");light=read(p/"vision/lamp-optics.json");actor=read(p/"controller.json")
            pure=[];found=[];false=[];missed=[];source_ok=True
            f=s["phase_frame"];est=MixtureDetector()
            with np.load(p/"vision/camera.npz") as z:
                frames=z["enhanced_rgb"];raw=z["raw_rgb"]
            assert len(frames)==102 and cam["rgb_detector"]==("mixture" if mode else "standard")
            for k,(rec,g) in enumerate(zip(cam["frames"],light["frames"])):
                assert sha(frames[k])==rec["enhanced_sha"] and sha(raw[k])==rec["raw_sha"]
                v=est(frames[k]) if mode else detect(frames[k])
                for key in v:assert rec[key]==v[key],(s["clip_id"],arm,k,key)
                if v["decision"]=="stop":
                    found.append(k)
                    if not g["visible_stop_subframes"]:false.append(k)
                if k==f:phase_out=v
            assert light["frames"][f]["stop_sample_count"]==(s["assigned_red_subframes"] if world else 0)
            if arm!="idealstop":
                tf=(actor["actual_stop_write"] or {}).get("frame_id")
                assert tf==(found[0] if found else None)
                if tf is not None:
                    entry=cam["frames"][tf];w=actor["actual_stop_write"]
                    assert entry["decision_wall_monotonic_s"]<=w["host_monotonic_s"]
                    assert entry["close_s"]<=w["native_s"]+1e-9
            else:
                assert actor["actual_stop_write"]["frame_id"]==-2
                assert abs(actor["actual_stop_write"]["native_s"]-np.ceil(s["signal_s"]*50-1e-8)/50)<1e-8
            with np.load(p/"actual-actions.npz") as z:
                action={k:z[k].copy() for k in ("applied_s","command_body_3","processed_joint_targets_12","raw_actor_12")}
            with np.load(p/"physics/trajectory.npz") as z:tar=(z["time_s"],z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
            modes[arm]=(cam["frames"],action,tar)
            item=dict(clip=s["clip_id"],arm=arm,frames=len(frames),phase_frame=f,phase_out=phase_out,
                    actual_phase_red_pixel_time_fraction=light["frames"][f]["stop_pixel_time_fraction"],phase_red_samples=light["frames"][f]["stop_sample_count"],
                    first_stop_frame=(found[0] if found else None),false_frames=false,visible_first=next((r["frame_id"] for r in light["frames"] if r["visible_stop_subframes"]),None))
            out.append(item)
        for a,b in (("standardstop","mixturestop"),("standardgo","mixturego"),("standardstop","standardgo"),("mixturestop","mixturego")):
            img1,act1,px1=modes[a];img2,act2,px2=modes[b]
            changed=np.flatnonzero(np.any(act1["command_body_3"]!=act2["command_body_3"],axis=1))
            till=float(act1["applied_s"][changed[0]]) if len(changed) else float("inf")
            tc=min(till,s["signal_s"]) if a.endswith("stop") and b.endswith("go") else till
            eligible=[i for i,r in enumerate(img1) if r["close_s"]<=tc+1e-10]
            assert all(img1[i][k]==img2[i][k] for k in ("raw_sha","enhanced_sha") for i in eligible)
            mask=act1["applied_s"]<till-1e-10
            for k in ("processed_joint_targets_12","raw_actor_12"):assert np.array_equal(act1[k][mask],act2[k][mask])
            mask2=px1[0]<till-1e-10
            assert all(np.array_equal(px1[k][mask2],px2[k][mask2]) for k in (1,2))
            prefix.append(dict(clip=s["clip_id"],pair=[a,b],raw_and_enhanced_frames_exact=len(eligible),native_camera_poses_exact=int(mask2.sum()),
              actual_joint_and_actor12_prefix_exact=int(mask.sum()),first_different_body_command_s=(None if not len(changed) else till)))
    (ROOT/"physical-pixel-audit.json").write_text(json.dumps(dict(cases=out,prefixes=prefix,total_delivered=102*len(out),
        unsigned_inputs_supplied_to_detector="complete current enhanced RGB only",all_native_capture_and_restoration_sha=True),indent=2)+'\n')
if __name__=="__main__":cv2.setNumThreads(1);run()
