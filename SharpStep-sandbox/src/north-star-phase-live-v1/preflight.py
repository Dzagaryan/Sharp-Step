"""Physical archived camera fixture tests without starting a simulator, timing measurement or hardware."""
import json
from pathlib import Path
import tempfile

from phase_camera import HERE,PHASE,PhaseCamera,active_phase,base,center,np
from heads import LiveHead
from servo_motion import ServoMotion
from optical import LampWorld,to_uint8
from scipy.spatial.transform import Rotation,Slerp
import sys
sys.path.insert(0,str(HERE.parent/"north-star-window-command-live-v1"))
from input_audit import old,fp,cv2

def trial(folder,arm):
    phase=PHASE[arm]; preview=arm.startswith('P')
    pref=json.loads((folder/"identity.json").read_text())
    archived=json.loads((folder/"vision/camera.json").read_text())
    bus=json.loads((folder/"bus.json").read_text())
    packet=next(r["packet"] for r in bus["events"] if r["kind"]=="issued")
    actual=next((r for r in bus["events"] if r["kind"]=="observer_received"),None)
    source=archived["frames"]
    lamp=LampWorld(pref["scene_seed"],"stop",json.loads((folder/"controller.json").read_text())["signal_s"])
    with np.load(folder/"physics/trajectory.npz") as f:
        ticks,p,q=f["time_s"],f["camera_position_m"][0],f["camera_orientation_wxyz"][0]
        imu,joints,force=f["imu"][0],f["joints"][0],f["contacts_n"][0]
    sl=Slerp(ticks,Rotation.from_quat(q[:,[1,2,3,0]]))
    with np.load(folder/"vision/camera.npz") as f:raw_native,enh_native=f["raw_rgb"],f["enhanced_rgb"]
    cam=PhaseCamera.__new__(PhaseCamera);cam.phase_assignment=arm;cam.camera_phase_s=phase;cam.choices={}
    cam.shutter='C_active' if preview else 'S';cam.receipt=None
    livebus=base.Bus(packet["yaw_rad_s"],"C" if preview else "S")
    tests=[];native_match=0
    with tempfile.TemporaryDirectory() as out,active_phase(phase):
        h=LiveHead(out,pref["scene_seed"],"sensor",102,capture="motion_s",restoration="photon_s",light=1000,subframes=24,trace_only=True)
        cam.photon=h;h.camera_phase_s=phase;cam.head=ServoMotion();cam.head.channels=h.motion.channels
        h.choose=cam.choose
        for j,tm in enumerate(ticks):
            h.telemetry(tm,imu[j,:3],imu[j,3:],joints[j,:12],joints[j,12:],force[j])
            if preview and cam.receipt is None:
                got=livebus.receive("observer",tm)
                if got is not None:
                    assert got==packet;cam.receipt=dict(sim_s=tm,packet=got)
                    if actual is not None:assert abs(actual["sim_s"]-tm)<1e-9
            n=len(h.plan);h.prepare_exposures(tm)
            for i in range(n,len(h.plan)):
                row=h.plan[i];c=center(i,phase);ms=row["exposure_ms"]
                assert row["center_s"]==c and row["lock_s"]==np.floor((c-.020)*200+1e-8)/200
                assert cam.choices[i]["cutoff_s"]==row["lock_s"]
                if phase==0:
                    assert ms==source[i]["exposure_ms"]
                    enhanced=h.restored_image(dict(index=i,center=c,raw=raw_native[i],cutoff=c+ms/2000),None)
                    assert np.array_equal(enhanced,enh_native[i]);native_match+=1
                if i in (0,36,47,53,55,101):
                    s=c+base.FRACTIONS*(ms/1000)
                    pos=np.stack([np.interp(s,ticks,col) for col in p.T],axis=1);rot=sl(s).as_matrix()
                    lin,flags,area=lamp.acquire(s,pos,rot);raw=old.independent_noise(lin,pref["scene_seed"],i,ms)
                    if phase==0:
                        assert fp(to_uint8(lin))==source[i]["clean_sha"] and np.array_equal(raw,raw_native[i])
                    else:
                        enhanced=h.restored_image(dict(index=i,center=c,raw=raw,cutoff=c+ms/2000),None)
                    tests.append(dict(i=i,center_s=c,lock_s=row['lock_s'],ms=ms,n_red=sum(flags),raw_sha=fp(raw),enhanced_sha=fp(enhanced)))
            if j%4==0:livebus.publish(tm)
        assert len(h.plan)==102
        if preview:assert cam.receipt and abs(cam.receipt["sim_s"]-1.145)<1e-9
    for ch in livebus.channels.values():ch.close()
    return dict(arm=arm,original=folder.name,centers_and_locks=102,native_enhanced_equal=native_match,
                observer_roles=sorted(livebus.channels),probe=tests)

def main():
    cv2.setNumThreads(1)
    s=next((HERE.parent/"north-star-edge-confirm-v1/cases").glob("edge-confirm-01-*-S-stop"))
    p=HERE.parent/"north-star-window-command-live-v1/cases/window-01-left-P-stop"
    cases=[trial(s,"S0"),trial(p,"P0"),trial(s,"S6"),trial(s,"P6")]
    for i in range(6):
        assert abs(cases[2]["probe"][i]["center_s"]-cases[0]["probe"][i]["center_s"]-.006)<1e-9
    (HERE/"collector-preflight.json").write_text(json.dumps(cases,indent=2)+"\n")
if __name__=="__main__":main()
