"""Recover phase, exposure integration, detector and motor provenance from the physical trace."""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent.parent/"north-star-window-command-live-v1"))
from input_audit import read,fp,cv2,np,old,post_image,predict,streams,Rotation,Slerp,LampWorld,to_uint8,MixtureDetector

def main():
    cv2.setNumThreads(1)
    case=here/"cases/edge-confirm-02-right-S6-stop"
    assert (case/"finished.txt").is_file() and not (case/"failed.txt").is_file()
    v=case/"vision";camera=read(v/"camera.json");rows=camera["frames"];a=read(case/"identity.json")
    requested=np.arange(102);centers=(requested+.5)/30+.006;locks=np.floor((centers-.020)*200+1e-8)/200
    assert a["camera_phase_s"]==.006 and a["arm"]=="S6" and not a["preview_available"]
    assert old.channel(read(case/"bus.json"),"S","right") is None
    ctl=read(case/"controller.json")
    both=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
    with np.load(case/"physics/trajectory.npz") as z,np.load(case/"actual-actions.npz") as ac:
        t=z["time_s"];pos=z["camera_position_m"][0];ori=z["camera_orientation_wxyz"][0];imu=z["imu"][0];joints=z["joints"][0];force=z["contacts_n"][0]
        at=ac["applied_s"];host_actions=ac["applied_host_monotonic_s"];actor=ac["raw_actor_12"]
        channels=streams(t,imu,joints,force,at,ac["command_body_3"],at,ac["processed_joint_targets_12"])
    ing=read(v/"optical-ingress.json")
    assert set(ing["signals"])=={"imu","joint","stance"} and ing["telemetry_callbacks"]==len(t)==697
    for k,case_signal in ing["signals"].items():
        ts,arrival,values=channels[k];both(ts,case_signal["t"]);both(arrival,case_signal["arrived"]);assert fp(values)==case_signal["sha256"]
    with np.load(v/"camera.npz") as z:raw=z["raw_rgb"];enh=z["enhanced_rgb"]
    with np.load(v/"motor-rgb.npz") as z:
        ids=z["frame_id"];np.testing.assert_array_equal(z["enhanced_rgb"],enh[ids])
    ms=np.array([r["exposure_ms"] for r in rows]);times=centers[:,None]+((np.arange(24)+.5)/24-.5)[None,:]*(ms[:,None]*.001)
    quat=Slerp(t,Rotation.from_quat(ori[:,[1,2,3,0]]))
    xyz=lambda moments:np.stack([np.interp(moments,t,x) for x in pos.T],axis=-1)
    with np.load(v/"centers.npz") as z:both(xyz(centers),z["position_m"]);both(quat(centers).as_matrix(),z["rotation"])
    with np.load(case/"wall-clock.npz") as z:wall=z["observed_host_monotonic_s"];both(t,z["native_time_s"])
    with np.load(v/"exposure-clock.npz") as clock:
        both(clock["center_native_s"],centers);both(clock["cutoff_native_s"],locks);both(clock["subframe_native_s"],times)
        both(clock["center_observed_host_s"],np.interp(centers,t,wall));both(clock["capture_complete_native_s"],t[np.searchsorted(t,centers+ms/2000-1e-9)])
        assert np.all(clock["program_called_native_s"]<clock["open_native_s"])
    world=LampWorld(a["scene_seed"],"stop",ctl["signal_s"]);detector=MixtureDetector();recovered=[]
    for i,(r,c,m,sub,lock) in enumerate(zip(rows,centers,ms,times,locks,strict=True)):
        assert r["frame_id"]==i and r["center_s"]==c and camera["preparations"][str(i)]["native_lock_s"]==lock
        linear,flags,area=world.acquire(sub,xyz(sub),quat(sub).as_matrix())
        expected_raw=old.independent_noise(linear,a["scene_seed"],i,m);pose,_=predict(channels,"S",lock,True,True)
        expected_rgb=post_image(expected_raw,m,pose)
        assert fp(to_uint8(linear))==r["clean_sha"] and np.array_equal(expected_raw,raw[i]) and fp(raw[i])==r["raw_sha"],i
        assert np.array_equal(expected_rgb,enh[i]) and fp(enh[i])==r["enhanced_sha"] and detector(expected_rgb)["decision"]==r["decision"],i
        j=None
        if i in ids:
            j=round(r["ack_native_s"]*50);both(r["ack_wall_s"],host_actions[j])
            assert r["consumer_rgb_sha256"]==fp(expected_rgb) and r["ack_actor_sha256"]==fp(actor[j]) and r["publish_before_wall_s"]<=r["poll_wall_s"]<=r["ack_wall_s"]
        recovered.append(dict(frame=i,ms=int(m),center_native_s=c,lock_native_s=lock,stop_samples=sum(flags),panel_min_px=min(area),
            noise_sha=fp(expected_raw),restored_sha=fp(expected_rgb),actual_motor_tick=j))
    shift=np.linalg.norm(xyz(centers)-xyz(centers-.006),axis=1)
    out=dict(success=True,case=case.name,phys_samples=len(t),motor_ticks=len(at),frames=len(recovered),acknowledged=len(ids),optical_samples=len(times.ravel()),
        max_center_error_s=float(np.max(np.abs(np.array([r["center_s"] for r in rows])-centers))),sensor_roles=sorted(ing["signals"]),
        world_event_native_s=ctl["signal_s"],shutter_ms_counts={str(n):int((ms==n).sum()) for n in np.unique(ms)},spatial_difference_vs_nominal_center_m={"min":float(shift.min()),"max":float(shift.max())},
        exposure_shift_vs_index_ms=[float(np.min(centers-(requested+.5)/30)*1000),float(np.max(centers-(requested+.5)/30)*1000)],
        rows=recovered)
    (here/"treatment-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in out.items() if k!='rows'})
if __name__=="__main__":main()
