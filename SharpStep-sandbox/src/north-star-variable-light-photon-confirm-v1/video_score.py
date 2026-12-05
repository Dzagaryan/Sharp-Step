"""Check the actual native clock and evaluate all delivered material against physical centers."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def video(folder,case,raw,enhanced,kind,opt,witness,phase,starts,mode):
    seq=witness.read(folder/"vision/camera.json")["frames"]
    centers=np.array([u["center_s"] for u in seq])
    with np.load(folder/"physics/trajectory.npz") as z:
        t=z["time_s"];p=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
        np.testing.assert_allclose(t,np.arange(697)*.005,rtol=0,atol=1e-9)
        pos=np.column_stack([np.interp(centers,t,c) for c in p.T])
        rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(centers).as_matrix()
    with np.load(folder/"vision/centers.npz") as z:
        np.testing.assert_allclose(z["position_m"],pos,rtol=0,atol=2e-7)
        np.testing.assert_allclose(z["rotation"],rot,rtol=0,atol=2e-7)
    world=witness.optical.LampWorld(case["scene_seed"],kind,case["signal_s"])
    sharp=[];depth=[]
    for t_,p_,r_ in zip(centers,pos,rot,strict=True):
        world.view.atlas=world.atlas["stop" if kind=="stop" and t_>=case["signal_s"] else "go"]
        world.view.paint(p_,r_)
        sharp.append(phase.to_uint8(world.view.linear));depth.append(world.view.depth.copy())
    wins=[]
    for start in starts:
        end=start+12;v=opt.quality(sharp[start:end],depth[start:end],pos[start:end],rot[start:end],raw[start:end],enhanced[start:end])
        if mode in ("C","CX","RAW"):
            assert v["scores"]["available"]["epe"]==v["scores"]["raw"]["epe"] and v["scores"]["available"]["retention"]==v["scores"]["raw"]["retention"]
        wins.append(dict(first=start,tail=start==90,**v))
    def psnr(image):
        mse=(image.astype("f4")-np.stack(sharp).astype("f4"))**2
        return {k:(10*np.log10(255**2/np.mean(j,axis=(1,2,3),dtype=np.float64))).tolist() for k,j in (("full_db",mse),("crop_db",mse[:,8:-8,8:-8]))}
    return dict(windows=wins,quality_by_frame={"raw":psnr(raw),"available":psnr(enhanced)})

def pace(folder,limits,phase):
    clk=phase.read(folder/"wall-clock.json")
    frames=phase.read(folder/"vision/camera.json")["frames"]
    polls=phase.read(folder/"vision/poll-events.json")["ticks"]
    with np.load(folder/"wall-clock.npz") as w,np.load(folder/"vision/exposure-clock.npz") as z:
        t=w["native_time_s"];host=w["observed_host_monotonic_s"];cs=z["center_observed_host_s"]
        debt=(host-clk["epoch_monotonic_s"]-t)*1000
        age=np.where(np.isfinite(z["ack_host_s"]), 1000*(z["ack_host_s"]-cs),np.nan)
        np.testing.assert_allclose(t,np.arange(697)*.005,atol=1e-9,rtol=0)
    per=[len(c["consumed_ids"]) for c in polls]
    q=lambda x:float(np.quantile(x,.95,method="inverted_cdf"))
    fps=float(101/(cs[-1]-cs[0]));rtf=float(3.48/(host[-1]-host[0]));dp=q(debt);dt=float(debt[-1]);period=q(1000*np.diff(cs))
    matched=sum(x["ack_native_s"] is not None for x in frames);assert matched==sum(per)
    checks=dict(rtf=rtf>=limits["min_rtf"],fps=fps>=limits["min_fps"],debt_p95=dp<=limits["max_p95_native_debt_ms"],
        terminal=dt<=limits["max_terminal_debt_ms"],period=period<=limits["max_p95_period_ms"],ack=matched>=limits["min_acks"])
    return dict(eligible=all(checks.values()),checks=checks,fps=fps,rtf=rtf,debt_p95_ms=dp,terminal_debt_ms=dt,period_p95_ms=period,
        observed_age_ms=[None if np.isnan(x) else float(x) for x in age],all_ticks=len(t),multipacket_polls=sum(n>1 for n in per),
        extra_packets_in_shared_slot=sum(max(0,n-1) for n in per),empty_polls=per.count(0),unconsumed_ids=[i for i,x in enumerate(frames) if x["ack_native_s"] is None])
