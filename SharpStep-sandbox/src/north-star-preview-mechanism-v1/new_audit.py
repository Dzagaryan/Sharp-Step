"""External signed-step triplets, frozen old-ramp response and same-pixel Photon ablation."""
from audit import ROOT,RUNS,read,write,locks_for,np,projected_pixels,Rotation,Slerp,ServoMotion,OFFSETS
from preview_api import correction
from itertools import combinations
import hashlib
import sys
import tempfile

SRC=RUNS/"north-star-preview-forks-v1"
sys.path[:0]=[str(RUNS/"north-star-collider-scene-dev-v1"),str(RUNS/"north-star-sustained-factorial-v1")]
import scene_v2
scene_v2.install_renderer()
import cv2
cv2.setNumThreads(1)
from replay import restore
from photon_servo import PhotonServo
from render import Renderer,to_uint8
from score_sustained import quality
import score_sustained

BRANCHES=("positive","negative","hold")
MODES=("S","issued","preview60")
C=(np.arange(90)+.5)/30
LOCK=locks_for(C)
MAIN=np.arange(36,48)


def sumsha(b):
    return hashlib.sha256(np.ascontiguousarray(b)).hexdigest()


def take(folder):
    with np.load(folder/"physics/trajectory.npz") as z:
        keys=("time_s","body_command_issued_s","body_command_policy_use_s","body_command_available_s","joint_target_issued_s","joint_target_applied_s",
              "imu","joints","contacts_n","joint_target_issued_rad","body_command_m_s_rad_s","camera_position_m","camera_orientation_wxyz","foot_position_b_m")
        d={k:(z[k][0] if z[k].ndim>=2 else z[k]) for k in keys}
    evt=read(folder/"preview-events.json")["events"]
    select=lambda kind:next(r for r in evt if r["kind"]==kind)
    tx,rx,motor,shut=[select(k) for k in ("issued","observer_received","motor_received","shutter_choice")]
    msg=rx["packet"]
    assert tx["wire_sha256"]==rx["wire_sha256"]==motor["wire_sha256"] and tx["packet"]==msg==motor["packet"]
    assert tx["host_monotonic_s"]<=rx["host_monotonic_s"]<shut["host_monotonic_s"] and shut["observer_packet"]==msg
    assert shut["frame_id"]==36 and abs(shut["sim_s"]-LOCK[36])<1e-10
    d["packet"]=dict(arrived_s=rx["sim_s"],starts_s=msg["apply_sim_s"],yaw_rad_s=msg["yaw_rad_s"],ramp_s=0.,
                     initial_yaw=0.,end_s=msg["end_sim_s"],return_yaw=0.)
    mc=d["body_command_policy_use_s"];yaw=d["body_command_m_s_rad_s"][:,2]
    np.testing.assert_allclose(np.where((mc>=msg["apply_sim_s"]-1e-10)&(mc<msg["end_sim_s"]-1e-10),msg["yaw_rad_s"],0.),yaw,rtol=0,atol=1e-6)
    d["witness"]=dict(issued_s=tx["sim_s"],observer_received_s=rx["sim_s"],motor_received_s=motor["sim_s"],
        executed_s=msg["apply_sim_s"],returned_zero_s=msg["end_sim_s"],real_lead_ms=1000*(msg["apply_sim_s"]-rx["sim_s"]),
        hero_lock_s=shut["sim_s"],strict_sensor_signature=shut["strict_sensor_signature"],wire_sha256=rx["wire_sha256"],
        retained_sha256=hashlib.sha256((folder/"physics/trajectory.npz").read_bytes()).hexdigest())
    return d


def pred(d,heads):
    s=ServoMotion();native=d["time_s"];j=0;out={m:[] for m in MODES}
    for c,l in zip(C,LOCK):
        while j<len(native) and native[j]<=l+1e-10:
            imu=d["imu"][j];joints=d["joints"][j]
            s.telemetry(native[j],imu[:3],imu[3:],joints[:12],joints[12:],d["contacts_n"][j]);j+=1
        baseline=s.predict(c,l,mode="S_joint");out["S"].append(baseline.copy())
        for mode in MODES[1:]:
            # Native sample/optics run before a same-tick physical action publishes its new yaw.
            times=d["body_command_available_s"];eligible=(times>=-1e-9)&(times<l-1e-10)
            yaw=d["body_command_m_s_rad_s"][eligible,2]
            packet=d["packet"] if mode=="preview60" else None
            # Cold window has no full 240-ms yaw history; every admitted prior yaw is zero.
            if not np.any(eligible) or c-.240<times[eligible][0]-1e-12:
                assert not np.any(yaw) and (packet is None or packet["arrived_s"]>l)
                update=0.
            else:
                update=correction(c,l,times[eligible],yaw,heads[mode],packet)
            out[mode].append(baseline+update)
    return {k:np.asarray(v) for k,v in out.items()}


def gold(d,ms):
    times=d["time_s"];q=C[:,None]+np.linspace(-ms/2000.,ms/2000.,5)
    xyz=np.stack([np.interp(q,times,col) for col in d["camera_position_m"].T],axis=2)
    rot=Slerp(times,Rotation.from_quat(d["camera_orientation_wxyz"][:,[1,2,3,0]]))(q.ravel()).as_matrix().reshape(len(C),5,3,3)
    inv=rot[:,2].transpose(0,2,1)
    x=np.einsum("bij,btj->bti",inv,xyz-xyz[:,2:3])
    a=Rotation.from_matrix((inv[:,None]@rot).reshape(-1,3,3)).as_rotvec().reshape(x.shape)
    return np.concatenate((x,a),axis=2)


def sensor_time(ds):
    t=ds[0]["time_s"]
    signals={}
    for k,period,delay in (("imu",20,.02),("joints",4,.02),("contacts_n",2,.005)):
        idx=np.arange(0,len(t),period);exact=np.zeros(len(t),bool);threshold=exact.copy()
        for a,b in combinations(ds,2):
            x=a[k]-b[k]
            exact |= np.any(x!=0,axis=1)
            if k=="imu":
                threshold |= (np.linalg.norm(x[:,:3],axis=1)>=.02)|(np.linalg.norm(x[:,3:],axis=1)>=.2)
            elif k=="joints":
                threshold |= (np.max(abs(x[:,:12]),axis=1)>=.005)|(np.max(abs(x[:,12:]),axis=1)>=.05)
            else:
                threshold |= np.max(abs(x),axis=1)>=5.
        signals[k]={n:float(t[idx[np.flatnonzero(mask[idx])[0]]]+delay) if mask[idx].any() else None for n,mask in (("exact",exact),("threshold",threshold))}
    signals["strong"]={n:min(v[n] for v in signals.values() if v[n] is not None) for n in ("exact","threshold")}
    signals["position_angle_pairs"]={}
    for i,j in combinations(range(3),2):
        a,b=ds[i],ds[j]
        p=np.linalg.norm(a["camera_position_m"]-b["camera_position_m"],axis=1)
        r1,r2=[Rotation.from_quat(d["camera_orientation_wxyz"][:,[1,2,3,0]]) for d in (a,b)]
        angle=np.degrees((r1.inv()*r2).magnitude())
        val={}
        for name,v,threshold in (("angle",angle,.1),("p",p,.001)):
            h=v>=threshold
            for kind,mask in (("first_numerical",v>1e-12),("first_confirmed",h&np.r_[False,h[:-1]])):
                val[name+"_"+kind]=float(t[np.flatnonzero(mask)[0]]) if mask.any() else None
        signals["position_angle_pairs"][BRANCHES[i]+"_"+BRANCHES[j]]=val
    return signals


def image_scores(branch,folder,d,est):
    v=folder/"vision"
    ctr=read(v/"controller.json");st=read(v/"photon-stages.json")
    with np.load(v/"frames.npz") as z:origin,rot=z["origin"],z["rotation"]
    with np.load(v/"photon-rgb.npz") as z:raw=z["noisy_rgb"];original=z["enhanced_rgb"]
    imgs={m:[] for m in MODES};nmatch=0
    with tempfile.TemporaryDirectory() as tmp:
        decoder=PhotonServo(tmp,ctr["seed"],"sensor",90,capture="fixed8",restoration="photon_s",light=1000)
        for i,s in enumerate(st["frames"]):
            assert s["frame_id"]==i and sumsha(raw[i])==s["noisy_rgb_sha256"]
            decoder.plan[i]={"exposure_ms":s["exposure_ms"]}
            for m in MODES:
                im=restore(decoder,est[m][i],s["exposure_ms"],i,raw[i])
                if m=="S":
                    assert sumsha(im)==s["enhanced_rgb_sha256"]==sumsha(original[i]),(folder,i,"S replay")
                    nmatch+=1
                imgs[m].append(im)
    imgs={k:np.stack(arr) for k,arr in imgs.items()}
    windows={}
    for key,starts in (("30",[30]),("36",[36]),("seven",list(range(0,73,12)))):
        score_sustained.WINDOWS=starts
        windows[key]=quality(origin,rot,ctr["scene"],ctr["seed"],imgs)
    view=Renderer.from_pose(origin[0],rot[0],ctr["seed"],True)
    ps={m:[] for m in MODES}
    for i,(p,r) in enumerate(zip(origin,rot)):
        view.paint(p,r);target=to_uint8(view.linear)[8:-8,8:-8].astype(float)
        for m in MODES:
            mse=np.mean((imgs[m][i,8:-8,8:-8].astype(float)-target)**2)
            ps[m].append(float(10*np.log10(255**2/mse)))
    return dict(branch=branch,baseline_live_rgb_exact=nmatch,windows=windows,psnr_all90_mean_db={m:float(np.mean(x)) for m,x in ps.items()})


def triplet(spec,heads):
    clip=spec["clip_id"];folders=[SRC/"cases"/f"{clip}-{name}" for name in BRANCHES]
    ds=[take(path) for path in folders]
    e=ds[0]["packet"]["starts_s"];arr=ds[0]["packet"]["arrived_s"]
    assert len({d["witness"]["strict_sensor_signature"] for d in ds})==1 and all(abs(d["packet"]["arrived_s"]-arr)<1e-10 for d in ds)
    assert [d["packet"]["yaw_rad_s"] for d in ds]==[.85,-.85,0.]
    for k,clock in (("imu","time_s"),("joints","time_s"),("contacts_n","time_s"),("camera_position_m","time_s"),("camera_orientation_wxyz","time_s"),
                    ("foot_position_b_m","time_s"),("body_command_m_s_rad_s","body_command_policy_use_s"),("joint_target_issued_rad","joint_target_issued_s")):
        mask=ds[0][clock]<e-1e-9
        for d in ds[1:]:np.testing.assert_array_equal(ds[0][k][mask],d[k][mask])
    first=sensor_time(ds)
    preds=[pred(d,heads) for d in ds]
    eq=LOCK<first["strong"]["exact"]-1e-10
    for p in preds[1:]:np.testing.assert_array_equal(preds[0]["S"][eq],p["S"][eq])
    output=dict(clip=clip,seed=spec["seed"],strong_sensor_times=first,identical_prefork=True,
                all_three_S_predictions_match_before_first_distinct_packet=int(eq.sum()),
                event_s=e,preview_arrived_s=arr,witness={b:d["witness"] for b,d in zip(BRANCHES,ds)},geometry={})
    for ms in (8,2):
        gg=np.stack([gold(d,ms) for d in ds])
        for depth in (1.,.6):
            truth=np.stack([projected_pixels(tr,depth) for tr in gg])
            mean=truth.mean(axis=0)
            ambiguity=np.sqrt(np.sum((truth-mean[None])**2,axis=-1).mean(axis=(0,2,3)))
            pair={"_".join((BRANCHES[i],BRANCHES[j])):np.sqrt(np.sum((truth[i]-truth[j])**2,axis=-1).mean(axis=(1,2)))/2.
                  for i,j in combinations(range(3),2)}
            errs={};allerr={}
            for m in MODES:
                pp=np.stack([px[m] for px in preds])
                # For both real GS values all requested nodes lie between central +/-5ms native heads.
                offsets=np.linspace(-ms/2000.,ms/2000.,5)
                clipped=np.stack([np.stack([np.stack([np.interp(offsets,OFFSETS,col) for col in row.T],axis=1) for row in branch]) for branch in pp])
                delta=np.stack([projected_pixels(p,depth) for p in clipped])-truth
                sq=np.sum(delta**2,axis=-1);errs[m]=np.sqrt(sq.mean(axis=(0,2,3)));allerr[m]=np.sqrt(sq.mean(axis=(2,3)))
            fr=[]
            for j in range(len(C)):
                fr.append(dict(i=j,center_s=float(C[j]),lock_s=float(LOCK[j]),three_branch_oracle_rms=float(ambiguity[j]),
                  two_branch_oracle_rms={k:float(x[j]) for k,x in pair.items()},
                  strict_first_packet_lead_ms=float((first["strong"]["exact"]-LOCK[j])*1000),plan_received=arr<=LOCK[j]+1e-10,
                  before_execution=LOCK[j]<e-1e-10,prefix_valid=bool(eq[j]),
                  mean_three_branch_ray_rmse={m:float(errs[m][j]) for m in MODES},
                  single_branch_ray_rmse={m:{b:float(allerr[m][i,j]) for i,b in enumerate(BRANCHES)} for m in MODES}))
            output["geometry"][f"gs{ms}_{depth}m"]=fr
    output["images"]={b:image_scores(b,p,d,ps) for b,p,d,ps in zip(BRANCHES,folders,ds,preds)}
    return output


def aggregate(rows):
    out={}
    for key in rows[0]["geometry"]:
        frame=[q for r in rows for q in r["geometry"][key] if q["i"] in MAIN]
        selected=[q for q in frame if q["plan_received"] and q["strict_first_packet_lead_ms"]>=5-1e-6 and q["three_branch_oracle_rms"]>=.1]
        seeds=sum(any(q["i"] in MAIN and q["plan_received"] and q["strict_first_packet_lead_ms"]>=5-1e-6 and q["three_branch_oracle_rms"]>=.1 for q in r["geometry"][key]) for r in rows)
        before=[q for r in rows for q in r["geometry"][key] if q["plan_received"] and q["before_execution"] and q["prefix_valid"]]
        hero=[r["geometry"][key][36] for r in rows]
        def means(qs):
            return {m:float(np.mean([q["mean_three_branch_ray_rmse"][m] for q in qs])) for m in MODES} if qs else {m:None for m in MODES}
        terms=means(frame);early=means(before);admissible=means(selected)
        gain=terms["S"]-terms["preview60"]
        out[key]=dict(all36_seed_frames=terms,mean_gain_S_minus_packet=gain,mean_gain_issued_minus_packet=terms["issued"]-terms["preview60"],
            strict_admissible_frames=len(selected),strict_admissible_seeds=seeds,selected=admissible,
            before_exec_and_matching_prefix=dict(seed_frames=len(before),max_ambiguity=max(q["three_branch_oracle_rms"] for q in before),
                max_pair_ambiguity={k:max(q["two_branch_oracle_rms"][k] for q in before) for k in before[0]["two_branch_oracle_rms"]},
                mean=early,mean_gain=early["S"]-early["preview60"]),
            hero=dict(ambiguity_by_seed=[q["three_branch_oracle_rms"] for q in hero],mean=means(hero)),
            indicated=bool(seeds>=2 and gain>=.020 and selected and admissible["S"]>admissible["preview60"]))
    im={}
    for window in ("30","36","seven"):
        im[window]={}
        for m in MODES:
            groups=[[r["images"][b]["windows"][window]["methods"][m] for b in BRANCHES] for r in rows]
            allr=[v for g in groups for v in g]
            im[window][m]=dict(total_tracks=sum(v["eligible"] for v in allr),total_retained=sum(v["retained"] for v in allr),
                branch_seed_windows=len(allr),supported=sum(v["eligible"]>0 for v in allr),
                equal_seed_and_branch={k:float(np.mean([np.mean([v[k] for v in group]) for group in groups])) if all(v[k] is not None for v in allr) else None for k in ("endpoint_px192","retention_fraction","psnr_db")})
    return dict(geometry=out,images=im,all90_psnr={m:float(np.mean([np.mean([r["images"][b]["psnr_all90_mean_db"][m] for b in BRANCHES]) for r in rows])) for m in MODES},
        all90_existing_S_byte_identity=sum(r["images"][b]["baseline_live_rgb_exact"] for r in rows for b in BRANCHES))


def main():
    design=read(SRC/"design.json")
    assert len(design["order"])==9 and all((SRC/"cases"/("-".join(v))/"load-after.txt").is_file() for v in design["order"])
    heads={}
    for m in MODES[1:]:
        with np.load(ROOT/f"head-{m}.npz") as model:heads[m]={k:model[k] for k in model}
    rows=[]
    for spec in design["clips"]:
        row=triplet(spec,heads);write(ROOT/f"new-{spec['clip_id']}.json",row);rows.append(row)
        print(spec["clip_id"],"validated geometry and RGB",flush=True)
    write(ROOT/"new-summary.json",aggregate(rows))


if __name__=="__main__":
    main()
