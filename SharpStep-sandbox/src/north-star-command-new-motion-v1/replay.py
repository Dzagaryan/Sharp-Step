"""Eight fixed physical trajectories with archived camera, real issued commands and registered hypothetical shutter changes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import json
import sys
import subprocess

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"north-star-edge-confirm-v1"
FROZEN=HERE.parent/"north-star-window-command-live-v1"
sys.path.insert(0,str(FROZEN))
from input_features import MODAL,MODES,PREVIEW,fp,read,streams,predict,weights,np,cv2,Rotation
from input_audit import old,post_image,within,quality,Slerp,LampWorld,to_uint8,filter_rgb
POLICIES=("B","BP","AP","S","P","FP")
ANCHORS=("F2_raw","F2_filter","F8_raw","F8_filter")
WINDOW=list(range(36,48))
FRACTIONS=(np.arange(24)+.5)/24-.5
DESIGN=read(SOURCE/"design.json")
CUT=read(FROZEN/"input-audit-training.json")["thresholds"]
OLD=read(FROZEN/"design.json")
ASSIGNED=sorted([x for x in DESIGN["order"] if x[0].startswith("edge-confirm-") and x[2:]==["S","stop"]])
assert [x[0] for x in ASSIGNED]==[f"edge-confirm-{i:02d}" for i in range(1,9)]
assert len({next(v['seed'] for v in DESIGN['clips'] if v['clip_id']==case[0]) for case in ASSIGNED})==8

def save(path,obj):
    temp=path.with_suffix(".tmp");temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");temp.replace(path)

def witnesses():
    """Only previously known independent motor/observer transport traces; exclude the historical anchor."""
    events=[]
    for (route,branch,policy,stim) in OLD["order"]:
        if policy not in PREVIEW or stim!="stop" or route=="window-02" or branch=="straight":continue
        case=FROZEN/"cases"/("-".join((route,branch,policy,stim)))
        b=read(case/"bus.json");e=old.channel(b,"C",branch)
        issued=next(q for q in b['events'] if q['kind']=='issued')
        with np.load(case/"actual-actions.npz") as a:
            assert np.any(a['command_body_3'][:,2]*e['packet']['yaw_rad_s']>0)
        f36=read(case/"vision/camera.json")['preparations']['36']
        assert e['host_monotonic_s']<f36['host_prepare_s'] and f36['candidate']['receipt_seen']
        events.append(dict(source=case.name,policy=policy,lag_s=e["sim_s"]-issued["sim_s"],packet=e["packet"],wire=e["wire_sha256"]))
    assert len(events)==16 and min(q["lag_s"] for q in events)>=0
    return events

def choose(p,center,lock,ch,receipt):
    k=MODAL[p]
    # Expose only histories the corresponding optical head could have consumed.
    ingress={key:ch[key] for key in MODES[k]}
    pose,valid=predict(ingress,k,lock,True)
    diameter=old.proxy(pose)
    active=False
    if receipt is not None:
        assert p in PREVIEW
        when,packet=receipt
        active=when<=lock+1e-9 and packet["yaw_rad_s"]!=0 and packet["apply_sim_s"]<=center<packet["end_sim_s"]
    return (2 if active or (valid and diameter>=CUT[k]["published_threshold"]) else 8),pose,valid,diameter,active

def make_poses(t,pos,quat):
    sl=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))
    def get(times):
        return np.stack([np.interp(times,t,c) for c in pos.T],axis=-1),sl(times).as_matrix()
    return get

def photons(cam,pose,seed,i,c,ms):
    times=c+FRACTIONS*(ms/1000)
    pos,rot=pose(times)
    lin,red,area=cam.acquire(times,pos,rot)
    return old.independent_noise(lin,seed,i,ms),fp(to_uint8(lin)),int(sum(red))

def run(job):
    idx,assignment,events=job
    os.sched_setaffinity(0,{24+idx%4});cv2.setNumThreads(1)
    route,branch,src,stim=assignment;name="-".join(assignment)
    spec=next(v for v in DESIGN["clips"] if v["clip_id"]==route)
    path=SOURCE/"cases"/name
    assert (path/"finished.txt").is_file()
    v=path/"vision"
    camera=read(v/"camera.json");ing=read(v/"optical-ingress.json")
    assert camera['optical_arm']==camera['policy']==camera['arm']=='S' and not camera['preview_available'] and camera['material']==stim
    bus=read(path/"bus.json")
    assert old.channel(bus,"S",branch) is None
    issued=next(q for q in bus['events'] if q['kind']=='issued')
    received=next(q for q in bus['events'] if q['kind']=='motor_received')
    assert received['wire_sha256']==issued['wire_sha256']
    transports={};receipts={}
    for policy in PREVIEW:
        matching=[e for e in events if e['wire']==issued['wire_sha256'] and e['policy']==policy and e['packet']==issued['packet']]
        assert len(matching)==2
        delay=max(e['lag_s'] for e in matching);when=issued['sim_s']+delay
        receipts[policy]=(when,issued['packet'])
        transports[policy]={"modeled_observer_time_s":when,"measured_prior_lag_s":delay,"provenance":[e['source'] for e in matching]}
    with np.load(path/"physics/trajectory.npz") as z,np.load(path/"actual-actions.npz") as a:
        t,pos,quat=z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0]
        at,aw,body,target=a['applied_s'],a['issued_host_monotonic_s'],a['command_body_3'],a['processed_joint_targets_12']
        imu,joints,contacts=z['imu'][0],z['joints'][0],z['contacts_n'][0]
        ch=streams(t,imu,joints,contacts,at,body,at,target)
        for k,full in (('body_command_m_s_rad_s',body),('joint_target_issued_rad',target)):
            times=z['body_command_available_s' if k.startswith('body') else 'joint_target_available_s']
            match=np.searchsorted(times,at-1e-9);within(times[match],at);assert fp(z[k][0,match])==fp(full)
        within(z['joint_target_rad'][0,np.searchsorted(t,at+.005-1e-9)],target,2e-7)
    for key,h in ing['signals'].items():
        tm,ta,data=ch[key];within(tm,h['t']);within(ta,h['arrived']);assert h['sha256']==fp(data)
    assert set(ing['signals'])==set(MODES['S'])
    seed=spec['scene_seed']; event=spec['signal_s']
    assert (WINDOW[-1]+.5)/30+.004<event
    pose=make_poses(t,pos,quat)
    cam=LampWorld(seed,stim,event)
    with np.load(v/"camera.npz") as z:real,enhanced=z["raw_rgb"],z["enhanced_rgb"]
    with np.load(v/"centers.npz") as z:archp,archr=z["position_m"],z["rotation"]
    assert len(camera["frames"])==len(real)==len(enhanced)==102
    images={p:[] for p in POLICIES+ANCHORS};sharp=[];depth=[];pp=[];rr=[];schedules=[];fallback=[]
    for i,row in enumerate(camera["frames"]):
        c=(i+.5)/30;lock=np.floor((c-.020)*200+1e-8)/200
        prep=camera["preparations"][str(i)]
        within(lock,prep['native_lock_s']);pd=prep['candidate']
        nominal,pre,valid,sc,act=choose("S",c,lock,ch,None);assert not act
        within(sc,pd['score_px'],1e-7);assert pd['ms']==nominal==prep['candidate']['ms'] and pd['sensor_ready']==valid
        ms=row['exposure_ms'];assert prep['ms']==ms
        if nominal!=ms:
            assert prep['selection']=='missed-programming-fallback';fallback.append(i)
        raw,clean,nstop=photons(cam,pose,seed,i,c,ms)
        assert np.array_equal(real[i],raw) and fp(raw)==row["raw_sha"] and clean==row["clean_sha"],(name,i,"integrated independent raw")
        sensor_post=predict({k:ch[k] for k in MODES['S']},"S",lock,True,True)[0]
        frame=post_image(raw,ms,sensor_post)
        assert np.array_equal(frame,enhanced[i]) and fp(frame)==row["enhanced_sha"],(name,i,"actual S")
        if i not in WINDOW:continue
        assert nstop==0
        if np.any(abs(at-lock)<1e-9):assert prep['host_maps_ready_s']<=aw[round(lock*50)]
        raster={ms:raw};other=8 if ms==2 else 2
        raster[other],_,nstop=photons(cam,pose,seed,i,c,other);assert nstop==0
        positions,rot=pose([c]);within(positions[0],archp[i]);within(rot[0],archr[i])
        cam.view.atlas=cam.atlas['go'];cam.view.paint(positions[0],rot[0])
        sharp.append(to_uint8(cam.view.linear));depth.append(cam.view.depth.copy());pp.append(positions[0]);rr.append(rot[0])
        evidence={"frame":i,"native_S_ms":ms,"lock_s":lock,"choices":{}}
        for p in POLICIES:
            k=MODAL[p]
            ms_p,pose_pre,ok,score,active=choose(p,c,lock,ch,receipts.get(p))
            if p in PREVIEW:
                when,packet=receipts[p]
                assert choose(p,c,lock,ch,(when+.005,packet))[0]==ms_p
            # Only the observed assembly can exhibit a measured fallback. Counterfactual is the registered exposure decision.
            if p=='S':ms_p=ms
            post=predict({key:ch[key] for key in MODES[k]},k,lock,True,True)[0]
            output=post_image(raster[ms_p],ms_p,post)
            if p=='S':np.testing.assert_array_equal(output,enhanced[i])
            evidence['choices'][p]=dict(ms=ms_p,pre_pose=fp(pose_pre),post_pose=fp(post),score_px=score,preview_active=active,image_sha=fp(output))
            images[p].append(output)
        for length in (2,8):
            images[f'F{length}_raw'].append(raster[length])
            images[f'F{length}_filter'].append(filter_rgb(raster[length],1000,length))
        schedules.append(evidence)
    assert len(schedules)==12
    data={};rawref=np.stack(images["F8_raw"])
    for policy,arrays in images.items():
        q=quality(sharp,depth,np.stack(pp),np.stack(rr),rawref,np.stack(arrays))
        if not data:support=q['eligible'];sharp_sha=q['reference_sha']
        assert support==q['eligible'] and sharp_sha==q['reference_sha']
        data[policy]=dict(q['scores']['available'],image_sha=fp(np.stack(arrays)))
    result=dict(route=route,branch=branch,seed=spec['seed'],scene_seed=seed,native_S_full_stream_rgb8_checked=102,native_S_fallback=fallback,
     source_sha256={key:fp(v[2]) for key,v in ch.items()},wire=issued['wire_sha256'],issued=issued['sim_s'],
     motor_received=received['sim_s'],new_visual_observer=False,transferred_receipts=transports,schedule=schedules,metrics=data,
     common_eligible=support,sharp_sha=sharp_sha,nearest_event_margin_ms=1000*(event-(47.5/30+.004)))
    save(HERE/"cases"/(route+".json"),result);print(name,flush=True)

def main():
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=HERE,check=True)
    assert os.sched_getaffinity(0)=={24,25,26,27}
    e=witnesses();save(HERE/"transport.json",e)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(i,a,e) for i,a in enumerate(ASSIGNED)]))

if __name__=="__main__":main()
