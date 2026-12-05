"""Independent audit of lamp exposure times, physical scene, byte provenance and delivered RGB scores."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent;RUNS=HERE.parent
sys.path[:0]=[str(RUNS/"north-star-collider-scene-dev-v1"),str(RUNS/"north-star-wall-clock-v1"),str(RUNS.parent/"control_gs")]
import scene_v2
import gather_launcher
from render import Renderer,to_uint8
from photon_restore import filter_rgb

read=lambda p:json.loads(p.read_text())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2,default=lambda v:v.item(),allow_nan=False)+"\n")
FRAME_SHAPE=(216,384,3)
RED=np.array([215,23,23],dtype=np.uint8);GREEN=np.array([23,215,23],dtype=np.uint8)
STENCIL=np.ones((3,3),bool)
def component(a,b,c):
    mask=(a>=80)&(a>=b+55)&(a>=c+45)
    labels,count=ndimage.label(mask,STENCIL)
    return int(np.bincount(labels[mask]).max()) if count else 0
def judge(rgb):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    red=component(r,g,b);green=component(g,r,b)
    label="unknown"
    if red>=max(64,green*2):label="stop"
    if green>=max(64,red*2):label="go"
    return label,red,green

def true_ids(origin,world_rays):
    scene=scene_v2.SPEC
    # Separate analytic first-intersection calculation with competing opaque boxes and room enclosure.
    lo=np.asarray(scene["bounds_min_m"]);hi=np.asarray(scene["bounds_max_m"])
    inv=np.divide(1.,world_rays,out=np.full(world_rays.shape,np.inf),where=np.abs(world_rays)>1e-15)
    sides=(np.where(world_rays>0,hi,lo)-origin)*inv
    z=np.min(np.where(np.abs(world_rays)>1e-15,sides,np.inf),axis=1)
    target=np.zeros(len(z),bool)
    for obj in scene["objects"]:
        a,b=(obj["min_m"]-origin)*inv,(obj["max_m"]-origin)*inv
        near=np.min(np.stack((a,b)),axis=0).max(axis=1);far=np.max(np.stack((a,b)),axis=0).min(axis=1)
        hit=(near>0)&(near<=far)&(near<z)
        target[hit]=obj["id"]==3;z[hit]=near[hit]
    return target

def noise_independent(linear,index,seed):
    rgb=np.empty(FRAME_SHAPE,np.uint8)
    for j in range(6):
        sl=slice(j*36,(j+1)*36);key=[289612,seed,index,1000,8,j]
        read_noise=np.random.default_rng(np.random.SeedSequence(key+[0])).normal(0.,3.,(36,384,3))
        photons=np.random.default_rng(np.random.SeedSequence(key+[1])).poisson(1000*linear[sl])
        rgb[sl]=np.rint(np.clip((photons+read_noise)/1000,0.,1.)*255).astype("u1")
    return rgb

def reproduce(case,i,cam,wit,raw,rest,signal,is_stop):
    with np.load(case/"physics/trajectory.npz") as f:
        ts=f["time_s"];xyz=f["camera_position_m"][0];q=f["camera_orientation_wxyz"][0]
    row=wit["frames"][i];center=(i+.5)/30
    times=center+((np.arange(24)+.5)/24-.5)*.008
    pos=np.stack([np.interp(times,ts,vec) for vec in xyz.T],axis=1)
    rot=Slerp(ts,Rotation.from_quat(q[:,[1,2,3,0]]))(times).as_matrix()
    v=Renderer.__new__(Renderer);scene_v2.fixed_scene(v,None,None,cam["seed"],True);v.call=gather_launcher.load()
    atlas=v.atlas.copy();total=np.zeros((216,384,3),np.float64);areas=[];checked=0
    yy,xx=np.mgrid[3:216:8,3:384:8]
    rays=np.stack([np.ones_like(xx),(191.5-xx)/276,(107.5-yy)/276],axis=2).reshape(-1,3)
    for k,(t,p,r) in enumerate(zip(times,pos,rot)):
        atlas[2]=RED if is_stop and t>=signal else GREEN
        v.atlas=atlas;v.paint(p,r);total+=v.linear
        panel=v.ids==3;areas.append(int(panel.sum()))
        rgb=to_uint8(v.linear).astype("i2")
        chroma=rgb.max(axis=2)-rgb.min(axis=2)
        assert np.array_equal(chroma>65,panel)
        mask=true_ids(p,rays@r.T).reshape(xx.shape)
        assert np.array_equal(mask,panel[yy,xx]),(case.name,i,k,"independent geometry")
        checked+=mask.size
    assert areas==row["panel_pixels"]
    total/=24
    assert sha(to_uint8(total))==row["clean_sha256"],(case.name,i,"clean")
    rebuilt=noise_independent(total,i,cam["seed"])
    assert np.array_equal(rebuilt,raw[i]) and np.array_equal(filter_rgb(rebuilt,1000,8),rest[i]),(case.name,i,"noisy/enhanced")
    return dict(frame_id=i,independent_visibility_rays=checked,clean_noisy_enhanced_exact=True,all_chromatic_pixels_belong_to_world_id3=True,
                min_panel_pixels=min(areas),max_panel_pixels=max(areas),clean_sha256=sha(to_uint8(total)))

def audit(case):
    clip,arm=case.name.rsplit("-",1)
    spec=next(x for x in read(HERE/"design.json")["clips"] if x["clip_id"]==clip);signal=spec["signal_s"]
    cam=read(case/"vision/camera.json");wit=read(case/"vision/lamp-optics.json")
    expected=arm!="go";first_stop=None;first_visible=None;first_majority=None;false=[];decisions=[];visibility=[]
    source=cam["source_sha256"]
    for f,p in {"optical.py":HERE/"optical.py","lamp_detector.py":HERE/"lamp_detector.py","scene_v2.py":RUNS/"north-star-collider-scene-dev-v1/scene_v2.py","scene_avx2_gather.cpp":RUNS/"north-star-wall-clock-v1/scene_avx2_gather.cpp","tile_noise.py":RUNS/"north-star-wall-clock-v1/tile_noise.py","photon_restore.py":RUNS.parent/"control_gs/photon_restore.py"}.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==source[f]
    assert cam["seed"]==spec["scene_seed"] and (wit["scheduled_state"]=="stop")==expected and wit["switch_s"]==signal
    with np.load(case/"vision/camera.npz") as f:raw=f["raw_rgb"];enh=f["enhanced_rgb"]
    assert raw.shape==enh.shape==(102,*FRAME_SHAPE) and len(cam["frames"])==len(wit["frames"])==102
    prev=0.
    for i,(r,w) in enumerate(zip(cam["frames"],wit["frames"])):
        c=(i+.5)/30;op=c-.004;close=c+.004
        assert r["frame_id"]==w["frame_id"]==i and r["center_s"]==c
        assert abs(r["complete_native_s"]-np.ceil((close-1e-10)*200)/200)<1e-9
        assert prev<r["wall_raw_ready_s"]<=r["wall_enhanced_ready_s"]<=r["decision_wall_monotonic_s"];prev=r["decision_wall_monotonic_s"]
        assert r["raw_sha"]==sha(raw[i]) and r["enhanced_sha"]==sha(enh[i])
        label,red,green=judge(enh[i])
        assert (label,red,green)==(r["decision"],r["red_component_px"],r["green_component_px"])
        ts=c+((np.arange(24)+.5)/24-.5)*.008;area=np.array(w["panel_pixels"])
        assert np.allclose(ts,w["subframe_s"],atol=2e-15,rtol=0)
        flags=(ts>=signal)&expected;visible=flags&(area>=64)
        assert np.array_equal(flags,w["stop_subframes"]) and np.sum(visible)==w["visible_stop_subframes"]
        fraction=(flags*area).sum()/area.sum() if area.sum() else 0.
        assert abs(w["stop_pixel_time_fraction"]-fraction)<1e-12
        if len(visibility)<2 and close>=signal:visibility.append(int(area.max()))
        if visible.any() and first_visible is None:first_visible=dict(frame_id=i,subframe_s=float(ts[visible][0]),red_count=int(flags.sum()),fraction=float(fraction))
        if fraction>=.5 and first_majority is None:first_majority=i
        if label=="stop":
            if not visible.any():false.append(i)
            if first_stop is None:first_stop=dict(frame_id=i,center_s=c,close_s=close,complete_native_s=r["complete_native_s"],host_raw_s=r["wall_raw_ready_s"],host_enhanced_s=r["wall_enhanced_ready_s"],host_decision_s=r["decision_wall_monotonic_s"])
        if i in (41,42,43):decisions.append(dict(frame_id=i,stop_subframes=int(flags.sum()),fraction=float(fraction),panel_pixel_range=[int(area.min()),int(area.max())],red_component_px=red,green_component_px=green,delivered_decision=label,enhanced_sha256=r["enhanced_sha"]))
    assert (cam["first_stop"]["frame_id"] if cam["first_stop"] else None)==(first_stop["frame_id"] if first_stop else None)
    check=reproduce(case,42,cam,wit,raw,enh,signal,expected)
    # Save three actual post-filter RGB from the fixed centre/straddling run, without image overlays.
    if arm=="d0":
        out=HERE/"lamp-examples";out.mkdir(exist_ok=True)
        for i in (41,42,43):
            cv2.imwrite(str(out/(clip+f"-{i}-enhanced.png")),cv2.cvtColor(enh[i],cv2.COLOR_RGB2BGR))
    passed=bool(max(visibility)>=64 and not false and ((first_stop is not None and first_visible is not None) if expected else first_stop is None))
    return dict(case=case.name,clip=clip,arm=arm,visible_at_transition=max(visibility)>=64,first_visible=first_visible,
                first_majority_stop_frame=first_majority,first_stop=first_stop,frames=102,false_stop_frames=false,transition=decisions,
                physical_rerender=check,all_rgb_detector_matches=102,all_raw_enhanced_hash_pairs=102,passed=passed)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("cases",nargs="*");args=parser.parse_args()
    path=HERE/"lamp-validation";path.mkdir(exist_ok=True)
    for case_name in args.cases:
        record=audit(HERE/"cases"/case_name);put(path/(case_name+".json"),record);print(case_name,record["passed"],flush=True)
if __name__=="__main__":main()
