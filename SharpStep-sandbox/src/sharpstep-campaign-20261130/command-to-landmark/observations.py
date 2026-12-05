"""Project currently detected image features to designated native control-effect times."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from response import HERE, capture

sys.path.insert(0,str(HERE.parent/"causal-frame-fusion"))
sys.path.insert(0,str(capture.OLD/"dynamics-baseline"))
from fusion import measured_rotation
from yaw_preview import GAIN, TAU_S

MID=np.array([191.5,107.5])
F=276.
OFFSETS=(-40, -20, 0, 20, 40)


def rays(uv):
    return np.column_stack((np.ones(len(uv)),(MID-uv)/F))


def project(ray):
    return MID-F*ray[:,1:]/ray[:,:1]


def angular(matrix, uv):
    return project(rays(uv)@matrix)


def mirror_at(image, uv):
    px = np.rint(uv).astype(int)
    px = np.clip(px, (0,0), (383,215))
    return image[px[:,1],px[:,0]]


def images(cam, query, center, frame, seed):
    rad = capture.integrated(cam,query,center,8)
    noise=capture.TileNoise(seed,200,"serial",pin=False)
    noise.prepare(frame,8)
    rgb=capture.filter_rgb_exact(noise.acquire(rad,frame,8),200,8)
    noise.close()
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def visual_pair(previous, current):
    uv = cv2.goodFeaturesToTrack(current,96,.012,8,blockSize=7)
    if uv is None:
        raise ValueError("No observed point")
    xy = uv[:,0,:].astype(float)
    args=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
    past, valid, _ = cv2.calcOpticalFlowPyrLK(current,previous,uv,None,**args)
    check, vv, _ = cv2.calcOpticalFlowPyrLK(previous,current,past,None,**args)
    live = valid[:,0].astype(bool)&vv[:,0].astype(bool)&(np.linalg.norm(check[:,0]-xy,axis=1)<=1.5)
    p = np.where(live[:,None],past[:,0],xy)
    return xy, p, live


def extra_yaw(t0, stop, change_at, diff):
    def integral(t):
        h=max(0.,t-change_at)
        return h+TAU_S*np.expm1(-h/TAU_S)
    return Rotation.from_rotvec([0.,0.,GAIN*diff*(integral(stop)-integral(t0))]).as_matrix()


def run(job):
    phase,src,family,specs = job
    dest=HERE/"data"/phase/(family+".npz")
    if dest.exists():
        return family
    dest.parent.mkdir(parents=True,exist_ok=True)
    horizons=[capture.motion.read(HERE/"horizon.json")["horizon_ms"],capture.motion.read(HERE/"t90.json")["horizon_ms"]]
    store={}
    for j, branch in enumerate(capture.BRANCHES):
        s=specs[branch];directory=src/"physical"/s["clip_id"]
        record=capture.motion.packet(directory)
        pkt=record["packet"]
        b=pkt["apply_sim_s"]
        query,centers,*_=capture.geometry(src,s)
        p0,r0=query(np.array([b-.15]))
        cam=capture.render.Renderer.from_pose(p0[0],r0[0],s["scene_seed"],True)
        cam.call=capture.fast_sharp()
        with np.load(directory/"physics/trajectory.npz") as z:
            t,imu=z["time_s"],z["imu"][0]
            joint,fo=z["joints"][0],z["contacts_n"][0]
            issued,usr=z["body_command_available_s"],z["body_command_m_s_rad_s"][0]
        photo={}
        for ms in OFFSETS:
            cut=round(b+ms/1000,6)
            latest=int(np.flatnonzero(centers+.004+.008<=cut+1e-10)[-1])
            now, old=centers[latest],centers[latest-1]
            for f in (latest-1,latest):
                if f not in photo:
                    photo[f]=images(cam,query,centers[f],f,s["scene_seed"]+411223)
            xy,past,live=visual_pair(photo[latest-1],photo[latest])
            pc,rc=query(np.array([now]))
            cam.paint(pc[0],rc[0])
            source_depth=mirror_at(cam.depth,xy)
            world=(rays(xy)*source_depth[:,None])@rc[0].T+pc[0]
            cur_id=np.searchsorted(issued,cut+1e-10,side="right")-1
            actual=usr[cur_id,2]
            ii=np.searchsorted(t,cut+1e-10,side="right")-1
            w=imu[:,:3]
            past_curve=measured_rotation(t,w,old,now,cut)
            observed=angular(past_curve,past)
            res=xy-observed
            res[~live]=0
            passive=(xy-past)
            iz=np.searchsorted(t[::4]+.020,cut+1e-10,side="right")-1
            ip=np.searchsorted(t[::2]+.005,cut+1e-10,side="right")-1
            assert iz>=0 and ip>=0 and t[::4][iz]+.020<=cut+1e-9 and t[::2][ip]+.005<=cut+1e-9
            conditioning=np.r_[imu[ii],imu[ii]-imu[max(0,ii-4)],joint[::4][iz],np.clip(fo[::2][ip],0,200),usr[cur_id]]
            for h in horizons:
                end=round(cut+h/1000,6)
                pe,re=query(np.array([end]));cam.paint(pe[0],re[0])
                ray=(world-pe[0])@re[0]
                goal=project(ray)
                inside=(ray[:,0]>.02)&(goal[:,0]>=1)&(goal[:,0]<382)&(goal[:,1]>=1)&(goal[:,1]<214)
                zv=mirror_at(cam.depth,goal)
                good=inside&(np.abs(zv-ray[:,0])<np.maximum(.025,.03*ray[:,0]))
                ratio=(end-now)/(now-old)
                base=measured_rotation(t,w,now,end,cut)
                current=base@extra_yaw(now,end,cut,actual-w[ii,2])
                pp=project(rays(xy)@current)+res*ratio
                uu=float(pkt["yaw_rad_s"]) if record["sim_s"]<=cut+1e-12 else actual
                if ms>=0:
                    np.testing.assert_allclose(actual,uu,atol=1e-6)
                change_at=max(b,cut)
                def shift(target):
                    return project(rays(xy)@current@extra_yaw(now,end,change_at,target-actual))-angular(current,xy)
                plan=shift(uu)
                wrong=shift(specs[capture.BRANCHES[(j+1)%3]]["packet"]["yaw_rad_s"])
                ab=np.tile(conditioning,(len(xy),1))
                data=np.column_stack([xy, (xy-MID)**2/100.,passive,res,pp-xy,live,ab])
                modes=np.array([xy,xy+passive*ratio,angular(base,xy)+res*ratio,pp])
                label=f"{branch}_{ms}_{h}_"
                for k,v in dict(x=data,xy=xy,goal=goal,valid=good,base=modes,plan=plan,wrong=wrong,
                                delivered=record["sim_s"],cut=cut,latest_source=now,actual_yaw=actual).items():
                    store[label+k]=np.asarray(v)
    tmp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**store);tmp.replace(dest)
    return family


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["dev","transfer","fresh"])
    args=p.parse_args();cv2.setNumThreads(1)
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(run,capture.jobs(args.phase)):
            print("committed",name,flush=True)
