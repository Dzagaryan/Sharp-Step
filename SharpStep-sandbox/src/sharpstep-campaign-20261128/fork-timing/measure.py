"""Evaluate physical optical correspondences without exposing future images to the selector."""
from concurrent.futures import ProcessPoolExecutor
import sys
import cv2
import numpy as np

from fork_capture import BRANCHES, HERE, OFFSETS, families, motion, save_npz
from photon_restore import filter_rgb
from render import to_uint8

cv2.setNumThreads(1)
REPEATS = 8
LK = dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))


def observe(radiance, seed):
    rng=np.random.default_rng(seed)
    raw=to_uint8((rng.poisson(1000.*radiance)+rng.normal(0.,3.,radiance.shape))/1000)
    rgb=filter_rgb(raw,1000,8)
    return rgb, cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def project(world,position,orientation):
    cam=(world-position)@orientation
    return np.array([191.5,107.5])-276*cam[:,1:]/cam[:,0,None],cam[:,0]


def correspond(prev, current, pts, world, position, orientation, depth):
    known,z=project(world,position,orientation)
    h,w=current.shape
    inside=(z>0)&(known[:,0]>=1)&(known[:,0]<w-1)&(known[:,1]>=1)&(known[:,1]<h-1)
    nearest=np.rint(known).astype(int).clip([0,0],[w-1,h-1])
    sampled=depth[nearest[:,1], nearest[:,0]]
    visible=inside & (abs(sampled-z) <= (.015+.03*z))
    forward,ok,_=cv2.calcOpticalFlowPyrLK(prev,current,pts,None,**LK)
    back,returned,_=cv2.calcOpticalFlowPyrLK(current,prev,forward,None,**LK)
    accepted=ok.ravel().astype(bool)&returned.ravel().astype(bool)&(np.linalg.norm(back-pts,axis=2).ravel()<=1.5)
    epe=np.linalg.norm(forward[:,0]-known,axis=1)
    return int((accepted & visible & (epe<=1.)).sum()), int(visible.sum()), int(accepted.sum())


def footprint(poses):
    # Rotational / translational five-pose paths projected onto a 3×3 grid at 1.5 m.
    uv=np.array([(x,y) for y in (45.,107.5,170.) for x in (65.,191.5,318.)])
    rays=1.5*np.column_stack([np.ones(len(uv)),(191.5-uv[:,0])/276.,(107.5-uv[:,1])/276.])
    from scipy.spatial.transform import Rotation
    values=[]
    # The learned heads describe GS20. Evaluate their central GS8 interval.
    for knots in poses:
        nodes=np.stack([np.interp(np.linspace(-.004,.004,9),motion.NODES,v) for v in knots.T],axis=1)
        rotation=Rotation.from_rotvec(nodes[:,3:]).as_matrix()
        local=np.einsum("nki,kij->nkj",rays[:,None,:]-nodes[None,:,:3],rotation)
        path=-276*local[:,:,1:]/local[:,:,:1]
        value=np.sqrt(np.mean(np.sum((path-path.mean(1,keepdims=True))**2,axis=2),axis=1))
        values.append(value.mean())
    return np.array(values)


def causal(group):
    heads=motion.load_heads()
    base_head,cmd_head,gain=heads["fast","pre"]
    shared,extra=[],[]
    for branch in BRANCHES:
        directory,spec=group[branch]
        z=motion.load_streams(directory/"physics/trajectory.npz",0)
        sensors={k:z[k] for k in ("time_s","imu","joints","contacts_n")}
        receipt=motion.packet(directory)
        b=receipt["packet"]["apply_sim_s"]
        cut=np.full(3,b-.005)
        c=b+OFFSETS[1:]
        ready=motion.features(sensors,c,cut,"fast")
        base=motion.sensor(ready,base_head,gain)
        plan=motion.plan_features(c,cut,ready[2],receipt)
        aug=base+motion.evaluate_head(plan,cmd_head)
        timestamp,imu=sensors["time_s"],sensors["imu"]
        history,_=motion.observe(timestamp,imu,0.,cut[:1],[0.,.02,.06])
        gyro=history[0,:,:3]
        yaw,command=gyro[0,2],float(receipt["packet"]["yaw_rad_s"])
        assert receipt["sim_s"]<cut[0] and spec["packet"]==receipt["packet"]
        norm=footprint(base)
        shared.append(np.r_[gyro[0],gyro[0]-gyro[1],gyro[1]-gyro[2],np.linalg.norm(gyro[0]),norm])
        extra.append(np.r_[command,abs(command),command-yaw,abs(command-yaw),command*yaw,footprint(aug)-norm])
    s=np.stack(shared)
    np.testing.assert_array_equal(s,np.broadcast_to(s[0],s.shape))
    return s,np.stack(extra)


def measure(job):
    split,fam,group=job
    dst=HERE/"measurements"/split/(fam+".npz")
    if dst.exists():
        return
    with np.load(HERE/"optics"/split/(fam+".npz")) as f:
        data=dict(f)
    seed=group["keep"][1]["scene_seed"]
    s,plan=causal(group)
    shape=(len(BRANCHES),3,REPEATS)
    bank={k:np.empty(shape,"f8") for k in ("correct","visible","accepted","psnr","crop8")}
    texture=[]
    initial=[]
    for repeat in range(REPEATS):
        _,prev=observe(data["prior_raw"],[854191,seed,repeat,0])
        pts=cv2.goodFeaturesToTrack(prev,maxCorners=160,qualityLevel=.01,minDistance=7,blockSize=7)
        if pts is None or len(pts)<4:
            raise ValueError(f"Insufficient observed landmarks in family {fam}")
        uv=pts[:,0]
        q=np.rint(uv).astype(int)
        np.testing.assert_array_equal(uv,q)
        z=data["prior_depth"][q[:,1],q[:,0]]
        rays=np.column_stack([np.ones(len(q)),(191.5-uv[:,0])/276.,(107.5-uv[:,1])/276.])
        world=data["prior_xyz"]+(rays*z[:,None])@data["prior_rot"].T
        uvcheck,_=project(world,data["prior_xyz"],data["prior_rot"])
        np.testing.assert_allclose(uv,uvcheck,atol=1e-5)
        texture.append([prev.mean(),prev.std(),cv2.Laplacian(prev,cv2.CV_32F).std(),len(pts)])
        initial.append(len(pts))
        for branch in range(3):
            for j in range(3):
                rgb,gray=observe(data["raw"][branch,j],[854191,seed,repeat,1,branch,j])
                result=correspond(prev,gray,pts,world,data["xyz"][branch,j],data["rot"][branch,j],data["depth"][branch,j])
                for name,value in zip(("correct","visible","accepted"),result):
                    bank[name][branch,j,repeat]=value
                squared=(rgb.astype("f8")-to_uint8(data["sharp"][branch,j]))**2
                bank["psnr"][branch,j,repeat]=10*np.log10(255**2/squared.mean())
                bank["crop8"][branch,j,repeat]=10*np.log10(255**2/squared[8:-8,8:-8].mean())
    save_npz(dst,dict(**bank,initial=np.array(initial),texture=np.array(texture),sensor=s,command=plan))
    print("measured",split,fam,flush=True)


if __name__=="__main__":
    split=sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(measure,[(split,fam,group) for fam,group in families(split).items()]))
