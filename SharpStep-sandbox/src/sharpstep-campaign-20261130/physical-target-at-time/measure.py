"""Run the causal estimators first and then open the future stereo images for reference."""
import json,sys
from pathlib import Path
import cv2
import h5py
import hdf5plugin
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from source import H,CACHE,calibration,load,write
from landmarks import project
from prediction import prep,predict,reference


class ShortReferences:
    def __init__(self,rig):
        with h5py.File(CACHE/"short/data.h5") as h:
            self.t=h["ouster/odom/t"][:]
            self.world=h["ouster/odom/map_T_lidart"][:]
            self.ticks=h["robot/low_cmd/t"][:]
            q=h["robot/low_cmd/motor_q"][:,:12]
            assert np.isfinite(q).all() and len(q)==len(self.ticks) and (np.diff(self.ticks)>=0).all()
            left_from_imu=h["calib/imgl_T_imu"][:]
            left_from_lidar=h["ouster/imgl_T_ouster"][:]
        rectify=np.eye(4);rectify[:3,:3]=rig["axes"][0]@left_from_imu[:3,:3].T
        self.lidar_from_rect=np.linalg.inv(rectify@left_from_lidar)
        self.slerp=Slerp(self.t,Rotation.from_matrix(self.world[:,:3,:3]))

    def project(self,now,target,X,k):
        times=np.array([now,target])
        hi=np.searchsorted(self.t,times)
        if (hi==0).any() or (hi==len(self.t)).any() or (self.t[hi]-self.t[hi-1]>.15).any() or not len(X):
            return None
        w=np.tile(np.eye(4),(2,1,1));w[:,:3,:3]=self.slerp(times).as_matrix()
        w[:,:3,3]=np.column_stack([np.interp(times,self.t,a) for a in self.world[:,:3,3].T])
        w=w@self.lidar_from_rect
        delta=np.linalg.inv(w[1])@w[0]
        moved=X@delta[:3,:3].T+delta[:3,3]
        return project(k,moved)

    def tick(self,target):
        j=np.searchsorted(self.ticks,target)
        if not 0<j<len(self.ticks):return None
        cand=self.ticks[j-1:j+1]
        return float(cand[np.argmin(abs(cand-target))])


def main(ride,lane,nlanes):
    cv2.setNumThreads(1)
    if ride=="holdout":
        assert (H/"selection.json").is_file()
    data,_,_=load(ride);rig=calibration(data,ride)
    alt=ShortReferences(rig) if ride=="calibration" else None
    design=json.loads((H/"design.json").read_text())[ride]["windows"]
    outdir=H/"measurements"/ride;outdir.mkdir(parents=True,exist_ok=True)
    for w in design[lane::nlanes]:
        j=w["j"];path=H/"frames"/ride
        with np.load(path/f"{j}-left.npz") as l,np.load(path/f"{j}-right.npz") as r:
            np.testing.assert_array_equal(l["ids"],w["left"]);np.testing.assert_array_equal(r["ids"],w["right"])
            left,right=l["gray"],r["gray"]
        pairs=list(zip(left,right));t_older,t_old,t_now,t_target=w["t"]
        P=prep(pairs[:3],rig)
        def predictions(mode,time):
            return predict(P,rig,data,time,t_old,t_now,t_older,mode)
        requested=t_now+.030
        answers={mode:predictions(mode,requested) for mode in ("forecast","at_target")}
        tick=alt.tick(t_target) if alt else None
        if tick is not None and abs(tick-t_target)<=.001:
            answers["near_motor_packet"]=predictions("at_target",tick)
        # Earliest contact with target pixels is below this line for all policies.
        ids,observed,geom,ncycle,poseok=reference(P,pairs[3],rig)
        sample=dict(j=j,block=w["block"],assigned=len(P["probes"]),other_cells=len(P["donors"]),cycle=int(ncycle),
                    visible=len(ids),ref_pose=poseok,past_pose=P["motion"] is not None,
                    good_past_lk=int(P["good"].sum()),horizon_ms=1000*(t_target-t_now),clock_mismatch_ms=1000*(t_target-requested),
                    near_motor_clock_ms=None if tick is None else 1000*(tick-t_target),
                    motion_px192=(.4*np.linalg.norm(observed-P["uv"][ids],axis=1)).tolist(),
                    depth_m=P["xyz"][ids,2].tolist(),ref_check_px192=(.4*np.linalg.norm(observed-geom,axis=1)).tolist())
        if alt:
            comparison=alt.project(t_now,t_target,P["xyz"][ids],rig["K"][0])
            sample["lidar_px192"]=None if comparison is None else (.4*np.linalg.norm(comparison-observed,axis=1)).tolist()
        if len(ids):
            sample["errors"]={}
            for mode,methods in answers.items():
                sample["errors"][mode]={name:dict(direct=(.4*np.linalg.norm(value[ids]-observed,axis=1)).tolist(),
                                                  geometry=(.4*np.linalg.norm(value[ids]-geom,axis=1)).tolist())
                                          for name,value in methods.items()}
        write(outdir/f"{j}.json",sample)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

