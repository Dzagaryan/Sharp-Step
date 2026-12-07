"""Can direct commands or sensors identify absolute floor geometry beyond relative motion?"""
import collections
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from study_data import HERE,Inputs,save_json,write_rows
from data import source
from screen import configure

def collect(split):
    bank=Inputs(split)
    features=[];labels=[];metadata=[]
    for i,r in enumerate(bank.routes):
        z=source(r.r);times=z["time_s"]
        q=z["camera_orientation_wxyz"][:,[1,2,3,0]]
        centers=(np.asarray(r.r["ids"])+.5)/30
        rot=Slerp(times,Rotation.from_quat(q))(centers).as_matrix()
        h=np.interp(centers,times,z["camera_position_m"][:,2])
        # n is world up expressed in the camera frame. For every ray d, floor inverse
        # depth is max(0, -n.d / h). Optical floor in historical train/validation is z=0.
        plane=-rot[:,2,:]/np.maximum(h[:,None],.10)
        for j,k in enumerate(r.r["ids"]):
            color=cv2.resize(r.x[j],(12,6),interpolation=cv2.INTER_AREA).astype(float).flatten()/255
            p=bank.paths[i][j]
            pts=np.array([[0,0,1],[383,0,1],[191.5,107.5,1],[0,215,1],[383,215,1]])
            projected=np.einsum("tij,pj->tpi",p,pts);uv=projected[:,:,:2]/projected[:,:,2:]
            path=(uv-uv[4:5]).reshape(-1)
            features.append([color,path,bank.commands[i][j].ravel(),bank.sensors[i][j].ravel()])
            labels.append(plane[j]);metadata.append((r.r["family"],r.r["key"],k,r.strength[j]>=4.37))
    return features,np.stack(labels),metadata

def standardize(tr,va):
    m=tr.mean(0);s=tr.std(0).clip(.01)
    x=((tr-m)/s).clip(-8,8);v=((va-m)/s).clip(-8,8)
    _,_,t=np.linalg.svd(x,full_matrices=False)
    k=min(36,t.shape[0])
    x=x@t[:k].T;v=v@t[:k].T
    return np.column_stack((x,x*x)),np.column_stack((v,v*v))
def main():
    configure();cv2.setNumThreads(1)
    tx,y,tm=collect("train");vx,val,vm=collect("validation")
    blocks=[standardize(np.stack([z[k] for z in tx]).astype("f8"),np.stack([z[k] for z in vx]).astype("f8")) for k in range(4)]
    xx,yy=np.meshgrid(np.linspace(0,383,21),np.linspace(0,215,13))
    rays=np.stack([np.ones_like(xx),(191.5-xx)/276,(107.5-yy)/276],-1).reshape(-1,3)
    true=np.maximum(val@rays.T,0)
    out=[];result={}
    for arm,chosen in (("rgb",[0]),("path",[0,1]),("path_commands",[0,1,2]),("path_sensors",[0,1,3]),("full",[0,1,2,3])):
        train=np.column_stack([np.ones(len(tx)),*[blocks[k][0] for k in chosen]])
        evaluation=np.column_stack([np.ones(len(vx)),*[blocks[k][1] for k in chosen]])
        ridge=np.eye(train.shape[1])*10;ridge[0,0]=0
        pred=evaluation@np.linalg.solve(train.T@train+ridge,train.T@y)
        err=((np.maximum(pred@rays.T,0)-true)**2).mean(1)
        means=collections.defaultdict(list)
        for (f,r,j,strong),v,pp in zip(vm,err,pred):
            out.append(dict(arm=arm,family=f,route=r,frame=j,strong=int(strong),inverse_depth_mse=float(v),plane_x=pp[0],plane_y=pp[1],plane_z=pp[2]))
            if strong:means[f].append(v)
        result[arm]=float(np.sqrt(np.mean([np.mean(v) for v in means.values()])))
    write_rows(HERE/"diagnostics/floor-validation.csv",out)
    save_json(HERE/"diagnostics/floor-probe.json",dict(train=len(tx),validation=len(vx),strong_family_weighted_rms_inverse_depth=result,
              description="Floor-only geometry probe on 273 camera rays; zero inverse depth above the horizon. Labels only from the training simulator, no test and no RGB restoration gain inferred."))
    print(result)
if __name__=="__main__":main()
