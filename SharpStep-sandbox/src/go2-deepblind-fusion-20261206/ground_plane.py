"""Estimate the visible floor's camera-relative plane using only permitted direct signals."""
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import dump
from study_data import HERE,ARMS,save_json,write_rows
from development_inputs import DevelopmentInputs
from crossed_exposures import setup
from screen import configure

ROOT=HERE/"ground-plane"
MOUNT=np.array([.15,0.,.15]);PENALTIES=(1.,30.,300.,3000.)
ys,xs=np.mgrid[0:216:4,0:384:4]
RAYS=np.stack((np.ones_like(xs),-(xs-191.5)/276.,-(ys-107.5)/276.),axis=-1)
def foot_plane(history):
    # Recent measured foot centres in metres and forces in newtons. Older packets receive less weight.
    feet=history[:4,37:49].reshape(4,4,3)-MOUNT
    weights=np.clip(history[:4,32:36],0,160)*np.array([1.,.75,.50,.25])[:,None]
    x,y,z=feet.reshape(-1,3).T;w=weights.ravel()+.1
    # z = a*x + b*y + c. A mild level-floor slope prior handles diagonal two-foot support.
    matrix=np.column_stack((x,y,np.ones_like(x)))
    a,b,c=np.linalg.solve((matrix.T*w)@matrix+np.diag((.3,.3,.001)),(matrix.T*w)@z)
    return np.array([-a,-b,1.])/min(-.1,c)
def prepare(split):
    d=DevelopmentInputs(split);dest=ROOT/split;dest.mkdir(parents=True,exist_ok=True)
    records=[];features=[];slices=None;targets=[];mechanical=[];moments=[]
    for i in sorted({i for i,j in d.new_keys}):
        rr=d.routes[i];rec=rr.r
        _,_,position,rot,view=setup(rec)
        floor_height=view.origin[2]+view.bounds[2]
        planes=-rot[:,2,:]/(position[:,2:3]-floor_height)
        for j in range(len(planes)):
            inv=RAYS@planes[j]
            depth=np.asarray(d.depth[i][j,::2,::2],dtype="f8")
            valid=(depth>.05)&np.isfinite(depth)
            actual=np.divide(1.,depth,out=np.zeros_like(depth),where=valid)
            visible=valid&(inv>0)&(np.abs(inv-actual)<.0008*np.maximum(1,actual))
            rays=RAYS[visible]
            moments.append(rays.T@rays/max(1,len(rays)))
            path=d.paths[i][j,::2].astype("f8")
            centres=np.array([[45,32,1],[190,110,1],[340,185,1]],dtype=float)
            proj=path@centres.T
            displacements=proj[:,:2]/proj[:,2:]-centres.T[None,:2]
            image=cv2.resize(rr.x[j],(12,6),interpolation=cv2.INTER_AREA).astype(float).ravel()/255
            s=d.sensors[i][j].astype(float);c=d.commands[i][j].astype(float);plane=foot_plane(rr.s[j])
            groups=(image,displacements.ravel(),c.ravel(),np.r_[s.ravel(),plane])
            if slices is None:slices=np.cumsum([0,*[len(v) for v in groups]])
            features.append(np.concatenate(groups));targets.append(planes[j]);mechanical.append(plane)
            records.append(dict(family=rec["family"],route=rec["key"],frame=j,strong=int(rr.strength[j]>=4.37),floor_pixels=len(rays)))
    write_rows(dest/"frames.csv",records)
    np.savez(dest/"data.npz",features=features,targets=targets,mechanical=mechanical,moments=moments,slices=slices,
             families=[r["family"] for r in records],strong=[r["strong"] for r in records],pixels=[r["floor_pixels"] for r in records])
    return dest

def projected_error(estimate,actual,moments):
    diff=estimate-actual
    return np.einsum("ni,nij,nj->n",diff,moments,diff).clip(min=0)

def fit(train,val,arm):
    path,cmd,sens=ARMS[arm]
    mask=np.repeat([1,path,cmd,sens],np.diff(train["slices"])).astype(bool)
    tx,vx=train["features"][:,mask],val["features"][:,mask];ty=train["targets"]
    # Removed columns would be identically zero and leave the ridge solution unchanged.
    scores=defaultdict(list);families=np.unique(train["families"])
    for f in families:
        test=train["families"]==f;use=~test;sc=StandardScaler().fit(tx[use]);xx=sc.transform(tx[use]);xv=sc.transform(tx[test])
        for a in PENALTIES:
            m=Ridge(alpha=a).fit(xx,ty[use]);v=projected_error(m.predict(xv),ty[test],train["moments"][test])
            scores[a].append(v[train["pixels"][test]>0].mean())
    a=min(scores,key=lambda a:np.mean(scores[a]))
    sc=StandardScaler().fit(tx);m=Ridge(alpha=a).fit(sc.transform(tx),ty)
    dump(dict(scaler=sc,regression=m,mask=mask,alpha=a),ROOT/(arm+".joblib"))
    return m.predict(sc.transform(vx)),a

def main():
    configure();cv2.setNumThreads(1)
    banks=[]
    for split in ("train","development_validation"):
        p=ROOT/split/"data.npz"
        if not p.is_file():prepare(split)
        banks.append(dict(np.load(p)))
    train,val=banks
    if set(train["families"]).intersection(val["families"]):raise ValueError("Shared family")
    n=len(val["targets"]);outputs={"constant":np.broadcast_to(train["targets"].mean(0),(n,3)),"feet":val["mechanical"],"true":val["targets"]}
    choices={}
    for arm in ARMS:outputs[arm],choices[arm]=fit(train,val,arm)
    np.savez(ROOT/"validation-planes.npz",**outputs);save_json(ROOT/"regularization.json",choices)
    rows=[]
    for group,mask in (("strong",val["strong"]==1),("quiet",val["strong"]==0),("all",np.ones(n,bool))):
        for arm,planes in outputs.items():
            error=projected_error(planes,val["targets"],val["moments"]);keep=mask&(val["pixels"]>0)
            fam=np.unique(val["families"][keep]);m=np.array([np.mean(error[keep&(val["families"]==f)]) for f in fam])
            draw=np.random.default_rng(126206).integers(len(m),size=(20000,len(m)))
            lo,hi=np.quantile(np.sqrt(m[draw].mean(1)),(.025,.975))
            rows.append(dict(group=group,arm=arm,frames=int(mask.sum()),frames_with_floor=int(keep.sum()),families=len(m),
                        floor_pixels=int(val["pixels"][keep].sum()),visible_area_pct=100*val["pixels"][mask].mean()/xs.size,
                        inverse_depth_rms=np.sqrt(m.mean()),low=lo,high=hi))
    write_rows(ROOT/"validation-geometry.csv",rows)
    print([r for r in rows if r["group"]=="strong"],flush=True)

if __name__=="__main__":main()
