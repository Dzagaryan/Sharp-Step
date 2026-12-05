"""Diagnostic geometric transfer on clean instantaneous scan rows; no learned weights change."""
from concurrent.futures import ProcessPoolExecutor
import json
import cv2
import numpy as np
from acquisition import HERE, H, W, ROW, source
from pipeline import X,Y,UP,LEFT,FOCAL,BORDER,flow
from run import Profile,StreamPredictor,psnr


def oracle_map(view,center,p,r,depth):
    # Locate the same material point from the pose at each candidate source scan row.
    local=np.stack([depth,LEFT*depth,UP*depth],axis=-1)
    world=local @ r.T + p
    row_p,row_r=view.poses(center+ROW)
    iy=Y.astype(np.int32)
    for _ in range(5):
        camera=np.einsum('...j,...jk->...k',world-row_p[iy],row_r[iy])
        tx=(W-1)/2 - FOCAL*camera[:,:,1]/camera[:,:,0]
        ty=(H-1)/2 - FOCAL*camera[:,:,2]/camera[:,:,0]
        new=np.clip(np.rint(ty).astype(np.int32),0,H-1)
        if np.array_equal(iy,new):break
        iy=new
    return tx.astype('f4'),ty.astype('f4')


def one(route):
    cv2.setNumThreads(1)
    pred=StreamPredictor(route); profile=Profile()
    view=source(route)
    cols={}
    with np.load(HERE/"acquisitions"/f"{route}.npz") as a:
        d={k:a[k] for k in ("depth","sharp","rowsharp","p","r","time")}
    for i,center in enumerate(d["time"]):
        gt_x,gt_y=oracle_map(view,center,d['p'][i],d['r'][i],d['depth'][i])
        maps={'zero':(X,Y),'oracle_pose_and_depth':(gt_x,gt_y)}
        for arm in 'ABV':
            twist,_=pred.predict(arm,center+.014,center,profile)
            ux,uy=flow(twist)
            from pipeline import ROW as readout
            dt=readout/(1-(.008/(H-1))*uy)
            maps[arm]=(X+ux*dt,Y+uy*dt)
            maps[arm+'_opposite']=(X-ux*dt,Y-uy*dt)
        sl=np.s_[8:-8,8:-8]
        for label,(tx,ty) in maps.items():
            rgb=cv2.remap(d['rowsharp'][i],tx,ty,cv2.INTER_LINEAR,borderMode=BORDER)
            epe=np.hypot((tx-gt_x)[sl],(ty-gt_y)[sl]).mean(dtype='f8')
            cols.setdefault(label,[]).append([*psnr(rgb,d['sharp'][i]),float(epe)])
    return route,{k:np.mean(v,axis=0).tolist() for k,v in cols.items()}


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool: rows=dict(pool.map(one,range(51,61)))
    out=dict(columns=['full_psnr_db','crop8_db','map_epe_px384_crop8'],routes=rows,
             means={k:np.mean([r[k] for r in rows.values()],axis=0).tolist() for k in rows[51]})
    (HERE/"geometry-audit.json").write_text(json.dumps(out,indent=2)+"\n")
