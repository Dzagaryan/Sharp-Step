"""Can the old render geometry explain the actual observed blur? Diagnostic sharp-input simulation only."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from study_data import HERE, Inputs, write_rows
import clearance
from geometry import A
from data import read

def main():
    val=Inputs("validation")
    h,w=216,384
    yy,xx=np.mgrid[:h,:w].astype("f4")
    uv=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
    rays=uv@np.linalg.inv(A).T
    rows=[]
    for ix,r in enumerate(val.routes):
        pose,centers,p,rot,view=clearance.setup(r.r)
        for k in read(clearance.ROOT/"plan.json")[r.r["family"]]:
            box=view.boxes[k]
            box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        view.call=clearance.imaging.fast_sharp()
        for i,j in val.hard:
            if i!=ix:continue
            k=r.r["ids"][j];view.paint(p[k],rot[k])
            sharp=view.linear.copy()
            np.testing.assert_array_equal(clearance.imaging.render.to_uint8(sharp),r.y[j])
            obs=r.x[j].astype("f4")/255
            ts,_=clearance.imaging.render.quadrature(centers[k:k+1],20,48)
            pp,rr=pose(ts[0])
            native=clearance.imaging.kernel(view,pp,rr)
            sums={key:np.zeros_like(sharp) for key in ("plane_1p5m","true_depth")}
            for q,R in zip(pp,rr):
                # Pixel at sample time backprojected with sample-time z-depth,
                # reprojected into the middle sharp image (FLU camera).
                view.paint(q,R)
                ray=rays@(R.T@rot[k])
                t=(q-p[k])@rot[k]
                for key,z in (("plane_1p5m",1.5),("true_depth",view.depth[:,:,None])):
                    xyz=ray*z+t
                    pix=xyz@A.T
                    grid=(pix[:,:,:2]/np.maximum(pix[:,:,2:],1e-8)).astype("f4")
                    sums[key]+=cv2.remap(sharp,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)/48
            for key,est in {"sharp_as_blur":sharp,**sums,"raytrace_clean":native}.items():
                rows.append(dict(family=r.r["family"],route=r.r["key"],frame=k,forward_model=key,
                                 capture_mse=float(np.mean(((est-obs)*255)**2)),
                                 clean_formation_mse=float(np.mean(((est-native)*255)**2))))
    write_rows(HERE/"diagnostics"/"reblur-validation.csv",rows)
if __name__=="__main__":
    cv2.setNumThreads(1)
    main()
