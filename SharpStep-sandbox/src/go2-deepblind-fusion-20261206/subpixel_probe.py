"""Measure optical prediction from the same sharp frame as a function of subpixel sampling."""
from collections import defaultdict
import cv2
import numpy as np
from study_data import HERE, Inputs, save_json, write_rows
from data import read
from geometry import A
from depth_operator_probe import inverse_grid
import clearance

def run():
    cv2.setNumThreads(1)
    val=Inputs("validation");records=[]
    yy,xx=np.mgrid[:216,:384];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(A).T
    for i,route in enumerate(val.routes):
        r=route.r;pose,centers,positions,rotations,view=clearance.setup(r);view.call=clearance.imaging.fast_sharp()
        for k in read(clearance.ROOT/"plan.json")[r["family"]]:
            box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        phased=np.load(HERE/"subpixel-labels"/(r["key"]+".npy"),mmap_mode="r")
        for j in np.flatnonzero(route.strength>=4.37):
            frame=r["ids"][j];ctr=centers[frame]
            src=route.y[j].astype("f4")
            high=np.empty((432,768,3),"f4")
            high[::2,::2]=src
            for z,(u,v) in enumerate(((1,0),(0,1),(1,1))):high[v::2,u::2]=phased[j,z]
            t,_=clearance.imaging.render.quadrature(np.array([ctr]),20,48)
            pp,rr=pose(t[0]);exact=255*clearance.imaging.kernel(view,pp,rr)
            sums={(depth,lattice):np.zeros_like(src) for depth in ("plane_1p5m","scene_oracle") for lattice in (1,2)}
            for q,R in zip(pp,rr):
                local=(q-positions[frame])@rotations[frame]
                rel=rotations[frame].T@R
                for depth in ("plane_1p5m","scene_oracle"):
                    uv=inverse_grid(local,rel,depth,None,view,positions[frame],rotations[frame],rays).reshape(2,216,384)
                    for lattice,texture in ((1,src),(2,high)):
                        # Clamp both grids to identical reference field-of-view.
                        x=lattice*uv[0].clip(0,383);y=lattice*uv[1].clip(0,215)
                        sums[depth,lattice]+=cv2.remap(texture,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)/48
            for (depth,lattice),out in sums.items():
                records.append(dict(route=r["key"],family=r["family"],frame=frame,depth=depth,lattice=lattice,
                                    clean_exposure_mse=float(np.mean((out-exact)**2)),
                                    measured_exposure_mse=float(np.mean((out-route.x[j])**2))))
    write_rows(HERE/"diagnostics/subpixel-optics-frames.csv",records)
    values=[]
    for depth in ("plane_1p5m","scene_oracle"):
        for lattice in (1,2):
            by=defaultdict(list)
            for r in records:
                if r["depth"]==depth and r["lattice"]==lattice:by[r["family"]].append([r["clean_exposure_mse"],r["measured_exposure_mse"]])
            v=np.mean([np.mean(rr,0) for rr in by.values()],0)
            values.append(dict(depth=depth,lattice=lattice,clean_exposure_mse=v[0],measured_exposure_mse=v[1]))
    save_json(HERE/"diagnostics/subpixel-optics.json",values);print(values)
if __name__=="__main__":run()
