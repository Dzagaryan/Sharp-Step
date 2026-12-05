"""Post-hoc fixed-weights intervention: remove the received packet from the preview head."""
import numpy as np
from new_audit import SRC,ROOT,BRANCHES,read,write,np,pred,gold,C,MAIN,take,OFFSETS,projected_pixels


def main():
    d=read(SRC/"design.json");h=ROOT/"head-preview60.npz"
    with np.load(h) as z:
        params={k:z[k] for k in z}
    out=[]
    for s in d["clips"]:
        rmse={}
        for mode in ("available","masked"):
            errs=[]
            for b in BRANCHES:
                src=take(SRC/"cases"/(s["clip_id"]+"-"+b))
                ps=pred(src,{"preview60":params,"issued":params})
                curve=ps["preview60" if mode=="available" else "issued"]
                off=np.linspace(-.004,.004,5)
                clipped=np.array([[np.interp(off,OFFSETS,col) for col in row.T] for row in curve]).transpose(0,2,1)
                errors=projected_pixels(clipped,1.)-projected_pixels(gold(src,8),1.)
                errs.append(np.sum(errors**2,axis=-1))
            rmse[mode]=np.sqrt(np.mean(errs,axis=(0,2,3)))
        out.append(dict(clip=s["clip_id"],hero_gain_px=float(rmse["masked"][36]-rmse["available"][36]),
            whole_window_gain_px=float(np.mean(rmse["masked"][MAIN]-rmse["available"][MAIN])),
            full_mean_px={k:float(np.mean(v[MAIN])) for k,v in rmse.items()}))
    obj={"exploratory":True,"same_frozen_preview_weights":True,"only_intervention":"remove observer packet; actual historical yaw remains available",
         "route":out,"hero_mean_gain_px":float(np.mean([r["hero_gain_px"] for r in out])),
         "full_mean_gain_px":float(np.mean([r["whole_window_gain_px"] for r in out]))}
    write(ROOT/"new-same-head-packet-drop.json",obj)
    print(obj)


if __name__=="__main__":
    main()
