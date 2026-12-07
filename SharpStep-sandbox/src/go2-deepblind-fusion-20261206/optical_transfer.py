"""Measure the shutter transfer where the observed whole-image RGB errors actually lie."""
from collections import defaultdict
import csv
import numpy as np
from study_data import HERE,Inputs,FLAGS,motion_maps,predictor,write_rows,save_json
from screen import configure

ROOT=HERE/"optical-transfer"
SIDE=12;H,W=216,384
y,x=np.mgrid[0:H:SIDE,0:W:SIDE]
points=np.stack((x.ravel()+(SIDE-1)/2,y.ravel()+(SIDE-1)/2,np.ones(x.size)))
fy,fx=np.meshgrid(np.fft.fftfreq(SIDE),np.fft.fftfreq(SIDE),indexing="ij")
freq=np.array([fx.ravel(),fy.ravel()])
BANDS=("below_0p20","0p20_to_0p65","at_least_0p65")

def transfer(matrix):
    projected=np.linalg.inv(matrix.astype("f8"))@points
    delta=(projected[:,:2]/projected[:,2:]-points[None,:2]).transpose(0,2,1)
    phases=delta@freq
    terms=np.exp((2j*np.pi)*phases)
    return (terms.sum(0)-.5*(terms[0]+terms[-1]))/(len(terms)-1)

def energy(pred,ref):
    err=pred.astype("f8")-ref
    blocks=err.reshape(3,H//SIDE,SIDE,W//SIDE,SIDE).transpose(0,1,3,2,4)
    coeff=np.fft.fft2(blocks,axes=(-2,-1),norm="ortho")
    power=(np.abs(coeff)**2).mean(0).reshape(points.shape[1],SIDE*SIDE)
    np.testing.assert_allclose(power.mean(),np.square(err).mean(),rtol=1e-12,atol=1e-10)
    return power

def run():
    configure()
    identity=np.tile(np.eye(3),(9,1,1))
    np.testing.assert_allclose(transfer(identity),1,rtol=0,atol=1e-12)
    shifted=identity.copy();shifted[:,0,2]=3.
    np.testing.assert_allclose(np.abs(transfer(shifted)),1,rtol=0,atol=1e-12)
    data=Inputs("validation");d=HERE/"local-confidence/historical"
    with (d/"frames.csv").open() as f:rows=list(csv.DictReader(f))
    images={k:np.load(d/(k+".npy"),mmap_mode="r") for k in ("sharp","rgb","path")}
    full=defaultdict(list);frame_rows=[]
    commands=[motion_maps(predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["on"]),False) for r in data.routes]
    truth=[motion_maps(r.truth,False) for r in data.routes]
    for n,(i,j) in enumerate(data.hard):
        r=data.routes[i].r;meta=rows[n]
        if (r["key"],r["ids"][j])!=(meta["route"],int(meta["frame"])):raise ValueError("Frame alignment")
        z,hs,hc=(transfer(m) for m in (truth[i][j],data.paths[i][j],commands[i][j]))
        np.testing.assert_allclose(z[:,0],1,atol=1e-12)
        amp=np.abs(z)
        rgb=energy(images["rgb"][n],images["sharp"][n]);path=energy(images["path"][n],images["sharp"][n])
        for band,mask in zip(BANDS,(amp<.20,(amp>=.20)&(amp<.65),amp>=.65)):
            sample=np.array([mask.mean(),(rgb*mask).mean(),(path*mask).mean(),
                             (rgb*mask*np.abs(z-hs)**2).mean(),(rgb*mask*np.abs(z-hc)**2).mean(),
                             (rgb*mask*np.abs(hs-hc)**2).mean()])
            full[band,r["family"]].append(sample)
            frame_rows.append(dict(**meta,band=band,frequency_fraction=sample[0],rgb_error=sample[1],path_error=sample[2],
                                  rgb_weighted_sensor_transfer_error=sample[3],rgb_weighted_command_transfer_error=sample[4],
                                  rgb_weighted_transfer_difference=sample[5]))
    fam=sorted({r["family"] for r in rows})
    groups={b:np.array([np.mean(full[b,f],0) for f in fam]) for b in BANDS}
    total=sum(groups.values());draw=np.random.default_rng(126206).integers(len(fam),size=(20000,len(fam)))
    result=[]
    for b,a in [*groups.items(),("all",total)]:
        area,er,ep,ds,dc,dsc=a.mean(0)
        q=a[draw].mean(1);ratio=100*q[:,1]/total[draw].mean(1)[:,1]
        low,high=np.quantile(ratio,[.025,.975])
        result.append(dict(band=b,frequency_percent=100*area,rgb_mse_contribution=er,path_mse_contribution=ep,
             rgb_mse_share_pct=100*er/total[:,1].mean(),share_low=low,share_high=high,
             path_mse_share_pct=100*ep/total[:,2].mean(),
             sensor_transfer_rms=np.sqrt(ds/er),command_transfer_rms=np.sqrt(dc/er),difference_transfer_rms=np.sqrt(dsc/er),
             frames=len(rows),families=len(fam)))
    write_rows(ROOT/"validation-frames.csv",frame_rows);write_rows(ROOT/"validation.csv",result)
    print(result,flush=True)
if __name__=="__main__":run()
