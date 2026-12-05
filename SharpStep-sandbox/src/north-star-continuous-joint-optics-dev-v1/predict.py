"""Pre-open choices and post-close fields on every assigned center; provenance per route."""
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import model as m

GY,GX=np.mgrid[0:5,0:9]
X=16+351*GX/8;Y=8+199*GY/4
RAYS=np.stack([np.ones(GX.size),(191.5-X.ravel())/276,(107.5-Y.ravel())/276],axis=1)
NAMES=("S","J","S0","J0","J5")
def proxy(poses):
    angles=np.linspace(-.004,.004,5)
    pairs=np.searchsorted(m.OFF,angles,side="right").clip(max=4);lo=pairs-1
    frac=(angles-m.OFF[lo])/(m.OFF[pairs]-m.OFF[lo])
    p=poses[:,lo]*(1-frac)[None,:,None]+poses[:,pairs]*frac[None,:,None]
    r=Rotation.from_rotvec(p[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(p),5,3,3)
    local=(RAYS[None,None]-p[:,:,None,:3])@r
    pix=-276*local[:,:,:,1:]/local[:,:,:,:1]
    return np.median(np.linalg.norm(pix[:,:,None]-pix[:,None,:],axis=-1).max(axis=(1,2)),axis=1)


def main():
    out=m.ROOT/"predictions";out.mkdir(exist_ok=True)
    index=[];info={}
    for spec in m.cases():
        centers,s,feet,t,pos,q,proof=m.load(spec)
        arrays=dict(frame_id=np.arange(len(centers)),center_s=centers,
                    cutoff_pre_s=m.CUTOFF(centers-.020),
                    cutoff_post_2_s=m.CUTOFF(centers+.001),cutoff_post_8_s=m.CUTOFF(centers+.004))
        for tag,stage,cut in (("pre","pre",arrays["cutoff_pre_s"]),("post_2","post",arrays["cutoff_post_2_s"]),("post_8","post",arrays["cutoff_post_8_s"])):
            for k in NAMES:
                source="S" if k.startswith("S") else "J"
                available=m.delivery(s,.005 if k=="J5" else 0.)
                x,_,prior,active=m.features(available,feet,cut,source)
                pred=m.estimate(stage,"J" if k=="J5" else k,x,prior,active)
                name="pre_"+k if stage=="pre" else "post_"+k+"_"+tag[-1]
                arrays[name]=pred
                if stage=="pre":
                    sc=proxy(pred)
                    arrays["score_"+k]=sc;arrays["ms_"+k]=np.where(active&(sc>=1.913800640424501),2,8).astype("i2")
            for delay in (0,5):
                ts,arr,data=m.delivery(s,delay/1000)["j"]
                count=np.minimum(np.searchsorted(arr,cut+1e-10,"right"),np.searchsorted(ts,cut-1e-10))
                arrays[f"{tag}_joint_count_{delay}"]=count
                arrays[f"{tag}_last_issue_{delay}_s"]=np.where(count,ts[(count-1).clip(min=0)],np.nan)
        # Preserve atomic visibility for independent full-stream rendering.
        name=spec["key"];tmp=out/(name+".pending.npz");np.savez(tmp,**arrays);tmp.replace(out/(name+".npz"))
        info[name]=dict(**proof, domain=spec["domain"], actual_trajectory=m.sha(m.casefile(spec)),
                        actor_file=m.sha(spec["record"]/"actual-actions.npz"),prediction=m.sha(out/(name+".npz")))
        for i,c in enumerate(centers):
            index.append(dict(route=name,domain=spec["domain"],frame_id=i,center_s=c,cutoff_pre_s=arrays["cutoff_pre_s"][i],
                              joint_commands_0ms=arrays["pre_joint_count_0"][i],joint_commands_5ms=arrays["pre_joint_count_5"][i],
                              **{"ms_"+k:arrays["ms_"+k][i] for k in NAMES}))
        print(name, len(centers),flush=True)
    m.save(m.ROOT/"input-proof.json",info)
    with (m.ROOT/"decisions.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=index[0]);writer.writeheader();writer.writerows(index)

if __name__=="__main__":main()
