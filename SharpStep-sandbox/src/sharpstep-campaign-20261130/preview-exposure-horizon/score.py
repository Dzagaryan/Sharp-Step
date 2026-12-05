from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent

def measure(scores):
    # Axes at this point are branch, length, draw, and field.
    parts=[]
    for fitting,testing in (([0,1],[2,3]),([2,3],[0,1]),(list(range(4)),list(range(4)))):
        fit=np.take(scores,fitting,axis=2).mean(2)
        test=np.take(scores,testing,axis=2).mean(2)
        private=fit[:,:,0].argmax(1)
        common=int(fit[:,:,0].mean(0).argmax())
        benefit=(test[np.arange(3),private]-test[:,common]).mean(0)
        parts.append(np.r_[benefit,(private!=common).mean(),(len(np.unique(private))>1)])
    return np.r_[np.mean(parts[:2],0),parts[-1][:2]]

def main(phase):
    files=sorted((HERE/"captures"/phase).glob("*.npz"))
    assert len(files)=={"dev":12,"transfer":36}[phase],len(files)
    cube=np.stack([np.load(p)["db"] for p in files])
    assert cube.shape[1:]==(4,3,4,3,4,2)
    result={}
    rng=np.random.default_rng(114870)
    draws=rng.integers(len(cube),size=(16000,len(cube)))
    for i,l in enumerate((50,200,1000)):
        point=np.array([[measure(s[:,:,:,i][j]) for j in range(4)] for s in cube])
        group={}
        for j,key in enumerate(("35","68.33","101.67","135","four_centers")):
            v=point[:,j] if j<4 else point.mean(1)
            group[key]=dict(mean=v.mean(0).tolist(),ci=np.quantile(v[draws].mean(1),[.025,.975],axis=0).T.tolist())
        result[l]=group
    (HERE/(phase+"-results.json")).write_text(json.dumps(dict(columns=["gain_full_db","gain_crop8_db",
        "fraction_arms_changed","fraction_families_different","optimistic_full_db","optimistic_crop8_db"],
        families=[f.stem for f in files],metrics=result),indent=1)+"\n")

if __name__=="__main__":
    main(sys.argv[1])
