"""Signal-conditioned local regressions for the fine detail left by a frozen DeepBlind."""
import argparse
import csv
from collections import defaultdict
import joblib
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from convergence_validation import compare, PAIRS
from local_confidence import data_for
from study_data import HERE, ARMS, save_json, write_rows
from screen import configure
from selection import digest

ROOT = HERE / "patch-prior"
CACHE = HERE / "local-confidence"
TILE = 4
H, W = 216, 384
NY, NX = H // TILE, W // TILE
FRAME_TILES = NY * NX
ALL = np.arange(FRAME_TILES)
# The perspective field was computed at each 24-pixel region's center.
REGION = ((ALL // NX) // 6) * (W // 24) + (ALL % NX) // 6
ANCHORS, RIDGE = 32, .03
SEED = 126206

def blocks(image):
    return image.reshape(3, NY, TILE, NX, TILE).transpose(1,3,0,2,4).reshape(-1,3,16)

def frame_inputs(base, observed, field, sensor, command, ids):
    base = blocks(base)[ids].astype("f4")
    observed = blocks(observed)[ids].astype("f4")
    bmean, xmean = base.mean(2), observed.mean(2)
    b = base - bmean[:,:,None]
    x = observed - xmean[:,:,None]
    luma = b.mean(1)
    rms = np.sqrt(np.square(luma).mean(1,keepdims=True))
    descriptor = np.concatenate((luma / (4+rms),np.log1p(rms)/3),axis=1)
    visual = np.concatenate((b.reshape(len(b),-1),x.reshape(len(x),-1),bmean-xmean,bmean/8),axis=1)
    grid = luma.reshape(-1,4,4)
    contrasts = np.column_stack((grid[:,:,2:].mean((1,2))-grid[:,:,:2].mean((1,2)),
                                 grid[:,2:,:].mean((1,2))-grid[:,:2,:].mean((1,2)),
                                 grid[:,1:3,1:3].mean((1,2)), rms[:,0]))
    dx,dy = np.split(field[REGION[ids]],2,axis=1)
    path = np.column_stack((dx.mean(1),dy.mean(1),np.sqrt(np.mean(dx*dx,1)),
                            np.sqrt(np.mean(dy*dy,1)),(dx*dy).mean(1),dx[:,-1]-dx[:,0],dy[:,-1]-dy[:,0],
                            (dx.max(1)-dx.min(1)),(dy.max(1)-dy.min(1))))
    tile_read = lambda v: np.broadcast_to(v,(len(ids),len(v)))
    signals = np.column_stack((path,tile_read(sensor),tile_read(command))).astype("f4")
    return descriptor,visual,contrasts,signals

def project(signals, processors=None):
    projections,encoded = {},{}
    for k in ("s","c"):
        v=signals[k]
        if processors is None:
            scaler=StandardScaler().fit(v)
            pca=PCA(n_components=6,whiten=True,svd_solver="randomized",random_state=SEED).fit(scaler.transform(v))
        else:
            scaler,pca=processors[k]
        encoded[k]=pca.transform(scaler.transform(v)).astype("f4")
        projections[k]=(scaler,pca)
    return encoded,projections

@torch.inference_mode()
def prepare_training_rgb(data,keys):
    from optical_fusion import OpticalFusion
    path = ROOT/"calibration-rgb.npy"
    if path.exists():
        return np.load(path,mmap_mode="r")
    net=OpticalFusion("usr").cuda().eval()
    net.load_state_dict(torch.load(HERE/"round2/fits/usr-rgb-6261201/best.pt",map_location="cpu",weights_only=True))
    part=path.with_suffix(".partial.npy")
    result=np.lib.format.open_memmap(part,mode="w+",dtype="u1",shape=(len(keys),3,H,W))
    with np.load(CACHE/"calibration/features.npz") as cached:
        previous=cached["e"].mean((1,2))
    for pos in range(0,len(keys),3):
        partkeys=keys[pos:pos+3]
        inputs,target=data.batch([(i,j,0,0) for i,j in partkeys],"rgb")
        base=net(*inputs).clamp(0,1).mul(255).round()
        mse=(base-target.mul(255).round()).square().mean((1,2,3)).cpu().numpy()
        np.testing.assert_allclose(mse,previous[pos:pos+len(partkeys)],rtol=2e-6,atol=2e-5)
        result[pos:pos+len(partkeys)]=base.byte().cpu().numpy()
    result.flush();del result
    part.replace(path)
    return np.load(path,mmap_mode="r")

class Frames:
    def __init__(self, split, processors=None):
        d=CACHE/split
        self.data,self.keys=data_for(split)
        self.base=(prepare_training_rgb(self.data,self.keys) if split=="calibration" and not (d/"rgb.npy").is_file()
                   else np.load(d/"rgb.npy",mmap_mode="r"))
        with (d/"frames.csv").open() as stream:
            self.meta=list(csv.DictReader(stream))
        with np.load(d/"features.npz") as arrays:
            self.field=arrays["x"][:,:,-18:]
            self.encoded,self.processors=project(arrays,processors)
        if len(self.keys)!=len(self.meta):
            raise ValueError(f"{split} frame count")
        for (i,j),r in zip(self.keys,self.meta):
            route=self.data.routes[i].r
            if (route["key"],int(route["ids"][j]))!=(r["route"],int(r["frame"])):
                raise ValueError("metadata order does not match images")
    def target(self,k):
        i,j=self.keys[k]
        return np.moveaxis(np.asarray(self.data.routes[i].y[j]),-1,0)
    def inputs(self,k,ids):
        i,j=self.keys[k]
        observed=np.moveaxis(np.asarray(self.data.routes[i].x[j]),-1,0)
        return frame_inputs(self.base[k],observed,self.field[k],self.encoded["s"][k],self.encoded["c"][k],ids)

def matrix(visual, contrast, signals, arm, scaler):
    path,cmd,sens=ARMS[arm]
    values=scaler.transform(signals).clip(-6,6)
    if not path:values[:,:9]=0
    if not sens:values[:,9:15]=0
    if not cmd:values[:,15:]=0
    products=(contrast[:,:,None]*values[:,None,:]).reshape(len(visual),-1)
    return np.column_stack((visual,values,products))

def design(x,scaler):
    return np.column_stack((np.ones(len(x),dtype="f4"),scaler.transform(x).clip(-10,10)))

def predict_local(x,labels,weights):
    result=np.empty((len(x),48),dtype="f4")
    for idx in np.unique(labels):
        pick=np.flatnonzero(labels==idx)
        result[pick]=x[pick]@weights[idx]
    patches=result.reshape(-1,3,16)
    return patches-patches.mean(2,keepdims=True)

def fit():
    data=Frames("calibration")
    rng=np.random.default_rng(SEED)
    parts=defaultdict(list)
    for k,r in enumerate(data.meta):
        ids=rng.choice(FRAME_TILES,64,replace=False)
        inputs=data.inputs(k,ids)
        for tag,value in zip(("descriptor","visual","contrast","signals"),inputs):
            parts[tag].append(value)
        target=blocks(data.target(k))[ids].astype("f4")-blocks(data.base[k])[ids].astype("f4")
        parts["target"].append((target-target.mean(2,keepdims=True)).reshape(len(ids),48))
    samples={name:np.concatenate(v) for name,v in parts.items()}
    del parts
    families=np.repeat([r["family"] for r in data.meta],64)
    _,fidx,counts=np.unique(families,return_inverse=True,return_counts=True)
    wt=1./counts[fidx];wt=(wt/wt.mean()).astype("f4")
    anchors=MiniBatchKMeans(n_clusters=ANCHORS,batch_size=4096,n_init=3,random_state=SEED)
    anchors.fit(samples["descriptor"],sample_weight=wt)
    groups=anchors.predict(samples["descriptor"])
    signal_scaler=StandardScaler().fit(samples["signals"],sample_weight=wt)
    fits={}
    for arm in ARMS:
        x=matrix(samples["visual"],samples["contrast"],samples["signals"],arm,signal_scaler)
        scaler=StandardScaler().fit(x,sample_weight=wt);x=design(x,scaler)
        learned=[]
        for idx in range(ANCHORS):
            keep=groups==idx
            w=wt[keep].astype("f8")
            a=x[keep].astype("f8");y=samples["target"][keep].astype("f8")
            penalized=a.T@(w[:,None]*a)
            penalized.flat[::penalized.shape[0]+1]+=RIDGE*w.sum()
            learned.append(np.linalg.solve(penalized,a.T@(w[:,None]*y)).astype("f4"))
        fits[arm]=(scaler,np.stack(learned))
        print("fitted",arm,x.shape,flush=True)
    path=ROOT/"models.partial.joblib"
    joblib.dump(dict(fits=fits,anchors=anchors,signal_scaler=signal_scaler,processors=data.processors),path)
    path.replace(ROOT/"models.joblib")
    save_json(ROOT/"fit.json",dict(training_frames=len(data.meta),training_patches=len(groups),families=len(counts),
        counts_by_anchor=np.bincount(groups,minlength=ANCHORS).tolist(),parameters_per_arm=sum(w.size for w in fits["full"][1]),
        frozen_rgb_sha256=digest(HERE/"round2/fits/usr-rgb-6261201/best.pt"),protocol_sha256=digest(ROOT/"protocol.txt")))

def evaluate(split):
    obj=joblib.load(ROOT/"models.joblib")
    data=Frames(split,obj["processors"])
    rows=[];values=defaultdict(dict)
    for k,meta in enumerate(data.meta):
        descriptor,visual,contrast,signals=data.inputs(k,ALL)
        clusters=obj["anchors"].predict(descriptor)
        base=blocks(data.base[k]).astype("f4")
        target=blocks(data.target(k)).astype("f4")
        for arm in ("frozen_rgb",*ARMS):
            if arm=="frozen_rgb":
                output=base
            else:
                x=matrix(visual,contrast,signals,arm,obj["signal_scaler"])
                scaler,weights=obj["fits"][arm]
                output=np.rint(base+predict_local(design(x,scaler),clusters,weights)).clip(0,255)
            mse=float(np.square(output-target,dtype="f8").mean())
            values[arm][meta["family"],meta["route"],meta["frame"]]=mse
            rows.append(dict(**meta,arm=arm,mse=mse))
    write_rows(ROOT/f"{split}-frames.csv",rows)
    summary=[dict(split=split,base=a,arm=b,**compare(values[a],values[b])) for a,b in (("frozen_rgb","rgb"),*PAIRS)]
    write_rows(ROOT/f"{split}-gains.csv",summary)
    print(split,"scored",len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=("fit","historical","maneuvers","all"))
    step=p.parse_args().step
    configure()
    with threadpool_limits(limits=3):
        if step in ("fit","all"):fit()
        for split in ("historical","maneuvers"):
            if step in (split,"all"):evaluate(split)
