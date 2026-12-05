from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from inputs import HERE,SRC,previous,sequence

SIDE=40


def crop(array, uv):
    # Pixel-unshuffle starts on an even row/column both here and on the complete image.
    x,y=(np.floor((uv-SIDE/2)/2)*2).astype(int)
    x,y=np.clip([x,y],[0,0],[384-SIDE,216-SIDE])
    return array[y:y+SIDE,x:x+SIDE],uv-[x,y]


def generate(spec):
    key=spec["clip_id"]
    out=HERE/"patches"/key
    if (out/"complete.json").exists():
        return key
    out.mkdir(parents=True,exist_ok=True)
    with np.load(SRC/"motion"/(key+".npz")) as z:
        clock,arrival,gyro=previous.reference.sensors(z)
    xs,ys,positions,settings=[],[],[],[]
    for start in (38,98):
        file=SRC/"images"/key/f"{start}.npz"
        if not file.exists():
            continue
        with np.load(file) as z:
            truth=z["truth"][:,:int(z["n_all"])]
            targets=z["sharp"][1:]
            centers=z["centers"][1:]
            for light in (50,200,1000):
                for ms in (4,8,12,20):
                    frames=sequence(z[f"raw_{light}_{ms}"][-12:],clock,arrival,gyro,centers,light,ms)
                    rng=np.random.default_rng([49275,spec["seed"],start,ms,light])
                    for j in range(1,12):
                        pair=truth[j-1:j+1]
                        margin=(pair>=[22,22]).all(2)&(pair<=[361,193]).all(2)
                        idx=np.flatnonzero(margin.all(0))
                        selected=rng.choice(idx,min(len(idx),3),replace=False)
                        examples=[(pair[:,k],True) for k in selected]
                        examples.append((rng.uniform([23,23],[360,192],size=(2,2)),False))
                        for points,tracked in examples:
                            patch,tar,loc=[],[],[]
                            for q,uv in enumerate(points):
                                k=j-1+q
                                a,offset=crop(frames[k],uv)
                                b,_=crop(targets[k],uv)
                                patch.append(a);tar.append(b);loc.append(offset)
                            xs.append(patch);ys.append(tar);positions.append(loc)
                            settings.append([light,ms,float(tracked)])
    # Separate contiguous memory-mapped arrays allow the same pixel pairs to feed all four heads.
    for k,v in (("x",xs),("y",ys),("positions",positions),("settings",settings)):
        np.save(out/(k+".npy"),np.asarray(v))
    (out/"complete.json").write_text(json.dumps(dict(key=key,pairs=len(xs)))+"\n")
    return key


if __name__=="__main__":
    clips=previous.reference.read(SRC/"design.json")["clips"][:30]
    with ProcessPoolExecutor(6) as p:
        for k in p.map(generate,clips):
            print("cached",k,flush=True)
