"""Measure unchanged published networks with native input, round to common linear RGB8."""
import argparse,time,sys
import numpy as np
import torch
from data import HERE,STORE,read,dump
from models import Restoration,field
from geometry import gyro_maps
from skimage.metrics import structural_similarity
def score(out,ref):
    err=np.mean((out.astype("f8")-ref)**2)
    return dict(mse=float(err),psnr=float(10*np.log10(255**2/max(err,1e-12))),
                ssim=float(structural_similarity(ref,out,channel_axis=2,data_range=255)))
def uint8(x):return x.clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
@torch.inference_mode()
def run(split,amended=False):
    if split=="test":assert (HERE/"selection.json").exists()
    from clearance import pixels
    rows=[r for r in read(HERE/"routes.json") if r["split"]==split]
    for name in ("blind","gyro","naf"):
        path=HERE/f"authors-{split}{'-amended' if amended else ''}-{name}.json"
        if path.exists():continue
        model=Restoration(name,1,1,1).eval().cuda()
        results=[]
        for row in rows:
            folder=STORE/row["key"]
            image_folder=pixels(row) if amended else folder
            x=np.load(image_folder/"raw.npy",mmap_mode="r");ref=np.load(image_folder/"sharp.npy",mmap_mode="r")
            with np.load(folder/"features.npz") as f:maps=gyro_maps(f["gyro11"]);ids=f["ids"]
            for j in range(len(x)):
                img=torch.from_numpy(x[j].copy()).permute(2,0,1)[None].float().cuda()/255
                g=field(torch.from_numpy(maps[j:j+1]).cuda(),torch.zeros(1,2,device="cuda"),216,384,2) if name=="gyro" else None
                torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                y=model.original(img,g);torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000; peak=torch.cuda.max_memory_allocated()/2**20
                results.append(dict(key=row["key"],frame=int(ids[j]),family=row["family"],kind=row["kind"],
                                    ms=ms,vram_mib=peak,**score(uint8(y)[0],ref[j])))
        dump(path,dict(model=name,split=split,parameters=sum(p.numel() for p in model.base.parameters()),records=results))
        print(name,len(results),np.mean([r["psnr"] for r in results]),flush=True)
if __name__=="__main__":
    torch.set_num_threads(2);run(sys.argv[1],"--amended" in sys.argv)
