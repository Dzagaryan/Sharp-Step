from pathlib import Path
import numpy as np
import torch
import json
import os
import time
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("five_frame_evaluation",HERE/"score.py")
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
predict,FiveFrames,sigma_map=ev.predict,ev.FiveFrames,ev.sigma_map
@torch.inference_mode()
def verify():
    os.sched_setaffinity(0,{16,17});torch.set_num_threads(2)
    root=HERE.parent/"fast-confirm/images/0001/38.npz"
    with np.load(root) as z:
        full=z["raw_50_20"][-12:]
    summary={}
    for mode in ("causal","centered"):
        centered=(mode=="centered");net=FiveFrames(centered).eval().to(memory_format=torch.channels_last)
        net.load_state_dict(torch.load(HERE/"weights"/mode/"step-4000.pt",weights_only=True,map_location="cpu"))
        checks=[]
        for inp in (full[:,:64,:64].copy(),full):
            x=torch.from_numpy(inp).permute(0,3,1,2).float()/255.
            sigma=sigma_map(x[None],torch.tensor([[50,20]],dtype=torch.float32))[0]
            idx=np.clip(np.arange(len(x))[:,None]+np.arange(5)-(2 if centered else 4),0,len(x)-1)
            t0=time.perf_counter();a=predict(net,inp,50,20,centered);t1=time.perf_counter()
            timings=[];out=[]
            for ix in idx:
                tick=time.perf_counter();v=net(x[ix][None],sigma[ix][None])
                out.append(v[0].mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy())
                timings.append(1000*(time.perf_counter()-tick))
            diff=np.abs(a.astype("i2")-np.stack(out))
            assert diff.max()<=1 and np.mean(diff)<.0001
            checks.append(dict(shape=list(inp.shape),max_8bit=int(diff.max()),changed=int((diff>0).sum()),compared=int(diff.size),
                cached_ms_per_frame=(t1-t0)*1000/len(x),literal_median_p95_ms=np.percentile(timings[1:],[50,95]).tolist()))
        summary[mode]=checks
    (HERE/"inference-verification.json").write_text(json.dumps(summary,indent=2)+"\n")
if __name__=="__main__":
    verify()
