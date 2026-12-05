from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"twist-forecast"
sys.path.insert(0,str(OLD))
from sensor import load_sensor
model,scales=load_sensor()
root=HERE/"go2_forecast"
torch.jit.trace(model,torch.zeros((1,21,49))).save(str(root/"temporal.pt"))
with np.load(HERE/"response.npz") as weights:
    np.savez(root/"parameters.npz",**scales,**{k:weights[k] for k in ("bm","zm","zs","bw")})
