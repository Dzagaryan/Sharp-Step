"""Compare the two registered training objectives with identical data, steps and initialization."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from model import Restoration, displacement_error, fidelity

ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with np.load(ROOT/"patches.npz") as z:
        pixels = torch.from_numpy(z["patches"]).permute(0,1,2,5,3,4)
        exps = torch.from_numpy(z["exposure"]).float()
        labels = z["label"]
    for name, geometric in (("color",False),("lk",True)):
        torch.manual_seed(62179)
        rng = np.random.default_rng(400921)
        model = Restoration()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        losses = []
        for step in range(320):
            # Each eligible route has exactly 64 pairs of its kind.
            idx = np.concatenate([rng.choice(np.flatnonzero(labels[:,1]==kind), size=8) for kind in (0,1)])
            p = pixels[idx].float()/255.
            shape = p.shape
            batch = p.flatten(0,1)
            output = model(batch[:,0], batch[:,1], exps[idx].flatten())
            output = output.reshape(shape[0], shape[1], 3, *shape[-2:])
            color = fidelity(output, p[:,:,2])
            geom = displacement_error(output[8:], p[8:,:,2])
            loss = color + (.05 * geom if geometric else 0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append([float(color.detach()),float(geom.detach())])
        weights = {name:param.detach().numpy() for name,param in model.state_dict().items()}
        np.savez(ROOT/f"{name}.npz", **weights)
        row = dict(steps=320, train_parameters=sum(v.numel() for v in model.parameters()), mean_losses=np.mean(losses,axis=0).tolist(),
                   first_losses=losses[0],last_losses=losses[-1],
                   tensors={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in weights.items()})
        (ROOT/f"{name}-fit.json").write_text(json.dumps(row,indent=2)+"\n")


if __name__=="__main__":
    main()
