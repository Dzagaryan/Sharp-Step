"""Intervene on archived weights on validation, retaining full-frame paired RGB errors."""
import json
import numpy as np
import torch
from study_data import HERE, PREVIOUS, Inputs, save_json, write_rows
from fit_study import build_model
from deploy import inference_config

@torch.inference_mode()
def main():
    inference_config()
    val = Inputs("validation")
    train = Inputs("train")
    result = []
    for split, data in (("train", train), ("validation", val)):
        for i,j in data.keys:
            r = data.routes[i]
            result.append(dict(split=split, family=r.r["family"], route=r.r["key"],
                               frame=r.r["ids"][j], strength=float(r.strength[j]), strong=int(r.strength[j]>=4.37)))
    write_rows(HERE/"diagnostics"/"frame-index.csv", result)
    # Train-only standardization and ridge. Exclude command packet ages and the binary plan flag.
    # Measure central, delivered current body twist and setpoints from sensor history.
    def design(data):
        x = np.concatenate(data.sensors).reshape(len(data.keys),-1)
        y = np.concatenate([r.c[:,0,np.r_[0:3,4:16]] for r in data.routes])
        return np.column_stack((x, np.ones(len(x)))), y
    x,y = design(train)
    xv,yv = design(val)
    penalty = np.eye(x.shape[1])*10
    penalty[-1,-1]=0
    coeff = np.linalg.solve(x.T@x + penalty, x.T@y)
    err = np.mean((xv@coeff-yv)**2,axis=0)
    base = np.mean((y.mean(0)-yv)**2,axis=0)
    save_json(HERE/"diagnostics"/"command-from-sensors.json", {
        "split":"validation", "train_rows":len(x),"validation_rows":len(xv),
        "r2_vs_train_mean":(1-err/np.maximum(base,1e-12)).tolist(),
        "target_order":["vx","vy","yaw"]+[f"joint_{i}" for i in range(12)],
        "note":"Predictability probe only. RGB gain is measured separately."})
    seed=642501
    for arch in ("consistency","inverse"):
        net=build_model(arch).cuda().eval()
        net.load_state_dict(torch.load(PREVIOUS/"fits"/f"{arch}-D-{seed}"/"best.pt", weights_only=True,map_location="cpu"))
        rows=[]
        for i,j in val.hard:
            r=val.routes[i]
            others=[(abs(val.routes[a].strength[b]-r.strength[j]),a,b)
                    for a,b in val.hard if val.routes[a].r["family"]!=r.r["family"]]
            _,a,b=min(others)
            own=(i,j,0,0)
            donor=(a,b,0,0)
            args,ref=val.bank.batch([own,donor],"D",arch if arch=="inverse" else "feature")
            image,xy,maps,s,c,delta=[v[:1] for v in args]
            # Change one direct input while holding the existing trajectory fixed. Delta
            # is raw target minus measurement, and must follow the changed modality.
            ds=val.routes[a].s[b:b+1]
            dc=val.routes[a].c[b:b+1]
            def discrepancy(commands,sensors):
                value=np.clip(commands[:,:,4:16]-sensors[:,:,7:19],-2,2)
                return torch.as_tensor(value,device=s.device)
            for condition, motion, sense, cmd, gap in [
                ("native", maps,s,c,delta),
                ("donor_path",args[2][1:],s,c,delta),
                ("donor_commands_direct",maps,s,args[4][1:],discrepancy(dc,r.s[j:j+1])),
                ("donor_sensors_direct",maps,args[3][1:],c,discrepancy(r.c[j:j+1],ds)),
                ("time_reversed_sensors_commands",maps,s.flip(1),c.flip(1),delta.flip(1)),
            ]:
                out=net(image,xy,motion,sense,cmd,gap)
                mse=(out.clamp(0,1).mul(255).round()-ref[:1].mul(255).round()).square().mean().item()
                rows.append(dict(arch=arch,seed=seed,family=r.r["family"],route=r.r["key"],frame=r.r["ids"][j],
                                 donor_route=val.routes[a].r["key"],donor_frame=val.routes[a].r["ids"][b],condition=condition,mse=mse))
        write_rows(HERE/"diagnostics"/(arch+"-validation.csv"), rows)
        print(arch, len(rows), flush=True)

if __name__=="__main__":
    main()
