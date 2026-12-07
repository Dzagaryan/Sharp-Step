"""Measure the photometric error of the predicted motion in the exact renderer.

All images and labels in this probe come from historical training or validation.
The render interventions keep the central pose, every surface and the shutter fixed.
"""
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from study_data import HERE, PREVIOUS, FLAGS, Inputs, save_json, write_rows, motion_maps, predictor
from fit_study import build_model
from screen import configure
from data import read
import clearance

def packed(bank):
    cases = []
    for i,r in enumerate(bank.routes):
        pred = predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["off"])
        command_pred = predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["on"])
        sel = np.flatnonzero(r.strength>=4.37)
        for j in sel:
            cases.append((i,j,pred[j],command_pred[j]))
    return cases

def feature(row,bank,arm):
    i,j,path,_ = row
    parts = [path.ravel()]
    for include,history in (("commands" in arm,bank.commands[i][j]),("sensors" in arm,bank.sensors[i][j])):
        if include:
            parts.extend([history[0],history[2],history[4],history[6],history[0]-history[4],history[5:].mean(0)])
    return np.concatenate(parts)

def estimates(train,val,train_cases,val_cases):
    examples = np.stack([(train.routes[i].truth[j]-p).ravel() for i,j,p,_ in train_cases])
    families = [train.routes[i].r["family"] for i,j,p,q in train_cases]
    groups = sorted(set(families)); calibration = np.isin(families,groups[::5])
    result = {};config={}
    for arm in ("path","path_commands","path_sensors","path_commands_sensors"):
        feats = np.stack([feature(row,train,arm) for row in train_cases])
        xval = np.stack([feature(row,val,arm) for row in val_cases])
        def estimator(alpha):
            return make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver="cholesky"))
        errors=[]
        for alpha in (1.,30.,300.,3000.):
            estimated=estimator(alpha).fit(feats[~calibration],examples[~calibration]).predict(feats[calibration])
            # Scale rotation to a transverse displacement at the protocol depth of 1 m.
            errors.append(np.mean((estimated-examples[calibration])**2))
        alpha=(1.,30.,300.,3000.)[np.argmin(errors)]
        model=estimator(alpha).fit(feats,examples)
        delta=model.predict(xval).reshape(-1,5,6)
        delta-=delta[:,2:3].copy()
        result[arm]=np.stack([r[2] for r in val_cases])+delta
        config[arm]=alpha
    return result,config

def local_to_world(nodes,p,rotation,offsets):
    times=np.linspace(-.01,.01,5)
    origin=p+nodes[:,:3]@rotation.T
    orientations=Rotation.from_matrix(rotation@Rotation.from_rotvec(nodes[:,3:]).as_matrix())
    positions=np.stack([np.interp(offsets,times,col) for col in origin.T],1)
    return positions,Slerp(times,orientations)(offsets).as_matrix()

@torch.inference_mode()
def run():
    configure()
    tr=Inputs("train");val=Inputs("validation")
    fit=packed(tr);cases=packed(val)
    corrected,alphas=estimates(tr,val,fit,cases)
    reference=build_model("consistency").cuda().eval()
    reference.load_state_dict(torch.load(PREVIOUS/"fits/consistency-B-642501/best.pt",weights_only=True,map_location="cpu"))
    output=[]
    setup={}
    for n,(i,j,sensor,command) in enumerate(cases):
        route=val.routes[i]; info=route.r
        if i not in setup:
            setup[i]=clearance.setup(info)
            view=setup[i][-1]
            for k in read(clearance.ROOT/"plan.json")[info["family"]]:
                box=view.boxes[k]
                box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        pose,centers,positions,rotations,view=setup[i]
        frame=info["ids"][j];ctr=centers[frame]
        ts,_=clearance.imaging.render.quadrature(centers[frame:frame+1],20,48)
        ts=ts[0]
        exact=clearance.imaging.kernel(view,*pose(ts))
        args,ref=val.batch([(i,j,0,0)],"path")
        img,xy,_,s,c=args
        for cond,pred in (("sensor_prediction",sensor),("command_prediction",command),("true_five_nodes",route.truth[j]),
                          *((arm+"_residual",arr[n]) for arm,arr in corrected.items())):
            wp,wr=local_to_world(pred,positions[frame],rotations[frame],ts-ctr)
            simulated=clearance.imaging.kernel(view,wp,wr)
            maps=torch.as_tensor(motion_maps(pred[None],False),device=img.device)
            restored=reference(img,xy,maps,s,c,c[:,:,:12]).clamp(0,1).mul(255).round()
            output.append(dict(route=info["key"],family=info["family"],frame=frame,condition=cond,
                               clean_exposure_mse=float(np.mean(((simulated-exact)*255)**2)),
                               restored_mse=(restored-ref.mul(255).round()).square().mean().item()))
    write_rows(HERE/"diagnostics/geometry-residual-frames.csv",output)
    means={}
    for column in ("clean_exposure_mse","restored_mse"):
        gg=defaultdict(lambda:defaultdict(list))
        for r in output:gg[r["condition"]][r["family"]].append(r[column])
        means[column]={k:float(np.mean([np.mean(v) for v in group.values()])) for k,group in gg.items()}
    save_json(HERE/"diagnostics/geometry-residual.json",dict(train_strong=len(fit),validation_strong=len(cases),regularization=alphas,means=means))
    print(means)
if __name__=="__main__":run()
