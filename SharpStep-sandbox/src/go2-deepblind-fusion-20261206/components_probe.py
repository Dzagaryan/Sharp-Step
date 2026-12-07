"""Which part of motion changes the simulated photograph and which part affects restored RGB?"""
import collections
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import torch
from study_data import HERE,PREVIOUS,Inputs,FLAGS,predictor,motion_maps,write_rows,save_json
from data import read
from fit_study import build_model
from screen import configure
import clearance

@torch.inference_mode()
def main():
    configure();val=Inputs("validation");rows=[]
    nets={}
    for name in ("consistency","inverse"):
        net=build_model(name).cuda().eval()
        net.load_state_dict(torch.load(PREVIOUS/"fits"/f"{name}-B-642501"/"best.pt",weights_only=True,map_location="cpu"))
        nets[name]=net
    for i,r in enumerate(val.routes):
        pose,centers,p,rot,view=clearance.setup(r.r)
        for k in read(clearance.ROOT/"plan.json")[r.r["family"]]:
            box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        view.call=clearance.imaging.fast_sharp()
        pred=predictor("feature",-1)(r.s,r.c,r.g,FLAGS["off"])
        for j in np.flatnonzero(r.strength>=4.37):
            k=r.r["ids"][j];center=centers[k]
            ts,_=clearance.imaging.render.quadrature(centers[k:k+1],20,48);ts=ts[0]
            pp,rr=pose(ts);raw=clearance.imaging.kernel(view,pp,rr)
            tp=center+np.linspace(-.01,.01,5)
            p5,r5=pose(tp)
            piecewise=np.stack([np.interp(ts,tp,col) for col in p5.T],1)
            piece_rot=Slerp(tp,Rotation.from_matrix(r5))(ts).as_matrix()
            conditions={"rotation_only":(np.broadcast_to(p[k],pp.shape),rr),
                        "translation_only":(pp,np.broadcast_to(rot[k],rr.shape)),
                        "five_true_nodes":(piecewise,piece_rot)}
            for name,(position,rotation) in conditions.items():
                altered=clearance.imaging.kernel(view,position,rotation)
                rows.append(dict(family=r.r["family"],route=r.r["key"],frame=k,task="clean_blur_deviation",model="raytrace",
                                 condition=name,mse=float(np.mean(((altered-raw)*255)**2))))
            args,ref=val.batch([(i,j,0,0)],"path")
            img,xy,_,s,c=args
            y0=pred[j:j+1].copy()
            pure_rot=y0.copy();pure_rot[:,:,:3]=0
            pure_trans=y0.copy();pure_trans[:,:,3:]=0
            line=np.linspace(y0[:,0],y0[:,-1],5,axis=1);line-=line[:,2:3].copy()
            for nm,net in nets.items():
                for label,path in (("normal",y0),("rotation_only",pure_rot),("translation_only",pure_trans),
                                   ("five_true_nodes",r.truth[j:j+1]),("endpoints_line",line),("no_motion",y0*0)):
                    m=torch.as_tensor(motion_maps(path,nm=="inverse"),device=img.device)
                    out=net(img,xy,m,s,c,c[:,:,:12]).clamp(0,1).mul(255).round()
                    mse=(out-ref.mul(255).round()).square().mean().item()
                    rows.append(dict(family=r.r["family"],route=r.r["key"],frame=k,task="restored_rgb",model=nm,condition=label,mse=mse))
    write_rows(HERE/"diagnostics/motion-components.csv",rows)
    g=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in rows:g[(r["task"],r["model"],r["condition"])][r["family"]].append(r["mse"])
    result=[dict(task=key[0],model=key[1],condition=key[2],mse=float(np.mean([np.mean(v) for v in m.values()]))) for key,m in g.items()]
    save_json(HERE/"diagnostics/motion-components.json",result);print(result)
if __name__=="__main__":main()
