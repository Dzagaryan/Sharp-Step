"""Drop every unavailable packet before using each individual observer; project held-out estimates."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import model as m
from predict import proxy

GX,GY=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
RAYS=np.column_stack((np.ones(GX.size),-GX.ravel()/138.,-GY.ravel()/138.))
def project(x):
    r=Rotation.from_rotvec(x[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(x),5,3,3)
    pts=RAYS[None,None]-x[:,:,None,:3]
    p=np.einsum("btji,btpj->btpi",r,pts)
    assert np.all(p[:,:,:,0]>.1)
    return -138.*p[:,:,:,1:]/p[:,:,:,0,None]


def gold(t,pos,q,centers,ms):
    rel=np.linspace(-ms/2000,ms/2000,5);times=centers[:,None]+rel[None,:]
    x=np.stack([np.interp(times,t,z) for z in pos.T],axis=2)
    r=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(times.ravel()).as_matrix().reshape(len(x),5,3,3)
    inv=r[:,2].transpose(0,2,1)
    y=np.concatenate((np.einsum("bij,btj->bti",inv,x-x[:,2:3]),Rotation.from_matrix((inv[:,None]@r).reshape(-1,3,3)).as_rotvec().reshape(len(x),5,3)),axis=2)
    return project(y)


def estimate_path(z,ms):
    off=np.linspace(-ms/2000,ms/2000,5)
    hi=np.searchsorted(m.OFF,off,"right").clip(max=4)
    low=hi-1;a=(off-m.OFF[low])/(m.OFF[hi]-m.OFF[low])
    return project(z[:,low]*(1-a)[None,:,None]+z[:,hi]*a[None,:,None])


def physical_prefix(s,cut):
    result={}
    for k,(meas,arrival,vals) in s.items():
        mask=arrival<=cut+1e-10
        if k=="j":mask &= (meas<cut-1e-10)
        result[k]=tuple(arr[mask] for arr in (meas,arrival,vals))
    return result


def main():
    output={};rows=[]
    for spec in m.cases():
        name=spec["key"]
        c,s,feet,t,pos,q,_=m.load(spec)
        with np.load(m.ROOT/"predictions"/(name+".npz")) as z:fields={k:z[k] for k in z.files}
        golds={ms:gold(t,pos,q,c,ms) for ms in (2,8)}
        dims=[];removed=0
        per=[dict(case=name,domain=spec["domain"],frame=i) for i in range(len(c))]
        for stage,ms,key in (("pre",8,"cutoff_pre_s"),("post",2,"cutoff_post_2_s"),("post",8,"cutoff_post_8_s")):
            cut=fields[key]
            for kind,delay in (("S",0),("J",0),("J",5)):
                ss=m.delivery(s,delay/1000)
                full,plain,prior,active=m.features(ss,feet,cut,kind)
                for i,stamp in enumerate(cut):
                    prefix=physical_prefix(ss,stamp)
                    independent,_,prior_i,active_i=m.features(prefix,feet,np.array([stamp]),kind)
                    np.testing.assert_array_equal(independent[0],full[i]);np.testing.assert_array_equal(prior_i[0],prior[i])
                    assert active_i[0]==active[i]
                    removed+=sum(len(ss[k][0])-len(prefix[k][0]) for k in ss)
                if kind=="S":
                    no_j=dict(ss,j=tuple(arr[:0] for arr in ss["j"]))
                    no_target=m.features(no_j,feet,cut,kind)[0]
                    np.testing.assert_array_equal(no_target,full)
                arms=("J5",) if delay else (kind,kind+"0")
                for arm in arms:
                    y=m.estimate(stage,"J" if delay else arm,full,prior,active)
                    target=stage+"_"+arm+("" if stage=="pre" else "_"+str(ms))
                    np.testing.assert_array_equal(y,fields[target])
                    if stage=="pre":
                        sc=proxy(y);np.testing.assert_allclose(sc,fields["score_"+arm],rtol=0,atol=1e-11)
                        np.testing.assert_array_equal(np.where(active&(sc>=1.913800640424501),2,8),fields["ms_"+arm])
                    p=estimate_path(y,ms)
                    mse=np.mean(np.sum((p-golds[ms])**2,axis=-1),axis=(1,2))
                    for i,xi in enumerate(mse):per[i][target]=float(xi)
                dims.append(full.shape[1])
        output[name]=dict(centers=len(c),prefix_checks=9*len(c),removed_ineligible_packets=removed,
                          all_saved_fields_and_pre_choices_reproduced=True,S_identical_with_entire_J_stream_removed=True,
                          feature_width=min(dims),identical_width=max(dims)==min(dims),
                          first_frame_with_motor_copy=next((int(i) for i,n in enumerate(fields["pre_joint_count_0"]) if n),None))
        rows.extend(per)
        print(name,len(c),flush=True)
    m.save(m.ROOT/"prefix-proof.json",output)
    with (m.ROOT/"motion-mse.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)

if __name__=="__main__":main()
