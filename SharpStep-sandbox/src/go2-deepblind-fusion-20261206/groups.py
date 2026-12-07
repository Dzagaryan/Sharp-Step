"""Frame labels and training-only thresholds. Oracle geometry is never a restoration input."""
import argparse
import json
import numpy as np
from study_data import HERE, PREVIOUS, save_json, write_rows
from data import source, fast, baseline, read
OLD=PREVIOUS.parent/"go2-deblur-multimodal-20261204"

def observations(r, ids):
    z=source(r)
    time=z["time_s"]
    cmd=z["body_command_m_s_rad_s"]
    avail=z["body_command_available_s"]
    applied=z["body_command_policy_use_s"] if "body_command_policy_use_s" in z else z["body_command_issued_s"]
    joints=z["joints"][:,:12]
    targets=z["joint_target_issued_rad"]
    target_t=z["joint_target_available_s"]
    forces=z["contacts_n"]
    force_t=z.get("proprioception_measured_s",time)
    joint_t=z.get("proprioception_available_s",time)
    centers=(np.asarray(ids)+.5)/30
    truth=fast.truth(z,centers)
    uv=2*baseline.projected_pixels(truth,1.)
    length=np.linalg.norm(np.diff(uv,axis=1),axis=-1).sum(axis=1).mean(-1)
    chord=np.linalg.norm(uv[:,-1]-uv[:,0],axis=-1).mean(-1)
    on_ground=forces>=20.
    transitions=np.any(on_ground[1:]!=on_ground[:-1],axis=1)
    contact_t=force_t[1:][transitions]
    fdelta=np.maximum(forces[1:]-forces[:-1],0).max(1)
    # Body targets are measured in m/s (x,y) and rad/s (yaw); standardized changes
    # express one unit as 0.1 m/s or 0.1 rad/s. Compare each issued target to 60 ms ago.
    previous=np.maximum(np.searchsorted(avail,avail-.060+1e-10,"right")-1,0)
    diff=(cmd-cmd[previous])/.10
    rows=[]
    for j,k in enumerate(ids):
        close=centers[j]+.010
        start=close-.020
        band=(force_t[1:]>=start-1e-12)&(force_t[1:]<=close+1e-12)
        impact=float(fdelta[band].max(initial=0.))
        transition=bool(((contact_t>=start-1e-12)&(contact_t<=close+1e-12)).any())
        candidates=np.flatnonzero((avail>close-.080)&(avail<=close+1e-12)&(applied<=close+1e-12)&(np.linalg.norm(diff,axis=1)>=1))
        joint_idx=np.searchsorted(joint_t,close+1e-12,"right")-1
        target_idx=np.searchsorted(target_t,close+1e-12,"right")-1
        mismatch=float(np.sqrt(np.mean((joints[max(0,joint_idx)]-targets[max(0,target_idx)])**2)))
        # Signed change in camera velocity from the first to last 5 ms, in the
        # shutter-centred camera frame (forward, left, up; yaw component about z).
        velocity=np.diff(truth[j][:,[0,1,5]],axis=0)/.005
        response=velocity[-1]-velocity[0]
        changed=bool(candidates.size)
        consistent=False
        near_contact=False
        if changed:
            dirs=diff[candidates]/np.linalg.norm(diff[candidates],axis=1,keepdims=True)
            consistent=bool((dirs@response>.02).any())
            near_contact=bool(contact_t.size and np.any((np.abs(contact_t[:,None]-applied[candidates])<=.020+1e-12)&(contact_t[:,None]<=close+1e-12)))
        rows.append(dict(family=r["family"],route=r["key"],frame=k,strong=int(length[j]>=4.37),
                         length_px=float(length[j]),chord_fraction=float(chord[j]/max(1e-9,length[j])),impact_n=impact,
                         support_change=int(transition),joint_gap_rad=mismatch,cmd_change=int(changed),
                         cmd_response=int(consistent),cmd_near_contact=int(near_contact)))
    return rows

def classify(rows,thresholds):
    for r in rows:
        r.update(quiet=int(not r["strong"]),relative_curvature=int(r["strong"] and r["chord_fraction"]<=thresholds["chord_fraction_q20"]),
                 return_path=int(r["strong"] and r["chord_fraction"]<=.5),
                 impact=int(r["impact_n"]>=thresholds["impact_n_q80"]),
                 joint_gap=int(r["joint_gap_rad"]>=thresholds["joint_gap_rad_q80"]))
    return rows

def main(split):
    if split=="prospective-1":
        root=HERE/split; routes=read(root/"routes.json")
    else:
        routes=[r for r in read(OLD/"routes.json") if r["split"]==split]
    rows=[row for r in routes for row in observations(r,list(range(150)) if split=="prospective-1" else r["ids"])]
    thresholds=HERE/"groups"/"thresholds.json"
    if split=="train":
        strong=[r for r in rows if r["strong"]]
        values={k+"_q"+str(q):float(np.percentile([r[k] for r in strong],q)) for k,q in
                (("chord_fraction",20),("impact_n",80),("joint_gap_rad",80))}
        if thresholds.exists() and read(thresholds)!=values:raise ValueError("Thresholds changed")
        save_json(thresholds,values)
    write_rows(HERE/"groups"/(split+".csv"),classify(rows,read(thresholds)))
    print(split,{k:sum(r[k] for r in rows) for k in ("strong","return_path","cmd_response","cmd_near_contact","impact","support_change","joint_gap")},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("train","validation","prospective-1"))
    main(parser.parse_args().split)
