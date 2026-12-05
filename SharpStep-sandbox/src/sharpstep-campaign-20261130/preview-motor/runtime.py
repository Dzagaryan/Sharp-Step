"""An issuer-side fixed search band. Fault-injection channels are separate genuine OS pipes."""
import hashlib
import time
import numpy as np
from controller import H,MID,read,view,frame_indices,pose_query,images,heads,visual_pair
from roi import follow
ORDER=('plan','sensor','feedforward','simple','prior','wrong','late','threshold','neutral')
DOSE=np.array([0.,-.30,.30])
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
class OpticalInput:
    def __init__(self,s):
        self.s=s;self.cfg=read(H/'selection.json');self.frames={};self.readout=None
    def augment(self,t,source,start,last):
        times,pos,q=map(np.stack,zip(*source));assert times[-1]<=t+1.e-9
        s=self.s;b=s['packet']['apply_sim_s'];query=pose_query(times,pos,q)
        cam=view(s,query,b)
        for j in range(start,last+1):
            center=(j+.5)/30;assert center+.004+.008<=t+1e-9
            if j not in self.frames:self.frames[j]=images(cam,query,center,j,s['scene_seed']+411223)
    def commit(self,t,source):
        b=self.s['packet']['apply_sim_s'];assert self.readout is None and abs(t-(b-.065))<1e-8
        wall=time.monotonic_ns()
        jf,old,now=frame_indices(t);self.augment(t,source,jf-1,jf)
        xy,past,valid=visual_pair(self.frames[jf-1],self.frames[jf]);ii=np.flatnonzero(valid)
        if not len(ii):ii=np.arange(len(xy))
        idx=int(ii[np.argmin(((xy[ii]-MID)**2).sum(1))]);start=xy[idx]
        target=start+(start-past[idx])*((b+.035-now)/(now-old))
        assert self.cfg['roi']=='cv'
        self.readout=dict(lock_s=t,lock_host_ns=time.monotonic_ns(),lock_compute_ms=(time.monotonic_ns()-wall)/1.e6,
             anchor_id=int(jf),source_s=now,previous_s=old,feature_id=idx,anchor_xy=start.tolist(),previous_xy=past[idx].tolist(),
             target_xy=target.tolist(),last_permitted_source_s=float(source[-1][0]))
    def act(self,t,u,source,tele,wire,wrong_receipt,late_receipt):
        start_ns=time.monotonic_ns();j,old,now=frame_indices(t);b=self.s['packet']['apply_sim_s'];r=self.readout
        assert r and wire['sim_s']<=t+1e-9 and wrong_receipt['sim_s']<=t+1e-9 and late_receipt is None
        assert r['lock_s']<wire['packet']['issued_sim_s'] and r['lock_s']<t
        idx=r['anchor_id'];self.augment(t,source,idx+1,j)
        traj={idx:np.array([r['anchor_xy']])};valid=True
        for k in range(idx+1,j+1):
            p,ok=follow(self.frames[k-1],self.frames[k],traj[k-1]);traj[k]=p;valid=valid and bool(ok[0])
        wp=np.array(self.s['command_waypoints']);vx=np.interp(t,wp[:,0],wp[:,1])
        pred,meta=heads(dict(current_vx=float(vx)),self.frames[j-1],self.frames[j],tele,t,u,wire['packet'],
                    (traj[j],traj[j-1],np.array([valid])),wrong_value=wrong_receipt['packet']['yaw_rad_s'])
        delta0=traj[j][0,0]-r['target_xy'][0];shift=self.cfg['px_native_per_rad_s']*DOSE
        ff=float(np.dot(self.cfg['ff_native_px'],[u*(b+.035-r['source_s']),wire['packet']['yaw_rad_s']*.035]))
        def select(v):return float(DOSE[np.argmin(abs(v+shift))])
        heads_out={k:select(pred[k]+delta0) if valid else 0. for k in ('sensor','plan','simple','wrong','late')}
        heads_out.update(neutral=0.,threshold=select(delta0) if valid else 0.,feedforward=select(ff))
        hyp=np.array([pred['hyp'+str(i)] for i in range(3)])+delta0
        heads_out['prior']=float(DOSE[np.argmin(np.mean(abs(hyp[:,None]+shift),axis=0))]) if valid else 0.
        assert heads_out['sensor']==heads_out['late']
        return heads_out,dict(readout=r,tracking=dict(seen=valid,last_xy=traj[j][0].tolist(),prior=traj[j-1][0].tolist()),head=meta,
            estimates_native_px={k:float(v+delta0) for k,v in pred.items()},ff_error_native_px=ff,prior_errors=hyp.tolist(),
            true_receipt_s=wire['sim_s'],wrong_receipt_s=wrong_receipt['sim_s'],late_receipt_before_action=None,
            true_yaw=wire['packet']['yaw_rad_s'],wrong_yaw=wrong_receipt['packet']['yaw_rad_s'],host_both_heads_and_new_frame_ms=(time.monotonic_ns()-start_ns)/1e6,
            frames={str(k):digest(v) for k,v in self.frames.items()})
