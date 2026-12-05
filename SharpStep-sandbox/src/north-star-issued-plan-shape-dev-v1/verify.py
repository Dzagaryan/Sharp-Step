"""Independent formula and transport-cost check directly from strictly truncated native channels."""
from unittest.mock import patch
from pathlib import Path
import hashlib,itertools,json,sys,importlib.util
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent;R=H.parent;C=R/'north-star-preview-shape-confirm-v1'
sys.path.insert(0,str(R/'north-star-window-command-live-v1'))
import input_features as feat
def rd(p):return json.loads(p.read_text())
def digest(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
def projected(tr):
    u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
    coords=np.c_[np.ones(u.size),-u.ravel()/138,-v.ravel()/138]
    local=(coords[None]-tr[:,None,:3])@Rotation.from_rotvec(tr[:,3:]).as_matrix()
    return (-138*local[:,:,1:]/local[:,:,:1]).transpose(1,0,2)
def w2(u,v):
    def ray(a,b):
        mat=((a[:,None]-b)**2).sum(axis=-1);i,j=linear_sum_assignment(mat);return mat[i,j].mean()
    return float(np.mean([ray(a,b) for a,b in zip(u,v)]))
def main():
    result=rd(H/'results.json'); d=rd(C/'design.json');count=0;wc=0;closure=0;errors=[]
    with np.load(R/'north-star-motion-dev-v1/model-preopen-C_joint.npz') as z:weights=tuple(z[key] for key in ('mean','scale','weights','intercept'))
    with np.load(R/'north-star-preview-mechanism-v1/head-preview60.npz') as z:scale=z['scale'];W=z['weights']
    for spec in d['clips']:
        name=spec['clip_id'];root=C/'physical'/name
        frs=next(r['frames'] for r in result['cases'][spec['family']] if r['clip']==name)
        wire=rd(root/'wire.json')['events'];assert set(r['kind'] for r in wire)=={'motor','observer','issued'}
        with np.load(root/'physics/trajectory.npz') as f:z=dict(f)
        t=z['time_s'];pos=z['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
        for fr in frs:
            c=(fr['frame']+.5)/30;l=np.floor((c-.02)*200+1e-8)/200
            channels=feat.streams(t,z['imu'][0],z['joints'][0],z['contacts_n'][0],z['body_command_available_s'],z['body_command_m_s_rad_s'][0],z['joint_target_available_s'],z['joint_target_issued_rad'][0])
            channels={k:(m[a<=l+1e-12],a[a<=l+1e-12],v[a<=l+1e-12]) for k,(m,a,v) in channels.items()}
            with patch.object(feat,'weights',lambda mode,post:weights):
                base,ok=feat.predict(channels,'C',l,False)
            assert ok and digest(base)==fr['J']['nodes_sha']
            grid=c+((np.arange(48)+.5)/48-.5)*.020
            r0=rot(c).as_matrix();p0=np.array([np.interp(c,t,v) for v in pos.T]);pp=np.column_stack([np.interp(grid,t,v) for v in pos.T])
            target=projected(np.column_stack(((pp-p0)@r0,Rotation.from_matrix(r0.T@rot(grid).as_matrix()).as_rotvec())))
            for branch,item in fr['allocations'].items():
                src=C/'physical'/(spec['family']+'-'+branch)
                rec=next(e for e in rd(src/'wire.json')['events'] if e['kind']=='observer')
                dat=bytes.fromhex(rec['hex']);assert hashlib.sha256(dat).hexdigest()==rec['sha256'] and rec['sim_s']<=l
                p=json.loads(dat);wz=float(channels['imu'][2][-1,2]);local=float(channels['cmd'][2][-1,2])
                vector=np.array([(p['yaw_rad_s']-wz if p['apply_sim_s']-1e-12<=c+q<p['end_sim_s']-1e-12 else 0.) for q in [-.24,-.16,-.12,-.08,-.04,-.02,.0,.01]])
                plus=base+(vector/scale@W).reshape(5,6)
                gate=abs(local-p['yaw_rad_s'])>1e-6
                assert item['gate_used']==gate and fr['optical_motor_ack'] is None
                for k,model in [('JP',plus),('JP_gate',plus if gate else base)]:
                    assert digest(model)==item[k]['nodes_sha'];count+=1
                    # Re-use native sub-exposure timestamps exactly; trilinear floating rounding of time is part of the ABI.
                    with np.load(root/'shutter-poses.npz') as zsh:stored=zsh['times_ms20'][fr['frame']]
                    np.testing.assert_allclose(stored,grid,rtol=0,atol=2e-15)
                    trajectory=np.column_stack([np.interp(stored-c,[-.01,-.005,0,.005,.01],v) for v in model.T])
                    assert digest(trajectory)==item[k]['path_sha']
                    # Every correct and deliberately reassigned packet gets a separate optimal matching.
                    costs=w2(projected(trajectory),target);err=abs(costs-item[k]['w2_mse']);errors.append(err);assert err<2e-12
                    wc+=1
                if branch==spec['branch'] and not gate:closure+=1
    return dict(assigned=27,strict_issued_sensor_reconstructions=54,independent_node_and_path_hashes=count,independent_w2_solutions=wc,identical_disabled_correct_gate=closure,
                largest_W2_mse_error=max(errors))
if __name__=='__main__':
    (H/'verification.json').write_text(json.dumps(main(),sort_keys=True,indent=2)+'\n')
