"""Аудит 4-кГц журналов без функций основного оценщика. Времена затвора считаются рационально."""
import hashlib,itertools,json,sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNS=ROOT.parent
ARCH=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
CAL=RUNS/'go2-gs-controls-v1/calibration.json'
RATE=4000
EVENT=Fr(81,50)
CENTER=Fr(97,60)
EXPOSURES=(2,8,20)
D=json.loads((ROOT/'design.json').read_text())

def read(path):
    return json.loads(path.read_text())
def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def first(a,b):
    diff=(a!=b).reshape(len(a),-1).any(1)
    inds=np.flatnonzero(diff)
    return int(inds[0]) if len(inds) else None
def distances(a,b):
    return np.linalg.norm(a.astype('f8')-b.astype('f8'),axis=-1)*1e6
def radians(q,s):
    q=q.astype('f8');s=s.astype('f8')
    q=q/np.linalg.norm(q,axis=-1,keepdims=True);s=s/np.linalg.norm(s,axis=-1,keepdims=True)
    s=s*np.where(np.sum(q*s,axis=-1,keepdims=True)<0.,-1.,1.)
    return 4*np.arctan2(np.linalg.norm(q-s,axis=-1),np.linalg.norm(q+s,axis=-1))
def optical_geometry(ms,rate):
    a,b=CENTER-Fr(ms,2000),CENTER+Fr(ms,2000)
    lo=int(a*rate);hi=int(b*rate)
    inside=[i for i in range(lo,hi+1) if a<=Fr(i,rate)<=b]
    after=[i for i in inside if Fr(i,rate)>EVENT]
    overlap=max(Fr(0),b-max(a,EVENT))
    quad=[a+(Fr(j,48)+Fr(1,96))*(b-a) for j in range(48)]
    return dict(open_s=float(a),close_s=float(b),rate=rate,native_nodes_in_shutter=len(inside),post_native_nodes=len(after),post_first_s=float(Fr(after[0],rate)) if after else None,post_last_s=float(Fr(after[-1],rate)) if after else None,
                post_exposure_us=float(overlap*1000000),complete_post_intervals=int(overlap*rate),partial_last_interval_us=float((overlap*rate-int(overlap*rate))*1000000/rate),
                integration_midpoints_after=sum(t>EVENT for t in quad),integration_midpoints_on_native_grid_after=sum(t>EVENT and (t*rate).denominator==1 for t in quad)),inside,after
def evidence(case,key):
    m=read(case/'physics/metadata.json')
    z=arrays(case/'physics/trajectory.npz');n=arrays(case/'native.npz');w=read(case/'wire.json')
    assert (case/'finished.txt').exists() and not m['reset_environments'] and m['sample_dt_s']==1/RATE and m['controller_dt_s']==1/50
    assert m['camera_offset_m']==D['camera_offset_m']==[.15,0,.15]
    np.testing.assert_allclose(z['time_s'],np.arange(6721)/RATE,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(z['time_s'],n['t'])
    np.testing.assert_array_equal(n['step'],n['step'][0]+np.arange(6721))
    np.testing.assert_allclose(n['motor_s'],np.arange(84)/50,rtol=0,atol=1e-12)
    for k,j in [('body_command_m_s_rad_s','cmd'),('joint_target_issued_rad','joint')]:np.testing.assert_array_equal(z[k][0,1:],n[j])
    assert z['imu'].shape==(1,6721,6) and z['joints'].shape==(1,6721,24) and z['contacts_n'].shape==(1,6721,4)
    assert np.isfinite(z['imu']).all() and np.unique(n['imu_s']).size==6721
    du=np.diff(n['imu_s'])*1e6
    assert min(du)>249 and max(du)<251
    assert len({v['sha256'] for v in w})==len({v['hex'] for v in w})==1
    channels={e['kind']:e for e in w}
    assert len(channels)==3 and channels['issued']['host_s']<=min(channels[k]['host_s'] for k in ('motor','observer'))
    content=bytes.fromhex(channels['observer']['hex'])
    packet=json.loads(content)
    assert hashlib.sha256(content).hexdigest()==channels['observer']['sha256']
    assert set(packet)=={'apply_sim_s','end_sim_s','issued_sim_s','plan_id','yaw_rad_s'} and packet==key['packet']
    timings=[channels[k]['sim_s'] for k in ('issued','motor','observer')]
    np.testing.assert_allclose(timings,[1.56,1.56,1.565],atol=1e-12,rtol=0)
    assert all(abs(n['cmd'][81:,2]-packet['yaw_rad_s'])<1e-6)
    za=arrays(ARCH/'physical'/key['clip_id']/'physics/trajectory.npz')
    np.testing.assert_allclose(np.diff(za['time_s']),.005,rtol=0,atol=1e-12)
    i=int(EVENT*RATE);j=int(EVENT*200)
    c=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    # Physical fine vs independently integrated historical coarse, aligned to their public native time.
    arch_delta=dict(position_mm=float(distances(c[i],za['camera_position_m'][0,j])/1000),orientation_deg=float(np.degrees(radians(q[i],za['camera_orientation_wxyz'][0,j]))))
    arcs={}
    for ms in EXPOSURES:
        _,inside,after=optical_geometry(ms,RATE)
        def path(idx):
            if len(idx)<2:return dict(position_path_um=0.,orientation_path_mrad=0.)
            return dict(position_path_um=float(distances(c[idx][1:],c[idx][:-1]).sum()),orientation_path_mrad=float(1000*radians(q[idx][1:],q[idx][:-1]).sum()))
        full=path(inside)
        post=path(([i]+after) if after else [])
        arcs[str(ms)]=dict(entire_measured_node_path=full,post_measured_path=post)
    s=dict(t0_s=float(n['t'][0]),last_sim_s=float(n['t'][-1]),steps=len(n['t'])-1,step0=int(n['step'][0]),step_last=int(n['step'][-1]),imu_distinct=int(np.unique(n['imu_s']).size),imu_deltas_us=[float(np.min(du)),float(np.max(du))],imu_elapsed_minus_native_us_at_fork=float((n['imu_s'][i]-n['imu_s'][0]-float(EVENT))*1e6),imu_elapsed_minus_native_us_at_end=float((n['imu_s'][-1]-n['imu_s'][0]-n['t'][-1])*1e6),imu_value_changes=int(np.any(np.diff(z['imu'][0],axis=0)!=0,axis=1).sum()),recorded_motors=len(n['motor_s']),wire_sim_s=timings,packet_sha=channels['observer']['sha256'],archive_at_fork=arch_delta,displacements=arcs)
    return n,z,w,s
def pair(key1,key2,a,b):
    n,z,_,_=a;m,y,_,_=b
    state=['camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n','foot_height_m','joint_target_rad','foot_position_b_m']
    fd={k:first(z[k][0],y[k][0]) for k in state}
    ctl={k:first(n[k],m[k]) for k in ('cmd','actor','joint')}
    i=int(EVENT*RATE)
    assert all(k is None or k>i for k in fd.values()) and all(k==81 for k in ctl.values())
    assert all(fd[k]==i+1 for k in state[:5])
    tr={}
    for ms in EXPOSURES:
        _,inside,after=optical_geometry(ms,RATE)
        pos=distances(z['camera_position_m'][0,inside],y['camera_position_m'][0,inside])
        rot=1000*radians(z['camera_orientation_wxyz'][0,inside],y['camera_orientation_wxyz'][0,inside])
        tr[str(ms)]=dict(node_max_xyz_um=float(max(pos)),at_xyz_s=float(z['time_s'][inside[int(np.argmax(pos))]]),
                         node_max_orientation_mrad=float(max(rot)),at_orientation_s=float(z['time_s'][inside[int(np.argmax(rot))]]))
        if ms==2:assert pos.max()==rot.max()==0.
    return dict(pair=[key1,key2],first_physical_step_relative_to_start=fd,first_physical_s={k:None if v is None else float(z['time_s'][v]) for k,v in fd.items()},first_motor_tick=ctl,
        actual_12d_difference_l2=float(np.linalg.norm(n['actor'][81].astype('f8')-m['actor'][81].astype('f8'))),exposures=tr)
def main():
    # Validate both calibration contract and the camera actually constructed by the acquisition renderer.
    sys.path.insert(0,str(RUNS.parent/'control_gs'))
    import render
    from scipy.spatial.transform import Rotation
    k=read(CAL);K=np.array(k['K'])
    sample=arrays(ROOT/'physical'/D['clips'][0]['clip_id']/'physics/trajectory.npz')
    xyz=sample['camera_position_m'][0,0];orientation=Rotation.from_quat(sample['camera_orientation_wxyz'][0,0,[1,2,3,0]]).as_matrix()
    view=render.Renderer.from_pose(xyz,orientation,D['clips'][0]['scene_seed'],True)
    np.testing.assert_array_equal(view.lens,[K[0,0],K[1,1],K[0,2],K[1,2]])
    assert k['resolution_wh']==[384,216] and view.linear.shape==(216,384,3) and k['distortion_model']=='none'
    assert k['camera_to_body_translation_m']==D['camera_offset_m'] and k['camera_to_body_quaternion_wxyz']==[1,0,0,0]
    data={c['clip_id']:evidence(ROOT/'physical'/c['clip_id'],c) for c in D['clips']}
    first_key=D['clips'][0]['clip_id'];base=data[first_key];repeat=evidence(ROOT/'repeat'/first_key,D['clips'][0])
    for i in (0,1):
        assert base[i].keys()==repeat[i].keys()
        for key in base[i]:np.testing.assert_array_equal(base[i][key],repeat[i][key])
    for a,b in zip(base[2],repeat[2],strict=True):assert {k:v for k,v in a.items() if k!='host_s'}=={k:v for k,v in b.items() if k!='host_s'}
    pairs=[]
    for family in sorted({c['family'] for c in D['clips']}):
        ids=[x['clip_id'] for x in D['clips'] if x['family']==family]
        for left,right in itertools.combinations(ids,2):pairs.append(pair(left,right,data[left],data[right]))
    counts={str(rate):{str(ms):optical_geometry(ms,rate)[0] for ms in EXPOSURES} for rate in (4000,200)}
    mx={str(ms):dict(pair_max_position_um=max(r['exposures'][str(ms)]['node_max_xyz_um'] for r in pairs),pair_max_orientation_mrad=max(r['exposures'][str(ms)]['node_max_orientation_mrad'] for r in pairs)) for ms in EXPOSURES}
    return dict(assigned=9,independent_families=3,clip_data={c:x[3] for c,x in data.items()},repeat=first_key,all_repeated_npz_fields=len(base[0])+len(base[1]),pairwise=pairs,grid=counts,max_over_pairs=mx,
               calibration=dict(K=k['K'],lens_used=view.lens.tolist(),size=k['resolution_wh'],mount=k['camera_to_body_translation_m'],cam_quaternion_wxyz=k['camera_to_body_quaternion_wxyz'],optical_axes=k['optical_axes']))
if __name__=='__main__':
    obj=main();p=HERE/'results.json'
    if '--check' in sys.argv:assert read(p)==obj
    else:p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
