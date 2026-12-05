"""Independent finite-arrival feature construction and angular transport on 63 rays."""
import hashlib,json,itertools,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Slerp,Rotation
D=Path(__file__).resolve().parents[1];R=D.parent
sys.path.insert(0,str(R/'north-star-window-command-live-v1'))
from input_features import predict,OFF
def rd(path):return json.loads(path.read_text())
def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def cost(u,v):
    m=((u[:,None]-v[None,:])**2).sum(-1)
    r,c=linear_sum_assignment(m)
    return float(m[r,c].mean())
def project(arr):
    px,py=np.meshgrid(np.linspace(-75.,75.,9),np.linspace(-41.,41.,7))
    world=np.stack([np.ones(px.size),-px.ravel()/138.,-py.ravel()/138.],axis=1)
    rr=Rotation.from_rotvec(arr[:,3:]).as_matrix()
    local=(world[None]-arr[:,None,:3])@rr
    return (-138.*local[:,:,1:]/local[:,:,:1]).swapaxes(0,1)
def run():
    assert (D/'station-released.txt').is_file()
    spec=rd(D/'design.json');assert len(spec['clips'])==27
    with np.load(R/'north-star-preview-mechanism-v1/head-preview60.npz') as s:scale=s['scale'];w=s['weights']
    records={};families={};max_raw_err=0.;max_shape_err=0.;counter=0
    for fam in spec['families']:
        family=fam['family'];cases=[s for s in spec['clips'] if s['family']==family]
        clips={s['clip_id']:dict(np.load(D/'physical'/s['clip_id']/'physics/trajectory.npz')) for s in cases}
        first=[]
        for u,v in itertools.combinations(clips.values(),2):
            for name,step,lat in [('imu',20,.020),('joints',4,.020),('contacts_n',2,.005)]:
                d=np.any(u[name][0,::step]!=v[name][0,::step],axis=1);ix=np.flatnonzero(d)
                if len(ix):first.append(float(u['time_s'][::step][ix[0]]+lat))
        boundary=min(first); ids=[f for f in range(fam['first'],fam['first']+12) if np.floor(((f+.5)/30-.020)*200+1e-8)/200<boundary-1e-9]
        assert ids
        group={m:{k:[] for k in ('H','HP')} for m in (8,20)}
        for name,z in clips.items():
            root=D/'physical'/name;signed=rd(D/'scores'/(name+'.json'));assert [r['frame'] for r in signed['rows']]==ids
            pkt=next(v for v in rd(root/'wire.json')['events'] if v['kind']=='observer');wire=bytes.fromhex(pkt['hex']);assert hashlib.sha256(wire).hexdigest()==pkt['sha256']
            msg=json.loads(wire);t=z['time_s'];p=z['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]));case=[]
            for r in signed['rows']:
                i=r['frame'];c=(i+.5)/30;lock=np.floor((c-.020)*200+1e-8)/200;assert r['lock']==lock
                channels={}
                for k,nam,step,lag in [('imu','imu',20,.02),('joint','joints',4,.02),('stance','contacts_n',2,.005)]:
                    times=t[::step];available=times+lag;mask=available<=lock+1e-12
                    channels[k]=(times[mask],available[mask],z[nam][0,::step][mask])
                    assert np.max(channels[k][1])<=lock+1e-12
                pred,valid=predict(channels,'S',lock,True);assert valid
                delta=np.zeros(8)
                for j,q in enumerate(c+np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])):
                    if pkt['sim_s']<=lock+1e-12 and msg['apply_sim_s']-1e-12<=q<msg['end_sim_s']-1e-12:delta[j]=msg['yaw_rad_s']-float(channels['imu'][2][-1,2])
                models={'H':pred,'HP':pred+((delta/scale)@w).reshape(5,6)}
                assert all(fp(v)==r['forecast_sha'][k] for k,v in models.items())
                p0=np.array([np.interp(c,t,col) for col in p.T]);r0=rot(c).as_matrix()
                for ms in (8,20):
                    signed_exp=r['exposures'][str(ms)]['geometry']
                    with np.load(root/'shutter-poses.npz') as st:qs=st['times_ms'+str(ms)][i]
                    np.testing.assert_allclose(qs,c+((np.arange(48)+.5)/48-.5)*ms/1000,rtol=0,atol=2e-15)
                    tab=np.column_stack([np.interp(qs,t,col) for col in p.T]);rc=rot(qs).as_matrix()
                    truth=np.column_stack(((tab-p0)@r0,Rotation.from_matrix(r0.T@rc).as_rotvec()))
                    uvref=project(truth)
                    for label,nodes in models.items():
                        tr=np.column_stack([np.interp(qs-c,OFF,col) for col in nodes.T]);a=project(tr);assert fp(tr)==signed_exp[label]['trajectory_sha']
                        raw=np.mean([cost(x,y) for x,y in zip(a,uvref)])
                        shape=np.mean([cost(x-x.mean(0),y-y.mean(0)) for x,y in zip(a,uvref)])
                        canon=signed_exp[label]['canonical'];de=abs(raw-canon['w2_mse']);ce=abs(shape-canon['shape_mse']);max_raw_err=max(de,max_raw_err);max_shape_err=max(ce,max_shape_err)
                        assert max(de,ce)<1e-10
                        case.append(dict(frame=i,ms=ms,method=label,w2_mse=float(raw),shape_mse=float(shape)));counter+=1
                        group[ms][label].append(raw)
            records[name]=case
        families[family]=dict(first_distinct_s=boundary,ids=ids,results={m:{k:float(np.sqrt(np.mean(vals))) for k,vals in g.items()} for m,g in group.items()})
    out=dict(checked_cases=len(records),checked_forecast_paths_and_w2=counter,largest_absolute_W2_squared_difference=float(max_raw_err),largest_centered_difference=float(max_shape_err),families=families,cases=records)
    (D/'independent/results.json').write_text(json.dumps(out,sort_keys=True,indent=1)+'\n')
if __name__=='__main__':run()
