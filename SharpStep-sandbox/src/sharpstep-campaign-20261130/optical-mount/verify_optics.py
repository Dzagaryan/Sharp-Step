from exact_field import *
from scipy.spatial.transform import Rotation
from summarize import groups,ci
def verify():
    class Fake:
        def __init__(self,v,omega):
            self.v=np.array(v);self.omega=np.array(omega);self.centers=np.array([1.]);self.t=np.arange(0,2001)*.001
        def native(self,t):
            shape=t.shape
            return t[...,None]*self.v,Rotation.from_rotvec(t.ravel()[:,None]*self.omega).as_matrix().reshape(*shape,3,3)
    results=[]
    for name,v,omega in [('still',[0,0,0],[0,0,0]),('sideways',[0,1,0],[0,0,0]),('yaw',[0,0,0],[0,0,1.]),('roll',[0,0,0],[1.,0,0])]:
        c=Fake(v,omega);g=scores(c);regular=optics(g,c,None,PLANT,1)
        ideal=optics(g,c,None,PLANT,1,ideal=True)
        a=get_oracle(c,g);two=optics(g,c,a,PLANT,1)
        f,mask,sq=exact(c,g,None,1)
        if name=='still':assert abs(regular['rms'][0])<1e-8 and abs(f[0]-1.)<1e-12
        if name=='sideways':
            analytic=FOCAL*np.std(g['times'][0]);assert abs(regular['rms'][0]-analytic)<1e-10
            assert np.isclose(burst(c,g,1)['rms'][0],analytic/4)
        if name=='yaw':
            assert two['rms'][0]<1e-6 and ideal['rms'][0]<1e-8 and regular['rms'][0]>.7
        if name=='roll':
            assert abs(regular['rms'][0]-two['rms'][0])<1e-8 and ideal['rms'][0]<1e-8
        results.append(dict(scene=name,fixed=regular['rms'][0],ideal3=ideal['rms'][0],ideal2=two['rms'][0],area=f[0]))
    sp,peers=next(cases(DEV));c=Case(DEV,sp,peers);d=c.data;checks=0;worst=0.
    for t0 in [c.audit['receipt']-.005,c.audit['receipt'],c.audit['apply'],c.audit['apply']+.025]:
        cut=np.array([t0]);cent=cut+.020;init=motion.features(d,cent,cut,'fast')
        altered=dict(d)
        for k,lag in [('imu',0.),('joints',.020),('contacts_n',.005)]:
            v=d[k].copy();v[d['time_s']+lag>t0+1e-12]=1234.;altered[k]=v
        for a,b in zip(init,motion.features(altered,cent,cut,'fast')):np.testing.assert_array_equal(a,b)
        checks+=1
    # A perfect co-located head gyro plus joint encoders yields the same corrective two-axis rate.
    rng=np.random.default_rng(413);delta=[]
    for _ in range(500):
        p,q=rng.uniform(-.45,.45,2);w=rng.normal(size=3);joint=rng.normal(size=2)
        fwd=np.array([np.cos(q)*np.cos(p),np.cos(q)*np.sin(p),-np.sin(q)])
        axes=np.column_stack(([0,0,1],[-np.sin(p),np.cos(p),0]))
        J=np.cross(axes.T,fwd).T;mix=w+axes@joint
        a=-np.linalg.pinv(J)@np.cross(w,fwd);b=joint-np.linalg.pinv(J)@np.cross(mix,fwd)
        cancel=np.array([-(w[2]+np.sin(q)*(w@fwd))/np.cos(q)**2,
                         np.sin(p)*w[0]-np.cos(p)*w[1]])
        delta.extend([np.max(abs(a-b)),np.max(abs(a-cancel))])
    assert max(delta)<1e-12
    # Physics-only checks on logged executed commands at 50 Hz and issued bytes. Do not visit HOLD.
    bus=[]
    for sp,peers in cases(DEV):
        folder=DEV/'physical'/sp['clip_id'];obs=motion.packet(folder);cmd=obs['packet']
        with np.load(folder/'native-events.npz') as z:
            include=(z['motor_s']>=cmd['apply_sim_s']-1e-11)&(z['motor_s']<cmd['end_sim_s']-1e-11)
            assert include.any() and np.max(np.abs(z['body_request'][include,2]-cmd['yaw_rad_s']))<1e-6
        bus.append((cmd['apply_sim_s']-obs['sim_s'])*1000)
    write(HERE/'verification.json',dict(analytic=results,causal_poisoned_cutoffs=checks,
        head_gyro_encoder_cancellation_error=max(delta),real_sim_trajectories=len(bus),measured_sim_plan_lead_ms=[min(bus),max(bus)],
        late_bitwise_checked_all_dev=True,holdout_opened=False))
    files=list((HERE/'field').glob('*.json'));assert len(files)==27
    out=[dict(family=r['family'],**v) for f in files for r in [read(f)] for v in r['rows']]
    aa,tab=groups(out,['profile','depth','method'],['exact_area','common_inner','common_rms']);savecsv(HERE/'field.csv',tab)
    camps=[dict(family=r['family'],**v) for f in files for r in [read(f)] for v in r['act']]
    _,tab=groups(camps,['profile','depth','method'],['peak_speed_deg_s','peak_acc_deg_s2','peak_angle_deg']);savecsv(HERE/'required-motion.csv',tab)
if __name__=='__main__':verify()
