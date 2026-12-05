"""Allocate the reserved numerical seeds to the newly admitted optical outcome only."""
from shared import *
def register():
    gate=read(D/'bridge-results.json');assert gate['pass_gate'],'independent optical gate failed'
    n=24;cases=[]
    for i in range(n):
        seed=95411840+i;rng=np.random.default_rng(seed)
        sign=1 if (i//3+i%3)%2 else -1
        start=(.82,.86,.90)[i%3]
        case=dict(clip_id=f'cfa-test-{i+1:02}',seed=seed,scene_seed=seed+300000,surface=['flat','wave','uneven'][i%3],
            initial_pose={k:round(rng.uniform(-h,h),6) for k,h in [('x',.13),('y',.13),('yaw',.11)]},depth=round(rng.uniform(.78,1.05),6),
            bearing=round(rng.uniform(-.10,.10),6),phase=round(rng.uniform(-np.pi,np.pi),6),target_amplitude=round(rng.uniform(.050,.080),6),
            frequency=round(rng.uniform(.68,1.04),6),contrast=.37,profile='moving-inspection',
            command_waypoints=[[-2,0,0,0],[.12,0,0,0],[.40,.17,0,0],[1.68,.17,0,0]],
            packet=dict(issue=round(start-.120,4),start=start,stop=round(start+.44,4),ramp=.04,vy=round(sign*rng.uniform(.40,.55),6)))
        cases.append(case)
    write(D/'test/design.json',dict(sample_hz=200,control_hz=50,warmup_s=2,duration_s=1.68,observer_transport_ms=0,camera_offset_m=[.15,0,.15],frames=50,subframes=48,clips=cases,arms=['mhc']))
if __name__=='__main__':register()
