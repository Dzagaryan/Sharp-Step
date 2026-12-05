from pathlib import Path
import json
import numpy as np
D=Path(__file__).resolve().parent
def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def design(stage='dev'):
    if stage=='test':assert json.loads((D/'gate.json').read_text())['pass']
    n=6 if stage=='dev' else 24
    clips=[]
    for i in range(n):
        seed=(95411720 if stage=='dev' else 95411840)+i
        rng=np.random.default_rng(seed)
        sign=1 if (i//3+i%3)%2 else -1
        start=(.82,.86,.90)[i%3]
        clips.append(dict(clip_id=f'cfa-{stage}-{i+1:02}',seed=seed,scene_seed=seed+300000,surface=['flat','wave','uneven'][i%3],
            initial_pose={k:round(rng.uniform(-h,h),6) for k,h in [('x',.13),('y',.13),('yaw',.11)]},depth=round(rng.uniform(.78,1.05),6),
            bearing=round(rng.uniform(-.10,.10),6),phase=round(rng.uniform(-np.pi,np.pi),6),target_amplitude=round(rng.uniform(.050,.080),6),
            frequency=round(rng.uniform(.68,1.04),6),contrast=.37,profile='moving-inspection',
            command_waypoints=[[-2,0,0,0],[.12,0,0,0],[.40,.17,0,0],[1.68,.17,0,0]],
            packet=dict(issue=round(start-.120,4),start=start,stop=round(start+.44,4),ramp=.04,vy=round(sign*rng.uniform(.40,.55),6))))
    arms=['mhc','wiener','tiny','mhc-plan','tiny-plan','oracle','bad','static']
    if stage=='test':arms=json.loads((D/'gate.json').read_text())['test_arms']
    spec=dict(sample_hz=200,control_hz=50,warmup_s=2,duration_s=1.68,observer_transport_ms=0,camera_offset_m=[.15,0,.15],frames=50,subframes=48,clips=clips,arms=arms)
    dump(D/stage/'design.json',spec)
if __name__=='__main__':
    import sys
    design(sys.argv[1] if len(sys.argv)>1 else 'dev')
