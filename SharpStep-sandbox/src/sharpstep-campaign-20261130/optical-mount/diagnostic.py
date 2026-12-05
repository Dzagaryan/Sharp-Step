"""Mechanism and optimistic limits on development only. No holdout files are opened here."""
from development import *
from mount import actuator
from optics import *
from collections import defaultdict
SCENARIOS={'main':PLANT,'slow':CONFIGS['slow'],'bw4':dict(PLANT,hz=4.),'bw30':dict(PLANT,hz=30.),
    'delay0':dict(PLANT,delay=0),'delay25':dict(PLANT,delay=25),'rate60':dict(PLANT,vmax=60.),'rate360':dict(PLANT,vmax=360.),
    'acc1000':dict(PLANT,amax=1000.),'acc8000':dict(PLANT,amax=8000.),'stops5':dict(PLANT,pan=5.,tilt=5.),
    'play005':dict(PLANT,backlash=.05),'play020':dict(PLANT,backlash=.20),'lever50mm':dict(PLANT,lever=.05)}
def get_oracle(case,g,depth=None):
    """Unrestricted perfect line of sight (yaw/pitch), with actual roll left at the gimbal base."""
    pos,rot=case.native(case.t)
    world=np.broadcast_to(g['rr'][:,0],pos.shape) if depth is None else g['pr']+depth*g['rr'][:,0]-pos
    target=np.einsum('tji,tj->ti',rot,world)
    return np.column_stack((np.unwrap(np.arctan2(target[:,1],target[:,0])),np.arctan2(-target[:,2],np.hypot(target[:,0],target[:,1]))))
def future_rate(case,h):
    t=(case.cut+h).clip(.003,4.997);a=case.g(t-.0025);b=case.g(t+.0025)
    return (a.inv()*b).as_rotvec()/.005
def simulate_rate(c,w,plant):
    return actuator(w,.001,plant['hz'],int(plant['delay']),np.deg2rad(plant['vmax']),np.deg2rad(plant['amax']),
                    np.deg2rad([plant['pan'],plant['tilt']]),np.deg2rad(plant['backlash']))
def limit_stats(case,ang,st):
    mask=(case.t>=case.centers[0]-.010)&(case.t<=case.centers[-1]+.010)
    s=st[mask]
    return dict(speed_cap_pct=100*s[:,0].mean(),acc_cap_pct=100*s[:,1].mean(),stop_pct=100*s[:,2].mean(),
        travel_deg=np.degrees(s[:,3].sum()),peak_pan_deg=np.degrees(abs(ang[mask,0]).max()),peak_tilt_deg=np.degrees(abs(ang[mask,1]).max()),
        whole_stop_pct=100*st[:,2].mean())
def packed(label,v,**kv):
    return [dict(label=label,frame=j,**kv,**{k:float(a[j]) for k,a in v.items()}) for j in range(len(v['rms']))]
def burst(case,g,depth):
    result=[]
    for i in range(4):
        cs=g['cs']+(i-1.5)*.005
        part=scores(case,cs,5);part.update(pr=g['pr'],rr=g['rr'])
        result.append(optics(part,case,None,PLANT,depth,extra=True))
    # Variance after independently aligning each subexposure. Exact matched Fourier phases per plane.
    return dict(rms=np.sqrt(np.mean([r['rms']**2 for r in result],axis=0)),
                mtf=np.mean([r['mtf'] for r in result],axis=0),mtf2=np.mean([r['mtf2'] for r in result],axis=0),
                crop=np.min([r['crop'] for r in result],axis=0),inner=np.min([r['inner'] for r in result],axis=0),
                supported=optics(g,case,None,PLANT,depth,extra=True)['supported'])
def run(lane,n):
    gate=read(HERE/'gate.json')
    for k,(sp,peers) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        dst=HERE/'diagnostics'/f"{sp['clip_id']}.json"
        if dst.exists():continue
        c=Case(DEV,sp,peers);g=scores(c);g8=scores(c,ms=8);g8.update(pr=g['pr'],rr=g['rr'])
        base=gate['profiles']['main']['baseline']['base']
        cols=[];caps=[];diff=[];plate=[]
        regular,st=c.run(base,None,0.,'correct',PLANT)
        correct,stp=c.run(base,'learned',1.,'correct',PLANT)
        late,_=c.run(base,'learned',1.,'late',PLANT);assert np.array_equal(regular,late)
        candidates={}
        for lbl in ('wrong1','wrong2'):
            candidates[lbl]=c.run(base,'learned',1.,lbl,PLANT)[0]
        cams={'fixed':None,'feedback':regular,'learned1':correct,**candidates,
              'ideal2_inf':get_oracle(c,g),'ideal3_inf':None}
        wr=future_rate(c,.020);cams['truth_rate_same_plant']=simulate_rate(c,wr,PLANT)[0]
        for dep in (.35,1.,3.,1e8):
            cc={**cams,'ideal2_center_depth':get_oracle(c,g,dep)}
            for lbl,a in cc.items():
                v=optics(g,c,a,PLANT,dep,ideal=lbl=='ideal3_inf',extra=True)
                plate+=packed(lbl,v,depth=dep)
            plate+=packed('fixed_GS8',optics(g8,c,None,PLANT,dep,extra=True),depth=dep)
            plate+=packed('burst4x5',burst(c,g,dep),depth=dep)
        for tag,p in SCENARIOS.items():
            for lbl,ff,weight in [('feedback',None,0.),('learned025','learned',.25),('learned1','learned',1.),('simple1','plain',1.)]:
                a,st=c.run(base,ff,weight,'correct',p);v=optics(g,c,a,p,1.,extra=True)
                cols+=packed(lbl,v,scenario=tag);caps.append(dict(label=lbl,scenario=tag,**limit_stats(c,a,st)))
        # Is the forecast itself correct about actual body angular velocity 20 ms ahead?
        for ph,lo,hi in [('validation_domain',-.030,.035),('four_frame_domain',0.,.135),('first_after',0.,.035),('later',.035,.135)]:
            use=(c.cut+.020>=c.audit['apply']+lo-1e-12)&(c.cut+.020<c.audit['apply']+hi-1e-12)
            for lbl,w in [('gyro',c.bases['gyro']),('sensor',c.bases[base]),('correct',c.bases[base]+c.diff['correct']['learned']),
                      ('wrong1',c.bases[base]+c.diff['wrong1']['learned']),('wrong2',c.bases[base]+c.diff['wrong2']['learned'])]:
                err=np.sqrt(np.mean((w[use]-wr[use])**2,axis=0));diff.append(dict(phase=ph,what=lbl,roll=err[0],pitch=err[1],yaw=err[2]))
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],surface=sp['surface'],branch=sp['branch'],audit=c.audit,physics=cols,caps=caps,plate=plate,pred=diff))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
