"""Independent review. Inputs available for each ID before release are explicitly projected out."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;CMD=HERE.parent/'command-to-landmark'
sys.path.insert(0,str(CMD))
from response import capture
B=('keep','zero','reverse');F=276.;MID=np.array([191.5,107.5]);GEOM=(20,30,40,55,70,90,120)
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def stats(x):
    a=np.asarray(x);rng=np.random.default_rng(932410);v=a[rng.integers(len(a),size=(20000,len(a)))].mean(axis=1)
    return dict(mean=float(a.mean()),ci=np.quantile(v,[.025,.975]).tolist(),positive=int((a>1e-9).sum()),n=len(a))
def jobs(phase):
    if phase!='fresh':return list(capture.jobs(phase))
    src=CMD/'independent';design=read(src/'design.json');g=defaultdict(dict)
    for s in design['clips']:
        assert (src/'physical'/s['clip_id']/'finished.txt').exists()
        g[s['family']][s['branch']]=s
    assert len(g)==36 and len(list((CMD/'data/fresh').glob('*.npz')))==36 and (src/'repeat'/design['repeat']/'finished.txt').exists()
    return [(phase,src,f,s) for f,s in g.items()]
def jac(points):
    # Pixel flow per +FLU angular displacement (roll,pitch,yaw), pinhole.
    a=(points[:,0]-MID[0])/F;b=(points[:,1]-MID[1])/F
    return F*np.stack((np.stack([b,-a*b,1+a*a],axis=1),np.stack([-a,-1-b*b,a*b],axis=1)),axis=1)
def ray(x):return np.column_stack([np.ones(len(x)),(MID-x)/F])
def project(v):return MID-F*v[:,1:]/v[:,:1]
def data(phase):
    groups={};summ=[];path=CMD/'data'/phase
    for _,src,f,spec in jobs(phase):
        family=[];first=None
        with np.load(path/(f+'.npz')) as z:
            for branch in B:
                k=spec[branch];folder=src/'physical'/k['clip_id'];ev=read(folder/'wire.json')['events']
                events={e['kind']:e for e in ev};msg=events['observer']['packet'];apply=msg['apply_sim_s'];cut=round(apply-.02,6)
                assert len({e['sha256'] for e in ev})==1 and all(hashlib.sha256(bytes.fromhex(e['hex'])).hexdigest()==e['sha256'] for e in ev)
                assert events['observer']['sim_s']<=cut and msg['issued_sim_s']<=events['observer']['sim_s']
                prefix=f'{branch}_-20_55_';x=z[prefix+'x'];uv=z[prefix+'xy'];latest=float(z[prefix+'latest_source'])
                base=z[prefix+'base'];active=float(z[prefix+'actual_yaw']);u=msg['yaw_rad_s'];now=latest
                with np.load(folder/'physics/trajectory.npz') as q:
                    t=q['time_s'];v=q['imu'][0];pos=q['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(q['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
                    avail=q['body_command_available_s'];current=q['body_command_m_s_rad_s'][0,:,2];issue=q['body_command_issued_s'];use=q['body_command_policy_use_s']
                    a=np.searchsorted(avail,cut+1e-9,'right')-1;at=np.argmin(np.abs(use-apply));ic=np.searchsorted(t,cut+1e-9,'right')-1
                    assert abs(active-current[a])<1e-6 and abs(current[at]-u)<1e-6 and abs(issue[at]-apply)<1e-7
                    ia=np.searchsorted(t[::4]+.020,cut+1e-9,'right')-1;ib=np.searchsorted(t[::2]+.005,cut+1e-9,'right')-1
                    np.testing.assert_allclose(x[0,11:17],v[ic]);np.testing.assert_allclose(x[0,23:47],q['joints'][0,::4][ia]);np.testing.assert_allclose(x[0,47:51],np.clip(q['contacts_n'][0,::2][ib],0,200))
                    assert avail[a]<=cut+1e-9 and latest+.012<=cut+1e-9 and events['motor']['sim_s']<=apply
                def xyz(time):return np.array([np.interp(time,t,o) for o in pos.T])
                anchor=apply-.15;cam=capture.render.Renderer.from_pose(xyz(anchor),rot(anchor).as_matrix(),k['scene_seed'],True);cam.call=capture.fast_sharp()
                cam.paint(xyz(now),rot(now).as_matrix());xi,yi=np.rint(uv).astype(int).T;depth=cam.depth[yi,xi].copy()
                world=xyz(now)+rot(now).apply(ray(uv)*depth[:,None]);goals={};valid={}
                for ms in GEOM:
                    future=round(cut+ms/1000,6);rl=rot(future)
                    local=rl.inv().apply(world-xyz(future));goal=project(local);cam.paint(xyz(future),rl.as_matrix())
                    ii,jj=np.rint(goal).astype(int).T;sample=cam.depth[jj.clip(0,215),ii.clip(0,383)]
                    ok=(local[:,0]>.02)&(goal[:,0]>=1)&(goal[:,0]<382)&(goal[:,1]>=1)&(goal[:,1]<214)&(np.abs(sample-local[:,0])<np.maximum(.025,.03*local[:,0]))
                    if ms in (20,55):
                        label=f'{branch}_-20_{ms}_'
                        np.testing.assert_allclose(goal,z[label+'goal'],atol=3e-6,rtol=0);np.testing.assert_array_equal(ok,z[label+'valid'])
                    goals[ms]=goal;valid[ms]=ok
                point_turn=(rot(apply).inv()*rot(round(cut+.055,6))).as_rotvec()
                ref=dict(x=x,uv=uv,base=base,goals=goals,valid=valid,u=u,active=active,plan=z[prefix+'plan'],wrong=z[prefix+'wrong'],turn=point_turn,
                         gyro_ref=(t[:ic+1],v[:ic+1]))
                if first:
                    for name in ('x','uv','base'):np.testing.assert_array_equal(first[name],ref[name])
                    for a,b in zip(first['gyro_ref'],ref['gyro_ref']):np.testing.assert_array_equal(a,b)
                    np.testing.assert_array_equal(first['goals'][20],goals[20])
                else:first=ref
                ref.pop('gyro_ref',None) if branch!='keep' else None
                family.append(ref)
                summ.append(dict(family=f,branch=branch,packet_yaw=u,active_yaw=active,receipt_lead_ms=(cut-events['observer']['sim_s'])*1000,frame_age_ms=(cut-now)*1000,
                    image_ready_margin_ms=(cut-now-.012)*1000,gyro_age_ms=(cut-t[ic])*1000,body_issue_policy_max_ms=float(np.max(np.abs(issue-use))*1000),world_projection_verified=True))
        groups[f]=family
    return groups,summ
def image_features(r):
    x=r['x'];return np.column_stack((x[:,:8],x[:,10],np.full(len(x),r['active']),x[:,:2]*r['active']))
def image_fit(ds):
    f=[];y=[];wt=[]
    for fam,r in ds.items():
        for b in r:
            mask=b['valid'][55];f.append(image_features(b)[mask]);y.append((b['goals'][55]-b['base'][1])[mask]);wt.extend([1./(3*len(ds)*mask.sum())]*mask.sum())
    x=np.concatenate(f);y=np.concatenate(y);w=np.array(wt);mu=np.average(x,0,weights=w);sigma=np.maximum(.001,np.sqrt(np.average((x-mu)**2,0,weights=w)))
    X=np.clip((x-mu)/sigma,-8,8);ym=np.average(y,0,weights=w);a=np.linalg.solve((X.T*w)@X+.05*np.eye(X.shape[1]),(X.T*w)@(y-ym))
    return [mu,sigma,ym,a]
def fit_phys(ds,ms):
    A=[];Y=[]
    for group in ds.values():
        ok=np.logical_and.reduce([r['valid'][ms] for r in group]);J=jac(group[0]['uv'][ok])
        goal=np.stack([r['goals'][ms][ok] for r in group]);gm=goal.mean(axis=0)
        for r,z in zip(group,goal):
            A.append((J*r['u']).reshape(-1,3)/np.sqrt(ok.sum()));Y.append((z-gm).ravel()/np.sqrt(ok.sum()))
    a=np.concatenate(A);y=np.concatenate(Y)
    return np.linalg.lstsq(a,y,rcond=None)[0],np.linalg.lstsq(a[:,2:3],y,rcond=None)[0][0]
def calc(ds,dev,phase):
    base=read(CMD/'selection.json')['-20_55'];w={k:np.asarray(v) for k,v in base['model'].items()};response=read(CMD/'conditional-weights.json')['-20_55']
    per={};sens={};prior={};family_coverage={};angle=[];horiz={};weights=[]
    for nm,group in ds.items():
        train={k:v for k,v in dev.items() if phase!='dev' or k!=nm}
        iv=image_fit(train);co,one=fit_phys(train,55);weights.append(co.tolist())
        common=np.logical_and.reduce([r['valid'][55] for r in group]);family_coverage[nm]=[len(common),int(common.sum()),[int(r['valid'][55].sum()) for r in group]]
        angle.append(float((group[0]['turn'][2]-group[2]['turn'][2])*np.sign(group[0]['u'])))
        allmethods=[];allmasks=[]
        for i,r in enumerate(group):
            x=r['x'];act=r['active'];u=r['u'];J=jac(r['uv']);hold,vis,gyro,cur=r['base']
            ridge=cur+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w']
            rs=np.column_stack((np.ones(len(x)),(x[:,:2]-MID)/100.,x[:,11:23],x[:,23:47],x[:,47:51]/100.))
            learn=lambda d:np.clip(rs*d/response['scale'],-8,8)@np.array(response['coef'])
            a=vis+iv[2]+np.clip((image_features(r)-iv[0])/iv[1],-8,8)@iv[3]
            delta=J@co;goal=r['goals'][55]
            cs=dict(hold=hold,visual=vis,gyro_visual=gyro,current=cur,ridge=ridge,learned=ridge+learn(u),learned_wrong=ridge+learn(group[(i+1)%3]['u']),
                    image_active=a,image_packet=a+delta*u,three_ridge=ridge+delta*u,one_ridge=ridge+J[:,:,2]*one*u,opposite=ridge-delta*u)
            cs['paper_centered']=ridge+r['plan']-np.mean([v['plan'] for v in group],axis=0)
            allmethods.append({k:np.linalg.norm(v-goal,axis=1)*.5 for k,v in cs.items()});allmasks.append(r['valid'][55])
        def errors(use_common):
            return {m:np.mean([[e[m][common if use_common else mask].mean(),np.quantile(e[m][common if use_common else mask],.95)] for e,mask in zip(allmethods,allmasks)],axis=0).tolist() for m in allmethods[0]}
        per[nm]=errors(False);sens[nm]=errors(True)
        u=np.array([r['u'] for r in group]);J=jac(group[0]['uv']);prior[nm]={}
        for pp in ([1/3]*3,[.8,.1,.1],[.2,.4,.4]):
            mu=u@pp;er=[]
            for dose,r in zip(u,group):
                x=r['x'];ridge=r['base'][-1]+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w'];target=r['goals'][55];D=J@co
                vec=lambda pred:np.linalg.norm(pred-target,axis=1)[common].mean()*.5
                er.append([vec(ridge),vec(ridge+D*mu),vec(ridge+D*dose)])
            prior[nm][str(pp)]=np.average(er,axis=0,weights=pp).tolist()
        horiz[nm]={}
        for h in GEOM:
            c,_=fit_phys(train,h);m=np.logical_and.reduce([v['valid'][h] for v in group]);y=np.stack([v['goals'][h][m] for v in group]);dy=y-y.mean(axis=0)
            jp=jac(group[0]['uv'][m]);pred=np.array([(jp@c)*r['u'] for r in group])
            mag=np.linalg.norm(dy,axis=2).mean()*.5;rem=np.linalg.norm(dy-pred,axis=2).mean()*.5
            horiz[nm][h]=[float(mag),float(rem)]
    def fields(v):
        stats_abs={m:stats([row[m][0] for row in v.values()]) for m in next(iter(v.values()))}
        contrasts={a+'_vs_'+b:stats([row[b][0]-row[a][0] for row in v.values()]) for a,b in [('learned','ridge'),('learned','learned_wrong'),('learned','gyro_visual'),('learned','three_ridge'),('learned','one_ridge'),('three_ridge','ridge'),('one_ridge','ridge'),('three_ridge','opposite'),('image_packet','image_active'),('image_packet','learned'),('learned','paper_centered')]}
        return dict(absolute=stats_abs,contrasts=contrasts,p95={m:float(np.mean([row[m][1] for row in v.values()])) for m in stats_abs})
    return dict(published=fields(per),common=fields(sens),families=per,common_families=sens,coverage=family_coverage,
         signed_turn_yaw_rad=stats(angle),three_axis=np.mean(weights,axis=0).tolist(),
         horizons={h:{'effect':stats([r[h][0] for r in horiz.values()]),'unexplained':stats([r[h][1] for r in horiz.values()])} for h in GEOM},
         priors={p:{'fixed_prior_gain':stats([r[p][0]-r[p][2] for r in prior.values()]),'adapted_prior_gain':stats([r[p][1]-r[p][2] for r in prior.values()])} for p in next(iter(prior.values()))})
if __name__=='__main__':
    phase=sys.argv[1]
    dev,sc=data('dev')
    ds,rows=(dev,sc) if phase=='dev' else data(phase)
    res=calc(ds,dev,phase)
    save(HERE/(phase+'-audit.json'),dict(clocks=rows,**res))
    print(phase,res['published']['contrasts'],res['horizons'])
