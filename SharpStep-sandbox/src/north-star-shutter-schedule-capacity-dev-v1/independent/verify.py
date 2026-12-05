"""Verify every peak<=8 ms schedule directly from replayed full-size RGB."""
from itertools import product
from pathlib import Path
import os,sys,time,json,hashlib
import cv2,numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
D=Path(__file__).resolve().parent;P=D.parent;R=P.parent
B=R/'north-star-common-landmark-optics-dev-v1';G=R/'north-star-common-landmark-depth-map-dev-v1';PHY=R/'north-star-fast-turn-preview-physics-dev-v1'
sys.path[:0]=[str(R/'north-star-common-landmark-command-only-dev-v1')]
from assess import establish,follow_tracks,cvgray
def rd(p):return json.loads(p.read_text())
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def rank(x):return (x[0],-x[1],-x[2],-x[3])
def metric(v):return [v['epe'],v['retention']]
def verify(matrix,schedules,byid,names,refs):
    values=np.empty((9,len(schedules),5),'f8');bases={}
    banks={};top=rd(B/'results.json')['families'];maxerr=0
    for ix,name in enumerate(names):
        fam,branch=name.rsplit('-',1);entry=top[fam];prev=entry['routes'][branch];source=B/'repeat/images'/name
        with np.load(PHY/'physical'/name/'shutter-poses.npz') as p:pos=p['center_position'][48:60];quat=p['center_orientation'][48:60]
        photos={d:np.load(source/f'photon{d}.npy',mmap_mode='r') for d in (2,8)}
        raw={d:np.load(source/f'raw{d}.npy',mmap_mode='r') for d in (2,8)}
        sh=np.load(source/'sharp.npy',mmap_mode='r');dep=np.load(source/'depth.npy',mmap_mode='r');ids=np.load(source/'id.npy',mmap_mode='r')
        truth,sel,tags=establish(sh,dep,ids,pos,quat,entry['points']);nn=int(sel.sum())
        def rates(arr):
            err=np.square(arr.astype('f4')-sh)
            return np.column_stack([10*np.log10(255**2/bank.mean(axis=(1,2,3),dtype=np.float64)) for bank in (err,err[:,8:-8,8:-8])])
        rates2={d:rates(arr) for d,arr in photos.items()}
        gray={d:cvgray(rgb) for d,rgb in photos.items()}
        def track(seq,ph):
            alive,err=follow_tracks(seq,truth,2.0)
            epe=np.clip(np.nan_to_num(err[-1,sel]*.5,nan=2),0.,2.).mean(dtype='f8');count=int(alive[-1,sel].sum())
            return np.array([epe,count/nn,*ph,count])
        for j,seq in enumerate(schedules):
            v=track([gray[d][k] for k,d in enumerate(seq)],np.stack([rates2[d][k] for k,d in enumerate(seq)]).mean(0));values[ix,j]=v
            maxerr=max(maxerr,float(np.abs(v-matrix[ix,byid[seq]]).max()))
        b0={}
        for d in (2,8):
            b0['photon'+str(d)]=values[ix,schedules.index((d,)*12),:4]
            b0['raw'+str(d)]=track(cvgray(raw[d]),rates(raw[d]).mean(0))[:4]
        seq=prev['exposure_S'];assert max(seq)<=8
        b0['S']=track([gray[d][k] for k,d in enumerate(seq)],np.stack([rates2[d][k] for k,d in enumerate(seq)]).mean(0))[:4]
        gr=rd(G/'scores'/(name+'.json'))['metrics']['full']
        for tag in ('H8_far','H8_near'):
            p=gr[tag];b0[tag]=np.array(metric(p['all'])+[p['full'],p['crop8']])
        for k in b0:
            if k.startswith('H'):continue
            v=prev['groups']['common'][k];ph=prev['photo'][k]
            np.testing.assert_allclose(b0[k],metric(v)+[ph['full'],ph['crop8']],atol=1e-9,rtol=0)
        for k,v in b0.items():bases.setdefault(k,[]).append(v)
        banks[name]=photos
    assert maxerr<1e-9
    return values,{k:np.stack(v) for k,v in bases.items()},maxerr,banks
def choose(table,names,seqs,eligible,guards,banks):
    # Shape route × candidate × [epe,ret,full,crop]. No aggregation of exposure allowance across routes.
    cube=table[:,eligible,:4];guards=np.asarray(guards)
    def payload(ids):
        o=cube[np.arange(len(cube)),ids];avg=o.mean(0)
        assert np.all(avg[1:]>=guards-1e-8)
        cs=[int(eligible[ix]) for ix in ids];hashes=[];schedule=[]
        for name,d in zip(names,cs):
            s=seqs[d];schedule.append(list(s))
            assert max(s)<=8 and sum(s)<=96
            rgb=np.stack([banks[name][ms][j] for j,ms in enumerate(s)]);hashes.append(sha(rgb))
        return dict(rows=cs,schedule=schedule,by_route=o.tolist(),mean=avg.tolist(),rgb_sha=hashes)
    m=cube.mean(0);valid=np.flatnonzero((m[:,1:]>=guards-1e-12).all(1));common=None
    if len(valid):
        i=min(valid,key=lambda j:(*rank(m[j]),j));common=payload([i]*len(cube))
    # Keep all registered states; independently eliminate provably dominated options per physical route.
    nrows=[[] for _ in names]
    for ri,row in enumerate(cube):
        trans=row*np.array([-1,1,1,1]);keep=[]
        for j,v in enumerate(trans):
            dom=((trans>=v).all(1)&(trans>v).any(1)).any()
            if not dom:keep.append(j)
        nrows[ri]=keep
    opts=[(i,j) for i,js in enumerate(nrows) for j in js];n=len(opts);upper=np.ones(n);integrality=np.ones(n)
    mat=np.zeros((len(cube)+3,n))
    for idx,(route,k) in enumerate(opts):
        mat[route,idx]=1.;mat[len(cube):,idx]=cube[route,k,1:]/len(cube)
    lower=np.r_[np.ones(len(cube)),guards];ub=np.r_[np.ones(len(cube)),np.ones(3)*np.inf]
    obj=np.array([cube[i,j,0]/len(cube) for i,j in opts]);ans=milp(obj,integrality=integrality,bounds=Bounds(np.zeros(n),upper),constraints=LinearConstraint(csr_matrix(mat),lower,ub),options={'mip_rel_gap':0.0})
    if ans.status==2:sol=None
    else:
        assert ans.status==0 and abs(ans.fun-ans.mip_dual_bound)<1e-7,ans.message
        ids=[-1]*len(cube)
        for val,(i,j) in zip(ans.x,opts):
            if val>.5:assert ids[i]==-1;ids[i]=j
        assert min(ids)>=0;sol=payload(ids)
        assert abs(sol['mean'][0]-ans.fun)<1e-8
    return dict(common=common,eligible_common=len(valid),personal=sol,milp_status=int(ans.status),certified_bound=float(ans.mip_dual_bound) if ans.status==0 else None,eligible_schedules=len(eligible))
def main():
    cv2.setNumThreads(1);os.sched_setaffinity(0,{23})
    design=rd(PHY/'design.json');names=[v['clip_id'] for v in design['clips']]
    assert len(names)==9 and all(sum(n.startswith(f) for n in names)==3 for f in {n[:7] for n in names})
    listing=[tuple(s) for s in rd(P/'schedules.json')];byid={s:j for j,s in enumerate(listing)}
    seqs=[s for s in product((2,8),repeat=12) if sum(a!=b for a,b in zip(s,s[1:]))<=2]
    assert len(seqs)==134 and list(sorted(seqs))==sorted(s for s in listing if max(s)<=8)
    matr=np.stack([np.load(P/'scores'/(n+'.npy')) for n in names]);vals,refs,diff,banks=verify(matr,seqs,byid,names,None)
    macro={k:v.mean(0) for k,v in refs.items()};strong=min(refs,key=lambda k:(*rank(macro[k]),k));ind=[min(refs,key=lambda k:(*rank(refs[k][i]),k)) for i in range(9)]
    refmacro=macro[strong];personalbase=np.array([refs[k][i] for i,k in enumerate(ind)]).mean(0)
    out={};guardmargin=np.array([.03,.10,.10])
    for ch in (1,2):
        elig=np.array([j for j,s in enumerate(seqs) if sum(a!=b for a,b in zip(s,s[1:]))<=ch])
        for label,g in [('primary',refmacro[1:]),('joint',np.max([macro[k][1:] for k in (strong,'photon8','S')],axis=0)),('oracle_comparator',personalbase[1:])]:
            res=choose(vals,names,seqs,elig,g-guardmargin,banks);res['guard_threshold']=(g-guardmargin).tolist()
            for mode in ('common','personal'):
                if res[mode] is None:continue
                base=personalbase if label=='oracle_comparator' else refmacro
                diff4=(np.array(res[mode]['mean'])-base)*np.array([-1,1,1,1]);res[mode]['gains']=diff4.tolist();res[mode]['passes']=bool(diff4[0]>=.020 and np.all(diff4[1:]>=-guardmargin-1e-8))
            out[f'{ch}_{label}']=res
    meta=dict(routes=names,columns=['epe','retention','full','crop8'],max_abs_matrix_difference=diff,eligible_A=int(sum(sum(x!=y for x,y in zip(s,s[1:]))<=1 for s in seqs)),eligible_B=len(seqs),route_schedule_checks=vals.shape[1]*9,peak=8,max_frame_white_electrons=1000,window_budget_ms=96,max_total_white_electrons=12000,guard_margin=guardmargin.tolist(),baselines={k:{'mean':v.tolist(),'rows':refs[k].tolist()} for k,v in macro.items()},strongest=strong,per_branch_oracle_reference=ind,oracle_reference_mean=personalbase.tolist(),results=out)
    dump(D/'results.json',meta)
if __name__=='__main__':main()
