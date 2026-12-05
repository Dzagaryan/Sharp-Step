"""Independent confirmation of positive selections published in the registered <=96 ms family."""
from pathlib import Path
from itertools import product
import os,numpy as np,cv2
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,block_diag
from verify import D,P,B,G,PHY,rd,dump,establish,cvgray,follow_tracks,sha
def main():
    os.sched_setaffinity(0,{25});cv2.setNumThreads(1);primary=rd(P/'results.json');base=rd(D/'results.json');names=base['routes'];ref=base['strongest'];assert ref=='raw8'
    s=np.array(rd(P/'schedules.json'));sel=(s.sum(1)<=96)&(s.max(1)<=20)
    mat=np.stack([np.load(P/'scores'/(n+'.npy')) for n in names]);totals=mat.mean(0)
    valid=np.flatnonzero(sel);assert np.all(s[valid].max(1)<=20)
    choices={};source=rd(B/'results.json')['families'];ms=(2,8,10,20)
    for mode in ('fixed_reference','photo_guard'):
        b=base['baselines'];goal=np.array(b[ref]['mean'])
        if mode=='photo_guard':guard=np.max([b[c]['mean'][1:] for c in (ref,'photon8','S')],axis=0)-[.03,.1,.1]
        else:guard=goal[1:]-[.03,.1,.1]
        pp=primary['capacity']['dose96']['tests']['two']['mean_comparisons'][mode]
        eligible=np.flatnonzero(sel&np.all(totals[:,1:4]>=guard-1e-10,axis=1));common=None
        if len(eligible):
            ix=int(eligible[np.argmin(totals[eligible,0])]);assert ix==pp['shared']['indices'][0]
            common=[ix]*9
        else:assert pp['shared'] is None
        pmap=dict(zip(primary['route_order'],pp['oracle']['solution']['indices']));personal=[pmap[n] for n in names];assert np.all(sel[personal])
        # This cross-check uses all non-dominated feasible rows and solves macro optical guards independently.
        rows=[]
        for i,cube in enumerate(mat[:,valid,:4]):
            v=cube*np.array([-1,1,1,1]);keep=[]
            for k,u in enumerate(v):
                if not np.any(np.all(v>=u,axis=1)&np.any(v>u,axis=1)):keep.append(k)
            rows.extend((i,valid[k]) for k in keep)
        A=np.zeros((12,len(rows)));obj=np.zeros(len(rows))
        for j,(i,k) in enumerate(rows):A[i,j]=1.;A[9:,j]=mat[i,k,1:4]/9;obj[j]=mat[i,k,0]/9
        m=milp(obj,integrality=np.ones(len(rows)),bounds=Bounds(np.zeros(len(rows)),np.ones(len(rows))),constraints=LinearConstraint(csr_matrix(A),np.r_[np.ones(9),guard],np.r_[np.ones(9),np.full(3,np.inf)]),options={'mip_rel_gap':0})
        assert m.success and abs(m.fun-m.mip_dual_bound)<1e-8
        val=mat[np.arange(9),personal,:4].mean(0);assert abs(m.fun-val[0])<1e-7 and np.all(val[1:]>=guard-1e-10)
        choices[mode]=dict(guard=guard.tolist(),common_ids=common,oracle_ids=personal,oracle_certified_min_epe=float(m.mip_dual_bound),admissible_common=len(eligible),passing_common=int(sum(goal[0]-totals[k,0]>=.020 for k in eligible)))
    outcomes={}
    for m,c in choices.items():
        for kind in ['common_ids','oracle_ids']:
            chosen=c[kind]
            if chosen is None:continue
            key=m+'_'+kind;rows={};final=[];clock=[]
            for i,n in enumerate(names):
                fam,branch=n.rsplit('-',1);bank=B/'repeat/images'/n;points=source[fam]['points'];ss=s[chosen[i]];assert ss.sum()<=96
                srcs={d:np.load(bank/f'photon{d}.npy',mmap_mode='r') for d in ms};img=np.stack([srcs[d][k] for k,d in enumerate(ss)]);sh=np.load(bank/'sharp.npy');dep=np.load(bank/'depth.npy');ids=np.load(bank/'id.npy')
                with np.load(PHY/'physical'/n/'shutter-poses.npz') as zz:tr,mask,tags=establish(sh,dep,ids,zz['center_position'][48:60],zz['center_orientation'][48:60],points)
                live,err=follow_tracks(cvgray(img),tr,2.);sq=np.square(img.astype('f4')-sh)
                vals=[float(np.clip(np.nan_to_num(err[-1,mask]*.5,nan=2.),0.,2.).mean(dtype='f8')),float(live[-1,mask].mean())]
                for a in (sq,sq[:,8:-8,8:-8]):vals.append(float(np.mean(10*np.log10(255**2/a.mean(axis=(1,2,3),dtype='f8')))))
                np.testing.assert_allclose(vals,mat[i,chosen[i],:4],atol=1e-9,rtol=0)
                # A causal caller can reserve the minimum duration for every remaining exposure before choosing.
                remaining=96;spent=0
                for j,d in enumerate(ss):
                    assert d+2*(11-j)<=remaining
                    remaining-=d;spent+=d
                assert spent==ss.sum() and remaining>=0
                rows[n]=dict(id=chosen[i],schedule=ss.tolist(),sum=int(ss.sum()),peak=int(ss.max()),rgb_sha256=sha(img),values=vals);final.append(vals);clock.append((int(ss.sum()),int(ss.max())))
            avg=np.mean(final,0);g=(avg-np.array(base['baselines']['raw8']['mean']))*[-1,1,1,1]
            gains_by_family={}
            for j in range(3):
                ix=slice(3*j,3*j+3)
                gains_by_family[names[3*j][:7]]=float((np.array(base['baselines']['raw8']['rows'])[ix,0]-np.array(final)[ix,0]).mean())
            outcomes[key]=dict(rows=rows,avg=avg.tolist(),gain=g.tolist(),gains_by_family=gains_by_family)
    dump(D/'witness.json',dict(comparisons=choices,outcomes=outcomes,cap='dose96'))
if __name__=='__main__':main()
