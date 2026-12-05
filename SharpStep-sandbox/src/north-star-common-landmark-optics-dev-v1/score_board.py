"""Project known first hits on each recorded camera and score the same physical points."""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from placement import H, R, BASE, PHYS, D, IDS, geometry, read, write

sys.path[:0] = [str(BASE), str(R.parent/'restoration'), str(R.parent)]
from measure import causalest, photo
from evaluate_feature_tracks import reference_tracks, follow_tracks

MODES = ['sharp']+[k+str(m) for k in ('raw','photon') for m in (2,8,10,20)]+['S','P']
cv2.setNumThreads(1)
CENTER = np.array([191.5,107.5])

def points(branch):
    depth=branch['depth'][0]
    mask=np.zeros(depth.shape,np.uint8)
    mask[9:-9,9:-9]=255
    mask[depth>1]=0
    found=cv2.goodFeaturesToTrack(branch['gray']['sharp'][0],96,.02,6,mask=mask)
    uv=found[:,0] if found is not None else np.empty((0,2))
    x,y=uv.round().astype(int).T
    z=depth[y,x]
    local=np.column_stack((np.ones(len(z)),(CENTER-uv)/276))*z[:,None]
    return uv, branch['pos'][0]+local@branch['rot'][0].T, branch['id'][0,y,x]

def reproject(b,world,first_ids):
    local=np.einsum('tnd,tdk->tnk',world[None]-b['pos'][:,None],b['rot'])
    z=local[:,:,0]
    uv=CENTER-276*local[:,:,1:]/np.maximum(.1,z[:,:,None])
    x,y=uv.round().astype(int).transpose(2,0,1)
    inside=(x>=8)&(x<376)&(y>=8)&(y<208)&(z>.1)
    idx=(np.arange(12)[:,None],y.clip(0,215),x.clip(0,383))
    visible=inside & (abs(b['depth'][idx]-z)<=.035+.03*z) & (b['id'][idx]==first_ids)
    return uv.astype('f4'),visible.all(axis=0)

def load_branch(spec,base):
    clip=spec['clip_id']
    _,centers,pos,rot,_=geometry(PHYS,spec)
    frames=causalest(PHYS/'physical'/clip,centers)[48:60]
    path=base/clip
    rgb={k:np.load(path/(k+'.npy'),mmap_mode='r') for k in MODES[:-2]}
    mid=rgb['sharp']; msel={}
    gray={k:[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in v] for k,v in rgb.items()}
    for k,im in rgb.items():
        msel[k]=[]
        for x,z in zip(im,mid):
            sq=(x.astype('f4')-z)**2
            msel[k].append([sq.mean(dtype='f8'),sq[8:-8,8:-8].mean(dtype='f8')])
    for k in ('S','P'):
        choices=['photon'+str(fr['ms_'+k]) for fr in frames]
        gray[k]=[gray[a][i] for i,a in enumerate(choices)]
        msel[k]=[msel[a][i] for i,a in enumerate(choices)]
    hits=read(path/'hits.json')
    masks=np.load(path/'id.npy')
    if any((m==7).sum()!=h['center_board_pixels'] for m,h in zip(masks,hits)):raise ValueError(clip)
    return dict(pos=pos[IDS],rot=rot[IDS],depth=np.load(path/'depth.npy'),id=masks,gray=gray,hits=hits,
        photo={k:photo(np.array(v)) for k,v in msel.items()},frames=frames)

def calibrated(gray,truth):
    if truth.shape[1]==0:return np.zeros(0,dtype=bool)
    return follow_tracks(gray['sharp'],truth,2.)[0][-1]

def track_metric(seq,truth,sel):
    n=int(np.sum(sel))
    if n==0:return dict(eligible=0,retained=0,retention=None,epe=None)
    alive,err=follow_tracks(seq,truth,2.)
    e=np.clip(np.nan_to_num(err[-1,sel]/2,nan=2),0,2)
    return dict(eligible=n,retained=int(alive[-1,sel].sum()),retention=float(alive[-1,sel].mean()),
                epe=float(e.mean(dtype='f8')))

def family_score(family,inputs):
    clips={s['branch']:s for s in D['clips'] if s['family']==family}
    b={k:load_branch(spec,inputs) for k,spec in clips.items()}
    for other in b.values():
        for kind in ['pos','rot','depth','id']:
            np.testing.assert_array_equal(other[kind][0],b['keep'][kind][0])
        np.testing.assert_array_equal(other['gray']['sharp'][0],b['keep']['gray']['sharp'][0])
    uv,world,ids=points(b['keep'])
    vis={};qualified={};truth={}
    for branch,data in b.items():
        truth[branch],vis[branch]=reproject(data,world,ids)
        q=np.zeros(len(world),bool)
        q[vis[branch]]=calibrated(data['gray'],truth[branch][:,vis[branch]])
        qualified[branch]=q
    shared=np.logical_and.reduce(list(qualified.values()))
    board=shared & (ids==7)
    rows={}
    for name,v in b.items():
        own,num_found,_=reference_tracks(v['gray']['sharp'][0],v['depth'],v['pos'],v['rot'],max_depth=1.)
        good=calibrated(v['gray'],own)
        visible=vis[name]
        tv=truth[name][:,visible]
        groups=dict(own=(own,good),common=(tv,shared[visible]),board=(tv,board[visible]))
        stats={g:{m:track_metric(v['gray'][m],tr,sel) for m in MODES} for g,(tr,sel) in groups.items()}
        assert int(num_found)==len(world)
        hits=v['hits']; total=sum(t['center_board_pixels'] for t in hits); ds=sum(t['center_denominator'] for t in hits)
        rays={}
        for m in ['2','8','10','20']:
            sm=[t['shutters'][m] for t in hits]
            t=sum(x['total'] for x in sm);d=sum(x['all_rays'] for x in sm)
            rays[m]=dict(hit=t,total=d,fraction=t/d)
        rows[name]=dict(clip=clips[name]['clip_id'],surface=clips[name]['surface'],ordinary_detected=int(num_found),
            ordinary_visible=own.shape[1],ordinary_eligible=int(good.sum()),same_id_visible=int(visible.sum()),
            same_id_sharp_eligible=int(qualified[name].sum()),photo=v['photo'],groups=stats,
            exposure_S=[x['ms_S'] for x in v['frames']],exposure_P=[x['ms_P'] for x in v['frames']],
            rays=dict(center=dict(hit=total,total=ds,fraction=total/ds,per_frame=[x['center_board_pixels'] for x in hits]),shutters=rays))
    def rec(i):
        return dict(id=int(i),pixel_keep=uv[i].tolist(),xyz_m=world[i].tolist(),surface_id=int(ids[i]))
    return dict(family=family,detected=len(world),visible_in_all=int(np.logical_and.reduce(list(vis.values())).sum()),
            common_count=int(shared.sum()),board_count=int(board.sum()),points=[rec(i) for i in np.where(shared)[0]],routes=rows)

def aggregate(fams):
    def mean(v):
        a=[x for x in v if x is not None]
        return float(np.mean(a)) if a else None
    def famavg(fn):return mean([mean([fn(r) for r in fam['routes'].values()]) for fam in fams.values()])
    def one(group,m):
        return {**{k:famavg(lambda r:r['groups'][group][m][k]) for k in ('epe','retention')},
          **{k:famavg(lambda r:r['photo'][m][k]) for k in ('full','crop8','pooled_full','pooled_crop8')},
          'eligible_route_points':sum(r['groups'][group][m]['eligible'] for f in fams.values() for r in f['routes'].values()),
          'retained_route_points':sum(r['groups'][group][m]['retained'] for f in fams.values() for r in f['routes'].values())}
    return {g:{m:one(g,m) for m in MODES} for g in ('own','common','board')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    fams={k:family_score(k,a.images) for k in sorted({s['family'] for s in D['clips']})}
    write(a.out,dict(families=fams,metrics=aggregate(fams)))
