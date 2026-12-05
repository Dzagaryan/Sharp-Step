"""Natural ray hits and an optional geometric calibration, before scoring any candidate."""
from pathlib import Path
import sys,argparse,os
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
H=Path(__file__).resolve().parent;R=H.parent
B=R/'north-star-common-landmark-optics-dev-v1';N=R/'north-star-fast-turn-preview-optics-dev-v1';P=R/'north-star-preview-shape-confirm-v1'
sys.path[:0]=[str(B),str(N),str(N/'sibling-points')]
import placement
from imaging import geometry,render,fast_sharp,read,write
from common_frustum import intersect
from score_board import points,reproject,calibrated,reference_tracks
D=read(P/'design.json')
def rect(spec,save):
    _,_,pos,rot,v=geometry(P,spec);v.call=fast_sharp()
    first=spec['first_frame'];path=save/'images'/spec['clip_id'];path.mkdir(exist_ok=True,parents=True)
    g=[];z=[];ids=[]
    for f in range(first,first+12):
        v.paint(pos[f],rot[f]);g.append(render.to_uint8(v.linear.astype('f8')));z.append(v.depth.copy());ids.append(v.ids.copy())
    np.save(path/'sharp.npy',g);np.save(path/'id.npy',ids);np.save(path/'depth-window.npy',z)
    # An absolute frame-indexed view for the unchanged placement algorithm. Outside the 12
    # designated centers no depth has been measured here; the availability mask is explicit.
    sparse=np.lib.format.open_memmap(path/'depth.npy',mode='w+',dtype='f4',shape=(150,216,384));sparse[first:first+12]=z;sparse.flush()
    np.save(path/'frame_ids.npy',np.arange(first,first+12))
def load(spec,source):
    f=spec['first_frame'];name=spec['clip_id'];p=source/'images'/name
    _,_,pos,rot,_=geometry(P,spec)
    sharp=np.load(p/'sharp.npy',mmap_mode='r');depth=np.load(p/'depth-window.npy',mmap_mode='r');ids=np.load(p/'id.npy',mmap_mode='r')
    return dict(pos=pos[f:f+12],rot=rot[f:f+12],depth=depth,id=ids,gray={'sharp':[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in sharp]})
def support(famil,source):
    cases={s['branch']:s for s in D['clips'] if s['family']==famil}
    bank={b:load(s,source) for b,s in cases.items()};k=bank['keep']
    for other in bank.values():
        for v in ('pos','rot','depth','id'):np.testing.assert_array_equal(k[v][0],other[v][0])
        np.testing.assert_array_equal(k['gray']['sharp'][0],other['gray']['sharp'][0])
    uv,world,ids=points(k); masks=[];own={}
    for b,v in bank.items():
        tr,vis=reproject(v,world,ids);mask=np.zeros(len(world),bool)
        mask[vis]=calibrated(v['gray'],tr[:,vis]);masks.append(mask)
        t,d,z=reference_tracks(v['gray']['sharp'][0],v['depth'],v['pos'],v['rot'],max_depth=1.)
        own[b]=dict(detected=int(d),visible=len(z),eligible=int(calibrated(v['gray'],t).sum()),eligible_ids_same_surface=int(mask.sum()))
    common=np.logical_and.reduce(masks);idx=np.where(common)[0]
    return dict(family=famil,common=len(idx),own=own,points=[dict(id=int(i),xyz=world[i].tolist(),surface_id=int(ids[i])) for i in idx])
def jobs(args):
    spec,cpu,dest=args;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);rect(spec,dest);return spec['clip_id']
def collect(source):
    return {f['family']:support(f['family'],source) for f in D['families']}
def place(source):
    placements={};cones={}
    for fam in D['families']:
        family=fam['family'];ss=[s for s in D['clips'] if s['family']==family];paths=[]
        f=fam['first'];ids=np.arange(f,f+12)
        for s in ss:
            _,_,p,r,_=geometry(P,s);paths.append((p[ids],r[ids]))
        cone=intersect(paths,True);cones[family]=dict(near_at_every_center=cone)
        if not cone['feasible']:
            placements[family]=dict(chosen=None,reason='empty common frustum');continue
        # Only immutable code, new dataset paths, actual absolute camera indices and measured natural depth.
        placement.BASE=source;placement.PHYS=P;placement.D=D;placement.IDS=ids;placement.FRUSTA=cones
        placements[family]=placement.run(family)
    return placements,cones
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='14,16,18');v=p.parse_args()
    dest=v.out.resolve();dest.mkdir(parents=True,exist_ok=True);cs=list(map(int,v.cpus.split(',')));cv2.setNumThreads(1)
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(jobs,[(s,cs[i%len(cs)],dest) for i,s in enumerate(D['clips'])]))
    sup=collect(dest);write(dest/'natural-support.json',sup)
    if min(v['common'] for v in sup.values())<10:
        placements,cones=place(dest);write(dest/'placements.json',placements);write(dest/'frusta.json',cones)
