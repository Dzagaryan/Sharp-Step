"""Physically render six actually earlier GS8 frames of the very same board."""
import argparse,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent;R=D.parent;B=R/'north-star-common-landmark-optics-dev-v1'
sys.path.insert(0,str(B))
from scene import geometry,PHYS,read,write,plane_record,draw,fast_sharp,render,TileNoise,filter_rgb_exact,hash_rgb
def run(job):
    s,out,bank,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);case=s['clip_id'];pose,centers,_,_,view=geometry(PHYS,s);view.call=fast_sharp();place=plane_record(s['family'])
    noise=TileNoise(s['scene_seed'],1000,'serial',pin=False);raws=[];photons=[];record=[]
    for f in range(42,49):
        ts,w=render.quadrature(centers[f:f+1],8,48);pos,rot=pose(ts[0]);a=np.zeros((216,384,3),'f8');hits=[]
        for p,q,weight in zip(pos,rot,w):
            view.paint(p,q);hits.append(draw(view,p,q,place));a+=view.linear.astype('f8')*weight
        noise.prepare(f,8);im=noise.acquire(a,f,8);post=filter_rgb_exact(im,1000,8)
        h=dict(frame=f,real_center_s=float(centers[f]),period_start=float(ts[0,0]),period_end=float(ts[0,-1]),raw_sha=hash_rgb(im),photon_sha=hash_rgb(post),integral_sha=hash_rgb(a),subframe_board_hits=hits)
        record.append(h)
        if f==48:
            for name,v in [('raw8',im),('photon8',post)]:np.testing.assert_array_equal(v,np.load(bank/case/(name+'.npy'),mmap_mode='r')[0])
            prev=read(bank/case/'hits.json')[0]['shutters']['8'];assert prev['integral_sha']==hash_rgb(a) and prev['board_subsample_hits']==hits
        else:raws.append(im);photons.append(post)
    noise.close();np.savez(out/(case+'.npz'),raw8=np.stack(raws),photon8=np.stack(photons));write(out/(case+'.json'),record);return case
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('bank',type=Path);a.add_argument('--cpus',default='23,25');x=a.parse_args();cpus=list(map(int,x.cpus.split(',')));x.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(len(cpus)) as pool:
        for k in pool.map(run,[(s,x.out,x.bank,cpus[i%len(cpus)]) for i,s in enumerate(read(PHYS/'design.json')['clips'])]):print(k,flush=True)
