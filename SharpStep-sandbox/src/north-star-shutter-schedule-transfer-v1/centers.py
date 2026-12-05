from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,os,numpy as np
from render_geometry import H,P,D,B,geometry,render,fast_sharp,read,write,collect
from scene import draw,reference
def frameboard(spec,placements):
    return tuple(np.ascontiguousarray(placements[spec['family']]['chosen'][k],dtype='f8') for k in ('center','right','up','normal'))
def run(job):
    s,cpu,dest,pl=job;os.sched_setaffinity(0,{cpu});b=frameboard(s,pl)
    name=s['clip_id'];p=dest/'images'/name;p.mkdir(exist_ok=True,parents=True)
    f=s['first_frame'];_,_,pos,rot,view=geometry(P,s);view.call=fast_sharp()
    sharp=[];ids=[];dep=[];counts=[]
    for i in range(f,f+12):
        view.paint(pos[i],rot[i]);a,z,k=reference(view,pos[i],rot[i],b);n=draw(view,pos[i],rot[i],b)
        assert n==np.sum(k==7);np.testing.assert_array_equal(k,view.ids);np.testing.assert_allclose(z,view.depth,atol=1.2e-7,rtol=0)
        img=render.to_uint8(view.linear.astype('f8'));np.testing.assert_array_equal(img,render.to_uint8(a.astype('f8')))
        sharp.append(img);ids.append(view.ids.copy());dep.append(view.depth.copy());counts.append(n)
    for n,a in [('sharp',sharp),('id',ids),('depth-window',dep)]:np.save(p/(n+'.npy'),a)
    write(p/'hits-center.json',counts);return name
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('pl',type=Path);ap.add_argument('--cpus',default='2,4,6,12,14,16,18');a=ap.parse_args();cs=list(map(int,a.cpus.split(',')));dest=a.out.resolve();pl=read(a.pl)
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(run,[(v,cs[i%len(cs)],dest,pl) for i,v in enumerate(D['clips']) if pl[v['family']]['chosen']]))
    write(dest/'board-support.json',collect(dest))
