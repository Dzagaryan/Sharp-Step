"""Serial 30-Hz RAW-input replay on archived DEV captures. Rendering is outside the timer."""
import os,sys,time
from time import perf_counter
import cv2
import numpy as np
from rigstudy import HERE,SOURCE,BASELINE,reference,optics,read,write,design,initialize,sixdof
from frontend import grid,combine,solve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from frontend import disparity
from rigstudy import module
spatial=module("frozen_global_stereo_controls",HERE/"alternatives.py")
def clock():return time.monotonic_ns()/1e6

def inputs(spec,start):
    root=SOURCE['dev'];key=spec['clip_id']
    camera=reference.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True)
    geom=read(root/'geometry'/(key+'.json'))['scene']
    camera.bounds[:]=geom['bounds_min_m']+geom['bounds_max_m'];camera.boxes[:]=[v['min_m']+v['max_m'] for v in geom['objects']]
    camera.call=optics.fast_sharp()
    with np.load(root/'images'/key/f'{start}.npz') as z:raw=z['raw_50_20'][-12:];ts=z['centers'][1:]
    def right(t):
        p,r=camera.poses(t)
        return p-BASELINE*r[:,:,1],r
    s={}
    for j in (0,5):
        idx=start+j;sampler=optics.TileNoise(spec['seed']+1613393,50,'serial',pin=False);sampler.prepare(idx,20)
        s[j]=sampler.acquire(optics.integrated(camera,right,ts[j],20),idx,20);sampler.close()
    return raw,s

from runtime import StereoWindow
def one(raw,right,domain,mode,reference_pose):
    obs=[];begin=clock()+4.;out=None
    window=StereoWindow(domain,mode)
    for i,r in enumerate(raw):
        due=begin+i*(1000/30)
        gap=due-clock()
        if gap>0:time.sleep(gap/1000)
        t0=clock()
        provided=right.get(i) if i==0 or mode=='chain' and i==5 else None
        out=window.push(r,provided)
        done=clock()
        obs.append(dict(i=i,compute_ms=done-t0,wait_ms=t0-due,age_after_raw_ready_ms=done-due))
    assert out['ok']==reference_pose['ok']
    if out['ok']:
        if 'source_truth' in reference_pose:
            truth=reference_pose['source_truth']
            rot=(Rotation.from_rotvec(truth['rot']).inv()*Rotation.from_rotvec(out['orientation'])).magnitude()
            err=[float(np.rad2deg(rot)),float(1000*np.linalg.norm(np.array(out['translation'])-truth['trans']))]
            np.testing.assert_allclose(err,reference_pose['errors'],atol=1e-7,rtol=0)
        else:
            for key in ('orientation','translation'):np.testing.assert_allclose(out[key],reference_pose[key],atol=1e-8,rtol=0)
    return obs
def host():
    from pathlib import Path
    return dict(load=os.getloadavg(),cpu=next(line.split(":",1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),activity=[r.strip() for r in Path('/proc/stat').read_text().splitlines() if r.split() and r.split()[0] in ('cpu10','cpu11')])

def main():
    os.sched_setaffinity(0,{10});cv2.setNumThreads(1)
    plans=[('orb','direct'),('orb','chain'),('grid','direct'),('grid','chain'),('global','chain')]
    selection=[('0031',38),('0036',98),('0041',38),('0045',98)]
    specs={q['clip_id']:q for q in design('dev')}
    jobs=[(key,s,*inputs(specs[key],s),read(HERE/'scores/dev'/key/f'{s}.json')['est']) for key,s in selection]
    key,s,raw,r,res=jobs[0];one(raw,r,'grid','chain',res['20-single/grid/lk/chain'])
    at_start=host();report={d+'/'+p:[] for d,p in plans}
    for rep in range(3):
        for j,(key,s,raw,r,res) in enumerate(jobs):
            shift=(j+rep)%len(plans)
            for d,p in plans[shift:]+plans[:shift]:
                if d=='global':
                    reference_pose=read(HERE/'spatial/dev'/key/f'{s}.json')['global_all']
                    reference_pose['source_truth']=read(HERE/'observations/dev'/key/f'{s}-reference.json')
                else:reference_pose=res['20-single/'+d+'/lk/'+p]
                values=one(raw,r,d,p,reference_pose)
                report[d+'/'+p].append(dict(clip=key,start=s,round=rep,ticks=values))
    summary={}
    for key,rr in report.items():
        all_ticks=sum([r['ticks'] for r in rr],[])
        data={}
        for name,kk in [('all',all_ticks),('keyframes',[r for r in all_ticks if r['i']==0 or r['i']==5 and key.endswith('chain')]),
                   ('ordinary',[r for r in all_ticks if r['i'] not in (0,5,11)]),('endpoints',[r for r in all_ticks if r['i']==11])]:
            data[name]=dict(n=len(kk),compute_ms=np.quantile([r['compute_ms'] for r in kk],[.5,.95,1.]).tolist(),age_after_raw_ready_ms=np.quantile([r['age_after_raw_ready_ms'] for r in kk],[.5,.95,1.]).tolist(),
              within_33ms_from_ready=sum(r['age_after_raw_ready_ms']<=1000/30 for r in kk),within_33ms_from_modeled_center=sum(r['age_after_raw_ready_ms']+10<=1000/30 for r in kk))
        summary[key]=data
    write(HERE/'paced-results.json',dict(core=10,host_start=at_start,host_end=host(),opencv=cv2.__version__,camera_period_ms=1000/30,source='real timed injections of previously simulated noisy sensor bytes',records=report,summary=summary))
if __name__=='__main__':main()
