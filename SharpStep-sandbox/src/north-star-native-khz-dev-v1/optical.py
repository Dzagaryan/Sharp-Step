"""Общий Wiener и одни и те же физические изображения для всех восьми наблюдателей."""
import argparse,csv,importlib.util,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
spec=importlib.util.spec_from_file_location('dense_optical_measure',RUNS/'north-star-dense-commands-optics-v1/optics.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
D=json.loads((ROOT/'design.json').read_text())
METHODS=['F2','F8']+[f'{r}Hz-{l}ms-{m}' for r in (10,50,200,1000) for l in (0,20) for m in ('S','P')]
old.ARMS=METHODS;old.POST=('wiener',)
def read(p):return json.loads(p.read_text())
def emit(p,r):p.write_text(json.dumps(r,indent=1,default=np.generic.item,allow_nan=False)+'\n')


def one(name):
    route=next(s for s in D['clips'] if name.startswith(s['clip_id']+'-'));seed=route['scene_seed']
    with (ROOT/'frames.csv').open() as inp:
        pref={(int(s['frame']),s['hz'],s['transport_ms']):s for s in csv.DictReader(inp) if s['case']==name}
    with np.load(ROOT/'cases'/name/'physics/trajectory.npz') as z:t=z['time_s'];xyz=z['camera_position_m'][0];quat=z['camera_orientation_wxyz'][0]
    rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))
    def pose(times):
        return np.stack([np.interp(times,t,col) for col in xyz.T],axis=1),rot(times).as_matrix()
    records=[];windows=[]
    cam=old.Camera(seed,'go',1.e9,1)
    try:
        for first in range(0,84,12):
            views=[]
            for i in range(first,first+12):
                c=(i+.5)/30;pos,r=pose(np.array([c]));cam.world.view.atlas=cam.world.atlas['go']
                cam.world.view.paint(pos[0],r[0]);sharp=old.to_uint8(cam.world.view.linear);depth=cam.world.view.depth.copy()
                assert np.isfinite(depth).all() and depth.min()>0
                gray={};db={};digests={}
                for ms in (2,8):
                    raw,integral=cam.image(pose,c,ms,i,independent=(i%12==0))
                    clean=old.filter_rgb(raw,1000,ms);key='wiener'+str(ms)
                    db[key]=old.psnr(clean,sharp);gray[key]=old.cv2.cvtColor(clean,old.cv2.COLOR_RGB2GRAY)
                    digests[str(ms)]=[integral,old.fp(raw),old.fp(clean)]
                schedules={'F2':2,'F8':8}
                for rate in (10,50,200,1000):
                    for delay in (0,20):
                        row=pref[i,str(rate),str(delay)]
                        for m in ('S','P'):schedules[f'{rate}Hz-{delay}ms-{m}']=int(row['ms_'+m])
                records.append(dict(frame=i,ms=schedules,full_crop_db=db,rgb_sha=digests,sharp_sha=old.fp(sharp),depth_sha=old.fp(depth)))
                views.append(dict(gray=gray,sharp=old.cv2.cvtColor(sharp,old.cv2.COLOR_RGB2GRAY),depth=depth,pos=pos[0],rot=r[0]))
            windows.append(old.window(records[-12:],views))
    finally:cam.close()
    emit(ROOT/'optical-cases'/(name+'.json'),dict(case=name,frames=records,windows=windows))


def run_all():
    dest=ROOT/'optical-cases';dest.mkdir(exist_ok=True)
    jobs=[f"{r['clip_id']}-{b}" for r in D['clips'] for b in ('L','R','Z')]
    def lane(j):
        for name in jobs[j::2]:
            subprocess.run(['taskset','-c',str((26,28)[j]),sys.executable,str(ROOT/'optical.py'),'--case',name],check=True)
    with ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(lane,i) for i in (0,1)]:f.result()
    cases={name:read(dest/(name+'.json')) for name in jobs}
    coverage={k:dict(windows=len(v['windows']),supported=sum(w['eligible']>0 for w in v['windows']),points=sum(w['eligible'] for w in v['windows'])) for k,v in cases.items()}
    metrics={}
    for method in METHODS:
        key=method+'/wiener'
        by_case={}
        for name,z in cases.items():
            stats={}
            for m in ('epe','retention','full_db','crop_db'):
                vals=[w['methods'][key][m] for w in z['windows'] if w['methods'][key][m] is not None]
                stats[m]=float(np.mean(vals)) if vals else None
            by_case[name]=stats
        def average(names):
            out={}
            for met in ('epe','retention','full_db','crop_db'):
                val=[by_case[n][met] for n in names if by_case[n][met] is not None]
                out[met]=float(np.mean(val)) if val else None
            return out
        metrics[method]=dict(all=average(jobs),turn=average([n for n in jobs if not n.endswith('-Z')]),by_case=by_case)
    emit(ROOT/'optics.json',dict(coverage=coverage,methods=metrics))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case');args=p.parse_args()
    if args.case:one(args.case)
    else:run_all()
