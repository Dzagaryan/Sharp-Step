import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from preserve_photon_luminance import restore_color
from experiment import OLD,gray,metrics,read,save,track
from photon_filter import filter_rgb
from analyze import stats
def go(split,benchmark):
    ids=range(1,41) if split=='train' else range(41,51)
    cv2.setNumThreads(1);rows=[];cases=[]
    for k in ids:
        if split=='validation':assert (HERE/'FROZEN.json').is_file()
        for w in (38,98):
            tag=f'{k:02}-{w}'
            with np.load(HERE/'images'/f'{tag}.npz') as z:
                ph,y,raw=z['photon'],z['sharp'],z['noisy']
                truth={n:z[n+'_truth'] for n in ('all','near1')};near_sharp=z['near1_sharp']
            out=np.stack([restore_color(p) for p in ph])
            a=np.stack([gray(v) for v in out]);b=np.stack([gray(v) for v in ph])
            np.testing.assert_array_equal(a,b)
            base=read(HERE/'routes'/f'{tag}.json')['methods']['photon']
            m=metrics(out,y);tracks,_=track(a,truth,near_sharp)
            for sub in ('all','near1','near1_sharp'):
                assert tracks[sub]==base[sub]
            rows.append(dict(id=k,start=w,frames=len(a),landmarks=len(truth['all'][0]),psnr=m['psnr']-base['psnr'],crop8=m['crop8']-base['crop8'],
                             absolute_psnr=m['psnr'],absolute_photon=base['psnr']))
            cases.append(raw[5])
    report={s:stats([np.mean([r[s] for r in rows if r['id']==k]) for k in ids]) for s in ('psnr','crop8','absolute_psnr','absolute_photon')}
    report.update(identical_gray_and_LK=True,frames=sum(r['frames'] for r in rows),landmarks=sum(r['landmarks'] for r in rows),rows=rows)
    if benchmark:
        for raw in cases[:6]:restore_color(filter_rgb(raw,1000,20))
        times={'photon':[],'color':[]};rng=np.random.default_rng(930502)
        for _ in range(6):
            for j in rng.permutation(len(cases)):
                for which in rng.permutation(['photon','color']):
                    begin=time.perf_counter_ns();p=filter_rgb(cases[j],1000,20)
                    out=restore_color(p) if which=='color' else p
                    times[which].append((time.perf_counter_ns()-begin)*1e-6)
        report['clock']={m:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),n=len(v),ms=v) for m,v in times.items()}
        report['affinity']=sorted(os.sched_getaffinity(0))
    save(HERE/f'fixed-bilateral-{split}.json',report)
    print(split,report['psnr'],report['crop8'],{m:(r['p50'],r['p95']) for m,r in report.get('clock',{}).items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['train','validation']);p.add_argument('--benchmark',action='store_true')
    a=p.parse_args();go(a.split,a.benchmark)
