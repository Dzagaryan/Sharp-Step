import os,time,json
from color import cv2,np,HERE,TAGS,apply
def run():
    os.sched_setaffinity(0,{14});cv2.setNumThreads(1)
    images=[]
    for k in range(41,51):
        for w in (38,98):
            with np.load(HERE.parent/'landmark-policy/images'/f'{k}-{w}.npz') as z:images.extend(z['noisy'][[0,2,5,8,11]])
    rng=np.random.default_rng(552715);clocks={m:[] for m in TAGS}
    for x in images[:6]:
        for m in TAGS:apply(x,[m])
    for idx in rng.permutation(len(images)):
        for m in rng.permutation(TAGS):
            t=time.perf_counter_ns();v=apply(images[idx],[m])[m];elapsed=(time.perf_counter_ns()-t)/1e6
            assert v.shape==(216,384,3);clocks[m].append(elapsed)
    report={m:dict(n=len(v),p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),ms=v) for m,v in clocks.items()}
    (HERE/'cpu.json').write_text(json.dumps(dict(shape=[216,384,3],cpu=14,opencv=cv2.__version__,warmup_per_method=6,scores=report),indent=1)+'\n')
    print({m:(v['p50'],v['p95']) for m,v in report.items()})
if __name__=='__main__':run()
