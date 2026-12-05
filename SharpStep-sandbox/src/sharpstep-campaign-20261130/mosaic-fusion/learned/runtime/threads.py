from pathlib import Path
import json,time,os,subprocess,sys
HERE=Path(__file__).resolve().parent
cp='24,25,26,27,28,29'
env=dict(os.environ,BENCH_CORES=cp,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
for n in (2,3,4):
    cfg=dict(env,TRAIN_TAG='-6esel',TRAIN_THREADS=str(n))
    subprocess.run([sys.executable,'-B',str(HERE/'clock.py'),'rgb','train'],env=cfg,check=True)
results={}
for n in (2,3,4):
    p=HERE/'clocks'/f'train-rgb-t{n}-6esel.json';d=json.loads(p.read_text())
    results[n]=sum(r['full_ontime'] for r in d['summary'].values())
n=max(results,key=lambda k:(results[k],-k))
(HERE/'selected-6e.json').write_text(json.dumps(dict(threads=n,qualifying_train_frames=results,utc=time.strftime('%FT%TZ',time.gmtime())),indent=1)+'\n')
order=[['rgb','base_refit','detail_planes','base'],['base_refit','base','rgb','detail_planes'],['detail_planes','rgb','base','base_refit']]
for b,arms in enumerate(order):
    for arm in arms:
        cfg=dict(env,BENCH_BLOCK=str(b),CLOCK_TAG='-6emt')
        subprocess.run([sys.executable,'-B',str(HERE/'threads_clock.py'),arm,'val'],env=cfg,check=True)
