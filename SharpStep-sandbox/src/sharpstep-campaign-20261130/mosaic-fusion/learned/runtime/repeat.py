from pathlib import Path
import os,json,subprocess,sys
D=Path(__file__).resolve().parent
for b,arms in enumerate([('rgb','base_refit'),('base_refit','rgb'),('rgb','base_refit')]):
    for a in arms:
        save=D/'clocks'/f'val-{a}-4prep-b{b}.json'
        if save.is_file():continue
        env=dict(os.environ,BENCH_CORES='2,4,0,6',CLOCK_TAG='-4prep',BENCH_BLOCK=str(b),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',str(D/'clock.py'),a,'val'],env=env,check=True)
