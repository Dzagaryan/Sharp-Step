from pathlib import Path
import os,json,subprocess,sys
HERE=Path(__file__).resolve().parent
cp,tag=sys.argv[1:3]
for b in range(3):
    env=dict(os.environ,BENCH_CORES=cp,CLOCK_TAG='-adaptive-'+tag,BENCH_BLOCK=str(b),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B',str(HERE/'adaptive_clock.py'),'val'],env=env,check=True)
