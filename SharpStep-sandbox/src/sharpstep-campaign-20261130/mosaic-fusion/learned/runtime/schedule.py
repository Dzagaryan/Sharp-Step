from pathlib import Path
import os,json,subprocess,sys
HERE=Path(__file__).resolve().parent
cpus,tag=sys.argv[1:3]
order=[['rgb','base_refit','detail_planes','base'],['base_refit','base','rgb','detail_planes'],['detail_planes','rgb','base','base_refit']]
for b,arms in enumerate(order):
    for a in arms:
        save=HERE/'clocks'/f'val-{a}-{tag}-b{b}.json'
        if save.is_file():continue
        env=dict(os.environ,BENCH_CORES=cpus,CLOCK_TAG='-'+tag,BENCH_BLOCK=str(b),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',str(HERE/'clock.py'),a,'val'],env=env,check=True)
