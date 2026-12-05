import datetime,fcntl,json,os,subprocess,sys
from pathlib import Path
from host import snapshot
here=Path(__file__).resolve().parent
runs=here.parent
design=json.loads((here/'design.json').read_text())
stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
env=dict(os.environ,SHARPSTEP_PHOTON_READ_CPU='24',SHARPSTEP_PHOTON_SHOT_CPUS='25,26,27',OMP_PROC_BIND='false',OMP_WAIT_POLICY='passive',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
for k,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:
    env[k]='/tmp/sharpstep-gs-phys-shard-0/'+v
with (runs/'north-star-window-live-v1/station.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    cohort=os.environ.get('SHARPSTEP_LIVE_COHORT','cases')
    assert cohort in ('cases','technical-repeat','cadence-diagnostic')
    for route,arm in design['assignments']:
        if len(sys.argv)>1 and (route,arm)!=tuple(sys.argv[1:]):continue
        out=here/cohort/f'{route}-{arm}'
        out.mkdir(parents=True,exist_ok=True)
        if (out/'finished.txt').is_file():continue
        (out/'started.txt').write_text(stamp())
        before=snapshot()
        with (out/'runtime.log').open('w') as log:
            subprocess.run(['taskset','-c','8,9','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',route,arm,cohort],cwd=here,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        (out/'station.json').write_text(json.dumps(dict(before=before,after=snapshot()),indent=1)+'\n')
        assert (out/'events.json').is_file() and (out/'vision/motor-rgb.npz').is_file()
        (out/'finished.txt').write_text(stamp())
        print(route,arm,flush=True)
