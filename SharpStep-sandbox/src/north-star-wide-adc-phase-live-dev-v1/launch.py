import sys,subprocess,fcntl,json,datetime,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
P='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
def main(stage,cohort):
    assert stage in ('pilot','main_order')
    if stage=='main_order':assert json.loads((ROOT/(cohort+'-pilot.json')).read_text())['qualified']
    cache='/tmp/sharpstep-gs-phys-shard-0'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for k,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]=f'{cache}/{v}'
    with (ROOT.parent/'north-star-window-live-v1/station.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('registration','implementation'):subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],cwd=ROOT,check=True)
        for rid,kind,arm in D[stage]:
            out=ROOT/cohort/f'{rid}-{kind}-{arm}';out.mkdir(parents=True,exist_ok=True)
            assert not (out/'started.txt').exists()
            (out/'started.txt').write_text(stamp())
            with (out/'runtime.log').open('w') as log:
                res=subprocess.run(['taskset','-c','8,9',P,'-Bu','native.py',rid,kind,arm,cohort],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if res.returncode:
                (out/'failed.txt').write_text(str(res.returncode));raise RuntimeError(out)
            assert (out/'events.json').is_file() and (out/'vision/adc14.npy').is_file()
            (out/'finished.txt').write_text(stamp())
if __name__=='__main__':main(*sys.argv[1:])
