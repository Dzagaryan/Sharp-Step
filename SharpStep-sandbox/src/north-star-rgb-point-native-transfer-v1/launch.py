import argparse,datetime,fcntl,json,os,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;D=json.loads((H/'design.json').read_text())
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
def launch(stage):
    from deployment import snapshot
    admission=json.loads((H/"admission.json").read_text())
    assert admission==snapshot() and admission["approved"]
    signal=R/'north-star-ready-point-deadline-dev-v1/assignments-station-released.txt'
    while not signal.is_file():time.sleep(2)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for k,v in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]='/tmp/sharpstep-gs-phys-shard-0/'+v
    with (R/'north-star-window-live-v1/station.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        (H/(stage+'-station-acquired.txt')).write_text(stamp()+signal.read_text())
        for manifest in ('registration','implementation','dependencies'):subprocess.run(['sha256sum','--quiet','-c',manifest+'.sha256'],cwd=H,check=True)
        for route,arm in D[stage]:
            out=H/'cases'/f'{route}-{arm}';out.mkdir(parents=True,exist_ok=True)
            if (out/'finished.txt').exists():continue
            assert not (out/'started.txt').exists()
            (out/'started.txt').write_text(stamp())
            with (out/'runtime.log').open('w') as lg:
                rv=subprocess.run(['taskset','-c','8,9','/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',route,arm,'cases'],cwd=H,env=env,stdout=lg,stderr=subprocess.STDOUT)
            if rv.returncode:(out/'failed.txt').write_text(str(rv.returncode));raise RuntimeError(out)
            assert (out/'assigned-ray-witness.json').exists() and (out/'vision/adc14.npy').exists()
            (out/'finished.txt').write_text(stamp())
        (H/(stage+'-station-released.txt')).write_text(stamp())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['assignments']);launch(a.parse_args().stage)
