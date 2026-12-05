from pathlib import Path
import concurrent.futures,datetime,json,os,subprocess
root=Path(__file__).resolve().parent
d=json.loads((root/'design.json').read_text())
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
def run(lane):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
    for k,p in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]=f'/tmp/sharpstep-gs-phys-shard-{lane+1}/{p}'
    for c in d['clips'][lane::3]:
        key=c['clip_id'];out=root/'physical'/key;out.mkdir(exist_ok=False,parents=True);(out/'start.txt').write_text(stamp())
        with (out/'runtime.log').open('w') as log:
            p=subprocess.run(['taskset','-c',str([26,28,30][lane]),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu','native.py',key],cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env)
        if p.returncode:
            (out/'failure.txt').write_text(str(p.returncode)+'\n')
        (out/'end.txt').write_text(stamp())
        if p.returncode and 'Unexpected reset at simulator step' not in (out/'runtime.log').read_text():raise RuntimeError((out/'runtime.log').read_text()[-1200:])
subprocess.run(['sha256sum','--quiet','-c','registration.sha256'],cwd=root,check=True)
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(run,range(3)))
