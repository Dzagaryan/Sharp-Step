"""Повторное нативное исполнение двух назначений в чистом временном каталоге."""
import concurrent.futures,hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
jobs=[('moving-01','base'),('moving-06','lag1')]
def read(p):return json.loads(p.read_text())
def main():
    with tempfile.TemporaryDirectory(prefix='sharpstep-moving-target-replica-') as tmp:
        stand=Path(tmp)/'stand';runs=stand/'runs';rep=runs/ROOT.name;rep.mkdir(parents=True)
        for name in ('assets','control_gs','restoration'):(stand/name).symlink_to(ROOT.parents[1]/name,target_is_directory=True)
        srcs=('north-star-visual-correction-deadline-dev-v1','north-star-frame-deadline-dev-v1','north-star-collider-scene-dev-v1','north-star-sustained-action-clock-v1','north-star-wall-clock-v1','north-star-motion-dev-v1')
        for name in srcs:(runs/name).symlink_to(ROOT.parent/name,target_is_directory=True)
        for name in ('native.py','world.py','design.json'):shutil.copyfile(ROOT/name,rep/name)
        def run(x):
            i,j=x;tag=f'{j[0]}-{j[1]}';out=rep/'cases'/tag;out.mkdir(parents=True)
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1')
            for k,leaf in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),('XDG_STATE_HOME','state'),('WARP_CACHE_PATH','warp')]:env[k]=f'/tmp/sharpstep-gs-phys-shard-{i+1}/{leaf}'
            with (Path(tmp)/(tag+'.log')).open('w') as log:
                r=subprocess.run(['taskset','-c',str((26,28)[i]),'/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python','-Bu',str(rep/'native.py'),'cases',*j],cwd=rep,stdout=log,stderr=subprocess.STDOUT,env=env)
            if r.returncode:raise RuntimeError((Path(tmp)/(tag+'.log')).read_text()[-2500:])
            source=ROOT/'cases'/tag;items={}
            for name in ('physics/trajectory.npz','actors.npz','images.npz','physical-target.npz'):
                with np.load(out/name) as z,np.load(source/name) as y:
                    assert z.files==y.files
                    for key in z.files:np.testing.assert_array_equal(z[key],y[key])
                    items[name]=z.files
            sa,sb=read(source/'branch.json'),read(out/'branch.json')
            for data in (sa,sb):
                for row in data['applied']:
                    del row['issued_host'];del row['applied_host']
            assert sa==sb and read(source/'target-witness.json')==read(out/'target-witness.json')
            return tag,dict(arrays=items,frames=len(sa['frames']),motor_writes=len(sa['applied']),all_decisions_material_and_usd_exact=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:result=dict(pool.map(run,enumerate(jobs)))
    (ROOT/'replication.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
