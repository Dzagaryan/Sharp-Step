"""Share the GPU with the running fixed protocols and retain progress on memory pressure."""
import subprocess
import sys
import time
from pathlib import Path
from followup_jobs import wait_for

ROOT=Path(__file__).resolve().parent
def available():
    info=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(info.splitlines()[0])>=6400

def series(script, directory, required):
    wait_for(lambda:all((ROOT/name).is_file() for name in required))
    for phase in ("train","evaluate"):
        while True:
            wait_for(available)
            with (ROOT/directory/(phase+".log")).open("a+") as out:
                pos=out.tell();job=subprocess.run([sys.executable,"-Bu",script,phase],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
                out.seek(pos);log=out.read()
            if job.returncode==0:break
            if "torch.OutOfMemoryError" not in log:raise RuntimeError((phase,job.returncode))
            time.sleep(45)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="outer":
        series("outer_study.py","outer-field",("outer-field/smoke.json","ground-regions/contributions.csv"))
    elif len(sys.argv)>1 and sys.argv[1]=="walls":
        series("near_wall_training.py","near-walls",("near-walls/operator-smoke.json","near-walls/coverage.csv","ground-plane/restoration-gains.csv"))
    else:
        series("paired_contrast.py","paired-contrast",("ground-optics/validation-gains.csv",))
