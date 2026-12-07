"""Resume the synthetic-pair fits after another GPU worker releases its reservation."""
import subprocess
import sys
import time
from pathlib import Path
from followup_jobs import publish,wait_for
ROOT=Path(__file__).resolve().parent
def available():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(out.splitlines()[0])
def run(phase):
    while True:
        wait_for(lambda:available()>=5500)
        log=ROOT/"ambiguous-exposures"/("resume-"+phase+".log")
        with log.open("a+") as f:
            start=f.tell()
            code=subprocess.run([sys.executable,"-Bu","ambiguity_training.py",phase],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
            f.seek(start);message=f.read()
        if code==0:return
        if "torch.OutOfMemoryError" not in message:raise RuntimeError(f"{phase}, exit {code}, see {log}")
        time.sleep(45)
if __name__=="__main__":
    wait_for(lambda:(ROOT/"internal-patches/intervention-gains.csv").exists() or (ROOT/"cross-shutter/validation-gains.csv").exists())
    run("train");run("evaluate");publish()
