"""Start the registered ground solver when the previous pair-training worker releases the GPU."""
import subprocess
import sys
import time
from pathlib import Path
from followup_jobs import wait_for, publish
ROOT=Path(__file__).resolve().parent
def run():
    wait_for(lambda:(ROOT/"ground-optics/smoke.json").is_file() and (ROOT/"ambiguous-exposures/validation-gains.csv").is_file())
    for phase in ("train","evaluate"):
        while True:
            def memory():
                free=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                return int(free.splitlines()[0])>=5500
            wait_for(memory)
            with (ROOT/"ground-optics"/(phase+".log")).open("a+") as f:
                offset=f.tell()
                result=subprocess.run([sys.executable,"-Bu","ground_optical_study.py",phase],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                f.seek(offset);info=f.read()
            if result.returncode==0:break
            if "torch.OutOfMemoryError" not in info:raise RuntimeError(f"Ground optical {phase} exited {result.returncode}")
            time.sleep(45)
if __name__=="__main__":run()
