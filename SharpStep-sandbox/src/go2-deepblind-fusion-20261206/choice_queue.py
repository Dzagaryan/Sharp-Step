"""Schedule the RGB cache and trainable hypotheses, retaining complete routes and checkpoints across memory pressure."""
import subprocess
import sys
import time
from choice_cache import ROOT,HERE
from followup_jobs import wait_for


def ready():
    value=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(value.splitlines()[0])>=4500


def run(cmd,name):
    while True:
        wait_for(ready)
        with (ROOT/(name+".log")).open("a+") as out:
            pos=out.tell();job=subprocess.run([sys.executable,"-Bu",*cmd],cwd=HERE,stdout=out,stderr=subprocess.STDOUT)
            out.seek(pos);log=out.read()
        if job.returncode==0:return
        if "torch.OutOfMemoryError" not in log:raise RuntimeError(name+" failed")
        time.sleep(45)


if __name__=="__main__":
    run(("choice_cache.py",),"cache")
    wait_for(lambda:(ROOT/"registration.json").exists())
    run(("choice_train.py","train"),"train")
    run(("choice_train.py","evaluate"),"evaluate")
