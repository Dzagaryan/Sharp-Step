"""Prepare the validation-only model choice as soon as acquisition permits."""
from data import HERE,STORE,read
import os,subprocess,sys,time
rows=read(HERE/"routes.json")
for split in ["validation","train"]:
    pending=[r for r in rows if r["split"]==split]
    while not all((STORE/r["key"]/"ready.json").is_file() for r in pending):time.sleep(3)
for args in (["select"],["save","train"],["save","validation"],["save","legacy"]):
    subprocess.run([sys.executable,"trajectory.py",*args],check=True,cwd=HERE)
(HERE/"motion-ready").write_text("ok\n")
