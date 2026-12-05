"""Новый повтор первого состояния во временном дереве."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

from verify_repeat import compare,ROOT,load

with tempfile.TemporaryDirectory(prefix='sharpstep-wide-camera-') as tmp:
    stand=Path(tmp)/'stand';runs=stand/'runs';new=runs/ROOT.name
    new.mkdir(parents=True)
    for name in ('assets','control_gs','restoration'):
        (stand/name).symlink_to(ROOT.parents[1]/name,target_is_directory=True)
    (runs/'north-star-moving-target-deadline-dev-v1').symlink_to(ROOT.parent/'north-star-moving-target-deadline-dev-v1',target_is_directory=True)
    for name in ('native.py','collect.py','register.py','REGISTRATION.md','registered-utc.txt','design.json','registration.sha256'):
        shutil.copyfile(ROOT/name,new/name)
    subprocess.run([sys.executable,'collect.py','--cpus',sys.argv[1] if len(sys.argv)>1 else '26','--repeat'],cwd=new,check=True)
    key='moving-01-base'
    observed=compare(ROOT/'cases'/key,new/'repeat'/key)
    assert observed==load(ROOT/'replication.json')[key]
    print('Новая нативная физика, префикс управления, 72 RGB и 120 моторных записей совпали.')
