import json
from hashlib import sha256
from pathlib import Path
import importlib.util

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
LIVE=RUNS/'north-star-light-switch-live-v1'
PRE=RUNS/'north-star-observed-light-pre-v1'
def read(path):
    return json.loads(path.read_text())
def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(path)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def digest(a):
    return sha256(a).hexdigest()
