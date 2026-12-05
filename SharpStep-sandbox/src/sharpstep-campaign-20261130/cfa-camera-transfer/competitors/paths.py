from pathlib import Path
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
BASE = PARENT.parent
DESIGN = json.loads((PARENT/'design.json').read_text())
MISSIONS = sorted(set(DESIGN['folds']['train']) | set(DESIGN['folds']['holdout']))
LEVELS = [(50,20),(200,12),(1000,8)]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    temporary.replace(path)


def five_impl():
    folder = BASE/'five-frame-benchmark/calibration'
    sys.path.insert(0,str(folder))
    return module('matched_tiling',folder/'tiled.py')
