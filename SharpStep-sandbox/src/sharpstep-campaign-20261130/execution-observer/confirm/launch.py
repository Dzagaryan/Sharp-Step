from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import json

HERE = Path(__file__).resolve().parent
src = HERE.parents[1]/'twist-forecast/launch.py'
s = importlib.util.spec_from_file_location('native_motor_transport_runner',src)
acquire = importlib.util.module_from_spec(s)
s.loader.exec_module(acquire)
acquire.HERE = HERE


if __name__ == '__main__':
    d = json.loads((HERE/'design.json').read_text())
    jobs = [('physical',k) for k in d['order']]+[('repeat',k) for k in d['repeats']]
    cpus = ('9,11','13,15','17,19')
    with ThreadPoolExecutor(len(cpus)) as pool:
        list(pool.map(acquire.lane,[(cpu,jobs[i::len(cpus)]) for i,cpu in enumerate(cpus)]))
